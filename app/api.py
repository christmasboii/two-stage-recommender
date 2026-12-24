"""HTTP API over the final model.

    uvicorn app.api:app            # serves this repository's database and artifacts
    RECSYS_ROOT=data/sample ...    # serves another root, such as the made-up sample

It recommends for the test week (w0) with the model that `pipeline final` saved, so what it shows is
what was measured. Nothing on or after that week's first day is used.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from recsys import data
from recsys.candidates import SOURCES
from recsys.config import Settings
from recsys.pipeline import TT, _file_hash, is_synthetic, read_json, week_frame
from recsys.ranker import Ranker, top_k

if TYPE_CHECKING:
    from recsys.twotower import TwoTower

MAX_K = 50


class NotReadyError(RuntimeError):
    """The database or the trained model is missing."""


def _keep_item_vectors(tower: TwoTower) -> None:
    """Compute every product's vector once. They are fixed, so requests reuse them."""
    import torch

    tower.eval()
    with torch.no_grad():
        every = torch.arange(len(tower.id_index), device=tower.vocab_aids.device)
        vectors = torch.cat([tower.items(part) for part in every.split(8192)])
    tower.items = lambda aids: vectors[aids]


class Recommender:
    """The database, the models and the week's popular list, loaded once and shared by requests."""

    def __init__(self, settings: Settings) -> None:
        serving = read_json(settings.artifacts_dir / "serving.json")
        if serving is None or not settings.db_path.exists():
            raise NotReadyError(f"no database or final model under {settings.root}")
        self.settings = settings
        self.week: int = serving["week"]
        self.variant: str = serving["variant"]
        self.synthetic = is_synthetic(settings)
        self.model = Ranker.load(settings.artifacts_dir / "ranker_final" / self.variant)
        self.tower = None
        if self.variant == TT:
            from recsys import twotower

            path = twotower.checkpoint_path(settings, self.week)
            note = read_json(path.with_suffix(".json")) or {}
            if not path.exists() or note.get("checkpoint") != _file_hash(path):
                raise NotReadyError(f"{path} is missing or is not the file in its note")
            self.tower = twotower.load(settings, self.week)
            _keep_item_vectors(self.tower)
        # One DuckDB connection runs one query at a time, and requests come from a thread pool.
        self.lock = threading.Lock()
        self.con = data.connect(settings, read_only=True)
        self.cutoff = settings.cutoff(self.week)
        self.popular: list[int] = self.con.execute(
            "SELECT aid FROM tx WHERE t_dat >= ?::DATE - ?::INT AND t_dat < ? "
            "GROUP BY aid ORDER BY count(*) DESC, aid LIMIT ?",
            [self.cutoff, serving["popularity_days"], self.cutoff, MAX_K],
        ).df()["aid"].tolist()  # fmt: skip
        self.articles = self.con.execute(
            "SELECT aid, article_id, prod_name, product_type_no FROM articles ORDER BY aid"
        ).df()
        self.type_names = self._type_names()
        week_frame(self.con, settings, self.week, [0], self.tower)  # builds the weekly aggregates

    def _type_names(self) -> dict[int, str]:
        """Names of the product types. Only the raw file has them; without it, show the number."""
        path = self.settings.raw_dir / "articles.csv"
        if not path.exists():
            return {}
        columns = ["product_type_no", "product_type_name"]
        frame = pd.read_csv(path, usecols=columns).drop_duplicates("product_type_no")
        return dict(zip(frame["product_type_no"], frame["product_type_name"], strict=True))

    def close(self) -> None:
        with self.lock:
            self.con.close()

    def _article(self, aid: int) -> dict:
        row = self.articles.iloc[aid]
        number = int(row["product_type_no"])
        return {
            "article_id": row["article_id"],
            "name": row["prod_name"],
            "type": self.type_names.get(number, f"type {number}"),
        }

    def _cid(self, customer_id: str) -> int | None:
        rows = self.con.execute(
            "SELECT cid FROM customers WHERE customer_id = ?", [customer_id]
        ).fetchall()
        return rows[0][0] if rows else None

    def recommend(self, customer_id: str, k: int = 12) -> dict:
        with self.lock:
            cid = self._cid(customer_id)
            if cid is None:
                frame = None
            else:
                frame = week_frame(self.con, self.settings, self.week, [cid], self.tower)
        sources: dict[int, list[str]] = {}
        if frame is None:
            aids = self.popular[:k]
        else:
            scored = frame[["cid", "aid"]].assign(score=self.model.score(frame))
            aids = top_k(scored, self.popular, [cid], k)["aid"].tolist()
            wanted = frame[frame["aid"].isin(aids)].set_index("aid")
            for aid, row in wanted.iterrows():
                sources[aid] = [s for s in SOURCES if pd.notna(row[f"{s}_rank"])]
        has_history = frame is not None and bool(frame["cust_purchases"].iloc[0] > 0)
        first, last = self.settings.label_window(self.week)
        return {
            "customer_id": customer_id,
            "known_customer": cid is not None,
            "has_history": has_history,
            "week_start": str(first),
            "week_end": str(last),
            "synthetic_data": self.synthetic,
            "items": [
                {"rank": i, **self._article(aid), "sources": sources.get(aid, ["pop"])}
                for i, aid in enumerate(aids, 1)
            ],
        }

    def history(self, customer_id: str, limit: int = 50) -> list[dict]:
        """Newest purchases before the recommended week, for the demo."""
        with self.lock:
            rows = self.con.execute(
                "SELECT t_dat, aid, count(*) FROM tx JOIN customers USING (cid) "
                "WHERE customer_id = ? AND t_dat < ? GROUP BY t_dat, aid "
                "ORDER BY t_dat DESC, aid LIMIT ?",
                [customer_id, self.cutoff, limit],
            ).fetchall()
        return [{"date": str(day), **self._article(aid), "quantity": n} for day, aid, n in rows]

    def example_customers(self, n: int = 20) -> list[str]:
        """Some customers with a few recent purchases, for the demo's picker."""
        with self.lock:
            rows = self.con.execute(
                "SELECT customer_id FROM customers JOIN ("
                "  SELECT cid FROM tx WHERE t_dat >= ?::DATE - 28 AND t_dat < ?"
                "  GROUP BY cid HAVING count(*) BETWEEN 3 AND 30 ORDER BY hash(cid) LIMIT ?"
                ") USING (cid) ORDER BY customer_id",
                [self.cutoff, self.cutoff, n],
            ).fetchall()
        return [row[0] for row in rows]


def settings_from_env() -> Settings:
    root = os.environ.get("RECSYS_ROOT")
    return Settings(root=Path(root).resolve()) if root else Settings.default()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.recommender, app.state.problem = None, None
    try:
        app.state.recommender = Recommender(settings_from_env())
    except NotReadyError as error:
        app.state.problem = str(error)
    except Exception as error:  # a damaged file: stay up, and say why on /health
        logging.getLogger(__name__).exception("the model could not be loaded")
        app.state.problem = f"cannot load the database or model ({type(error).__name__})"
    yield
    if app.state.recommender is not None:
        app.state.recommender.close()


class Health(BaseModel):
    status: str
    model: str | None = None
    week_start: str | None = None
    synthetic_data: bool | None = None
    detail: str | None = None


class Item(BaseModel):
    rank: int
    article_id: str
    name: str | None
    type: str
    sources: list[str]


class Recommendations(BaseModel):
    customer_id: str
    known_customer: bool
    has_history: bool
    week_start: str
    week_end: str
    synthetic_data: bool
    items: list[Item]


app = FastAPI(title="Two-stage recommendation system", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> Health:
    """`ok` when recommendations can be served, else `not_ready` with the reason."""
    ready: Recommender | None = request.app.state.recommender
    if ready is None:
        return Health(status="not_ready", detail=request.app.state.problem)
    return Health(
        status="ok",
        model=ready.variant,
        week_start=str(ready.cutoff),
        synthetic_data=ready.synthetic,
    )


@app.get("/recommend/{customer_id}")
def recommend(
    request: Request, customer_id: str, k: Annotated[int, Query(ge=1, le=MAX_K)] = 12
) -> Recommendations:
    """The best `k` items. A customer who is not in the data gets popular items and is flagged."""
    ready: Recommender | None = request.app.state.recommender
    if ready is None:
        raise HTTPException(status_code=503, detail=request.app.state.problem)
    return Recommendations(**ready.recommend(customer_id, k))
