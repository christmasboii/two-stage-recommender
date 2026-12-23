"""Stage 2: LightGBM lambdarank over the retrieved candidates, one group per (week, customer)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from recsys.config import Settings
from recsys.features import CATEGORICAL, FEATURES

K = 12

# Truncation is a little above 12: pairs around the cut-off still matter for MAP@12, while pairs
# deep in the list do not.
DEFAULT_PARAMS: dict = {
    "objective": "lambdarank",
    "metric": "map",
    "eval_at": [K],
    "lambdarank_truncation_level": 15,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "cat_smooth": 20.0,
    "verbosity": -1,
}

Source = pd.DataFrame | Sequence[Path]


@dataclass
class Ranker:
    booster: lgb.Booster
    features: list[str]
    rounds: int

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.features].to_numpy(dtype=np.float32, na_value=np.nan)
        return self.booster.predict(x, num_iteration=self.rounds)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        # The text goes through Python because LightGBM's own writer fails on some Windows paths.
        text = self.booster.model_to_string(num_iteration=self.rounds)
        (folder / "model.txt").write_text(text, encoding="utf-8", newline="\n")
        meta = {"features": self.features, "rounds": self.rounds}
        (folder / "features.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Ranker:
        meta = json.loads((folder / "features.json").read_text(encoding="utf-8"))
        text = (folder / "model.txt").read_text(encoding="utf-8")
        return cls(lgb.Booster(model_str=text), meta["features"], meta["rounds"])


def sample_negatives(frame: pd.DataFrame, negatives: int = 30, seed: int = 42) -> pd.DataFrame:
    """Keep every positive and up to `negatives` random negatives per customer.

    Customers whose candidates hold no positive are dropped: they carry no ranking signal. This is
    for training only. The result depends on the rows and the seed, not on the input order.
    """
    has_positive = frame.groupby("cid")["label"].transform("max") > 0
    frame = frame[has_positive].sort_values(["cid", "aid"], kind="stable")
    draw = np.random.default_rng(seed).random(len(frame))
    draw[frame["label"].to_numpy() > 0] = -1.0
    order = np.lexsort((draw, frame["cid"].to_numpy()))
    frame = frame.iloc[order]
    draw = draw[order]
    negative_rank = (
        pd.Series(draw >= 0, index=frame.index).groupby(frame["cid"]).cumsum().to_numpy()
    )
    return frame[negative_rank <= negatives].reset_index(drop=True)


def _load(source: Source, features: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (matrix, label, group sizes). Files are read one at a time into one float32 array.

    Each file must hold whole customers of one week, which is how the pipeline writes them.
    """
    if isinstance(source, pd.DataFrame):
        parts: list = [source]
        total = len(source)
    else:
        parts = list(source)
        total = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    if total == 0:
        raise ValueError("no training rows: no candidate matched a purchase")
    x = np.empty((total, len(features)), dtype=np.float32)
    y = np.empty(total, dtype=np.int8)
    groups: list[np.ndarray] = []
    at = 0
    for part in parts:
        if not isinstance(part, pd.DataFrame):
            part = pd.read_parquet(part, columns=["week", "cid", "aid", "label", *features])
        if part.empty:
            continue
        part = part.sort_values(["week", "cid", "aid"])
        end = at + len(part)
        x[at:end] = part[features].to_numpy(dtype=np.float32, na_value=np.nan)
        y[at:end] = part["label"].to_numpy()
        groups.append(part.groupby(["week", "cid"], sort=True).size().to_numpy())
        at = end
    return x, y, np.concatenate(groups)


def train(
    data: Source,
    settings: Settings,
    valid: Source | None = None,
    params: dict | None = None,
    rounds: int = 1000,
    early_stopping: int = 50,
    features: Sequence[str] = FEATURES,
    log: Callable[[str], None] | None = None,
) -> Ranker:
    """Fit on frames with columns week, cid, aid, label and `features`.

    With `valid`, training stops when validation MAP@12 stops improving. Without it, exactly
    `rounds` trees are grown, which is how the final refit works.
    """
    features = list(features)
    full = {
        **DEFAULT_PARAMS,
        "num_threads": settings.threads,
        "seed": settings.seed,
        "deterministic": True,
        "force_row_wise": True,
        **(params or {}),
    }
    categorical = [f for f in CATEGORICAL if f in features]
    x, y, group = _load(data, features)
    train_set = lgb.Dataset(
        x, y, group=group, feature_name=features, categorical_feature=categorical, params=full
    )
    train_set.construct()
    del x
    callbacks: list = []
    valid_sets: list[lgb.Dataset] = []
    if valid is not None:
        vx, vy, vgroup = _load(valid, features)
        # Not create_valid(): it forgets the feature names, then fails on the categorical ones.
        valid_set = lgb.Dataset(
            vx, vy, group=vgroup, reference=train_set, feature_name=features,
            categorical_feature=categorical, params=full,
        )  # fmt: skip
        valid_set.construct()
        del vx
        valid_sets = [valid_set]
        callbacks.append(lgb.early_stopping(early_stopping, verbose=False))
    booster = lgb.train(
        full, train_set, num_boost_round=rounds, valid_sets=valid_sets, callbacks=callbacks
    )
    best = booster.best_iteration if valid is not None else 0
    model = Ranker(booster, features, best if best > 0 else booster.current_iteration())
    if log:
        log(f"ranker: {len(y):,} rows, {len(group):,} groups, {model.rounds} rounds")
    return model


def top_k(
    scored: pd.DataFrame,
    fallback: Sequence[int],
    cids: Sequence[int] | None = None,
    k: int = K,
) -> pd.DataFrame:
    """Top `k` per customer from columns (cid, aid, score) as (cid, aid, rank), rank from 1.

    Ties break by aid. Customers with fewer than `k` items are filled from `fallback`, in order,
    skipping items they already have; `cids` adds customers that have no scored row at all.
    """
    frame = scored[["cid", "aid", "score"]].sort_values(
        ["cid", "score", "aid"], ascending=[True, False, True]
    )
    frame["rank"] = frame.groupby("cid").cumcount() + 1
    top = frame.loc[frame["rank"] <= k, ["cid", "aid", "rank"]]
    counts = top.groupby("cid").size()
    if cids is not None:
        counts = counts.reindex(pd.unique(np.asarray(cids)), fill_value=0)
    short = counts[counts < k]
    if len(short):
        have = top[top["cid"].isin(short.index)].groupby("cid")["aid"].agg(set).to_dict()
        rows = []
        for cid, count in short.items():
            seen = have.get(cid, set())
            extra = [a for a in dict.fromkeys(fallback) if a not in seen][: k - count]
            rows += [(cid, aid, count + i + 1) for i, aid in enumerate(extra)]
        if rows:
            top = pd.concat([top, pd.DataFrame(rows, columns=["cid", "aid", "rank"])])
    return top.astype("int32").sort_values(["cid", "rank"]).reset_index(drop=True)


def predict(
    model: Ranker,
    frame: pd.DataFrame,
    fallback: Sequence[int],
    cids: Sequence[int] | None = None,
    k: int = K,
) -> pd.DataFrame:
    """Score every candidate in `frame` and return the top `k` per customer (see `top_k`)."""
    scored = frame[["cid", "aid"]].assign(score=model.score(frame) if len(frame) else [])
    return top_k(scored, fallback, cids, k)
