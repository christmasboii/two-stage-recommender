"""Score predictions for a label week.

The functions here will read any week they are asked for. Only `pipeline final` may ask for week 0.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from recsys.config import Settings
from recsys.metrics import ap_at_k, recall_per_customer


def truth(con: duckdb.DuckDBPyConnection, settings: Settings, k: int) -> pd.DataFrame:
    """Distinct `(cid, aid)` bought in label week k, sorted. These are the evaluated customers."""
    return con.execute(
        "SELECT DISTINCT cid, aid FROM tx WHERE t_dat BETWEEN ? AND ? ORDER BY cid, aid",
        list(settings.label_window(k)),
    ).df()


def warm_cids(con: duckdb.DuckDBPyConnection, settings: Settings, k: int) -> np.ndarray:
    """Customers with at least one purchase before cutoff(k), sorted."""
    frame = con.execute(
        "SELECT DISTINCT cid FROM tx WHERE t_dat < ? ORDER BY cid", [settings.cutoff(k)]
    ).df()
    return frame["cid"].to_numpy()


def score(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    k: int = 12,
    warm: np.ndarray | None = None,
    n_articles: int | None = None,
) -> dict:
    """MAP@k, recall@k and coverage. `result["ap"]` is the per-customer AP, indexed by cid.

    `warm` (from `warm_cids`) adds the warm/cold split; `n_articles` turns the count of distinct
    recommended items into a share of the catalogue.
    """
    ap = ap_at_k(pred, truth, k)
    recall = recall_per_customer(pred, truth, k)
    shown = pred[pred["cid"].isin(ap.index) & (pred["rank"] <= k)]
    n_items = int(shown["aid"].nunique())
    result: dict = {
        "map": float(ap.mean()),
        "recall": float(recall.mean()),
        "k": k,
        "n_customers": len(ap),
        "n_items_recommended": n_items,
        "coverage": n_items / n_articles if n_articles else None,
        "ap": ap,
    }
    if warm is not None:
        is_warm = ap.index.isin(warm)
        for name, mask in (("warm", is_warm), ("cold", ~is_warm)):
            count = int(mask.sum())
            result[name] = {
                "n_customers": count,
                "map": float(ap[mask].mean()) if count else None,
                "recall": float(recall[mask].mean()) if count else None,
            }
    return result


def score_week(
    con: duckdb.DuckDBPyConnection, settings: Settings, k: int, pred: pd.DataFrame, top: int = 12
) -> dict:
    """`score` against label week k, with the warm/cold split and catalogue coverage filled in."""
    n_articles = con.execute("SELECT count(*) FROM articles").fetchall()[0][0]
    return score(pred, truth(con, settings, k), top, warm_cids(con, settings, k), n_articles)


def summary(result: dict) -> dict:
    """A `score` result without the per-customer series, ready for JSON."""
    return {name: value for name, value in result.items() if name != "ap"}
