"""Ranking metrics, vectorised over customers.

`pred` holds `(cid, aid, rank)` and `truth` holds `(cid, aid)`. A prediction's position is its
place in the customer's list ordered by `rank`. Customers in `truth` without predictions score 0;
predictions for customers outside `truth` are ignored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _keys(frame: pd.DataFrame) -> np.ndarray:
    """One int64 per (cid, aid); both are non-negative int32 ids."""
    cid = frame["cid"].to_numpy(dtype=np.int64)
    return (cid << 32) | frame["aid"].to_numpy(dtype=np.int64)


def _truth_sizes(truth: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique (cid, aid) keys, the evaluated customers, and how many items each one bought."""
    keys = np.unique(_keys(truth))
    cids, sizes = np.unique(keys >> 32, return_counts=True)
    return keys, cids, sizes


def _hits(
    pred: pd.DataFrame, truth_keys: np.ndarray, cids: np.ndarray, k: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """For each hit inside the first k places: index into `cids`, and 1-based position.

    A repeated item keeps its place in the list but only its first appearance can be a hit.
    """
    pred = pred[np.isin(pred["cid"].to_numpy(), cids)]
    cid = pred["cid"].to_numpy(dtype=np.int64)
    order = np.lexsort((pred["rank"].to_numpy(), cid)) if "rank" in pred else np.argsort(
        cid, kind="stable"
    )
    cid, keys = cid[order], _keys(pred)[order]
    n = len(cid)
    starts = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]]) if n else np.empty(0, dtype=int)
    position = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n])) + 1
    if k is not None:
        inside = position <= k
        cid, keys, position = cid[inside], keys[inside], position[inside]
    first = np.zeros(len(keys), dtype=bool)
    first[np.unique(keys, return_index=True)[1]] = True
    hit = first & np.isin(keys, truth_keys)
    return np.searchsorted(cids, cid[hit]), position[hit]


def _series(values: np.ndarray, cids: np.ndarray, name: str) -> pd.Series:
    return pd.Series(values, index=pd.Index(cids.astype(np.int32), name="cid"), name=name)


def ap_at_k(pred: pd.DataFrame, truth: pd.DataFrame, k: int = 12) -> pd.Series:
    """Average precision per customer in `truth`, indexed by cid (Kaggle's definition).

    AP = sum over hits of (hits so far / position), divided by min(items bought, k).
    """
    keys, cids, sizes = _truth_sizes(truth)
    owner, position = _hits(pred, keys, cids, k)
    # `owner` is grouped and in position order, so "hits so far" is the place inside the group.
    n_hits = np.bincount(owner, minlength=len(cids))
    offset = np.cumsum(n_hits) - n_hits
    so_far = np.arange(len(owner)) - offset[owner] + 1
    total = np.bincount(owner, weights=so_far / position, minlength=len(cids))
    return _series(total / np.minimum(sizes, k), cids, "ap")


def map_at_k(pred: pd.DataFrame, truth: pd.DataFrame, k: int = 12) -> float:
    """Mean of `ap_at_k` over every customer in `truth`."""
    return float(ap_at_k(pred, truth, k).mean())


def recall_per_customer(
    pred: pd.DataFrame, truth: pd.DataFrame, k: int | None = 12
) -> pd.Series:
    """Share of each customer's distinct bought items found in the first k places."""
    keys, cids, sizes = _truth_sizes(truth)
    owner, _ = _hits(pred, keys, cids, k)
    return _series(np.bincount(owner, minlength=len(cids)) / sizes, cids, "recall")


def recall_at_k(pred: pd.DataFrame, truth: pd.DataFrame, k: int | None = 12) -> float:
    """Mean recall over customers. `k=None` uses every row and needs no `rank` column, which is
    the candidate recall of a retrieval stage."""
    return float(recall_per_customer(pred, truth, k).mean())


def paired_bootstrap(
    a: pd.Series | np.ndarray, b: pd.Series | np.ndarray, n: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Bootstrap over customers for mean(a) - mean(b), with a 95% percentile interval.

    `a` and `b` are per-customer scores. Series are matched on cid and must cover the same
    customers; arrays must already be in the same order.
    """
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        if len(a) != len(b) or not a.index.is_unique or not a.index.sort_values().equals(
            b.index.sort_values()
        ):
            raise ValueError("a and b must cover the same customers, once each")
        b = b.reindex(a.index)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.ndim != 1 or len(diff) == 0:
        raise ValueError("need at least one customer")
    rng = np.random.default_rng(seed)
    size = len(diff)
    means = np.array([diff[rng.integers(0, size, size)].mean() for _ in range(n)])
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "diff": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_customers": size,
        "n_boot": n,
    }
