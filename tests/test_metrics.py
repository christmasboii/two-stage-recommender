from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from recsys import evaluate
from recsys.metrics import ap_at_k, map_at_k, paired_bootstrap, recall_at_k, recall_per_customer


def _pred(lists: dict[int, list[int]]) -> pd.DataFrame:
    rows = [(c, a, r) for c, items in lists.items() for r, a in enumerate(items, 1)]
    return pd.DataFrame(rows, columns=["cid", "aid", "rank"]).astype("int32")


def _truth(sets: dict[int, list[int]]) -> pd.DataFrame:
    rows = [(c, a) for c, items in sets.items() for a in items]
    return pd.DataFrame(rows, columns=["cid", "aid"]).astype("int32")


def slow_ap(actual: list[int], predicted: list[int], k: int = 12) -> float:
    """Plain-Python reference, written from Kaggle's definition."""
    bought, seen, hits, total = set(actual), set(), 0, 0.0
    for i, item in enumerate(predicted[:k], 1):
        if item in bought and item not in seen:
            hits += 1
            total += hits / i
        seen.add(item)
    return total / min(len(bought), k)


@pytest.mark.parametrize(
    ("bought", "predicted", "expected"),
    [
        ([1], [1], 1.0),
        ([1], [9, 1], 1 / 2),
        ([1, 2], [1, 9, 2], (1 / 1 + 2 / 3) / 2),
        ([1, 2, 3], [1], 1 / 3),  # fewer than 12 predictions
        ([1], [9, 8], 0.0),
        ([1, 2], [1, 1, 2], (1 / 1 + 2 / 3) / 2),  # the repeat keeps its place, counts once
        ([1, 1, 1], [1], 1.0),  # the same item bought three times is one distinct item
        ([1], [*range(100, 112), 1], 0.0),  # place 13 is too late
        (list(range(20)), list(range(12)), 1.0),  # 20 bought: divide by 12, not 20
        (list(range(20)), [0], 1 / 12),
    ],
)
def test_hand_worked_cases(bought, predicted, expected):
    assert map_at_k(_pred({5: predicted}), _truth({5: bought})) == pytest.approx(expected)
    assert slow_ap(bought, predicted) == pytest.approx(expected)


def test_customers_without_predictions_score_zero_and_extras_are_ignored():
    ap = ap_at_k(_pred({1: [7], 3: [7]}), _truth({1: [7], 2: [7]}))
    assert ap.to_dict() == {1: 1.0, 2: 0.0}


def test_empty_predictions():
    assert map_at_k(_pred({}), _truth({1: [7]})) == 0.0


def test_matches_slow_reference_on_random_lists():
    rng = np.random.default_rng(0)
    bought = {c: rng.integers(0, 30, rng.integers(1, 25)).tolist() for c in range(500)}
    lists = {c: rng.integers(0, 30, rng.integers(0, 20)).tolist() for c in range(520)}
    pred = _pred(lists).sample(frac=1, random_state=1)  # row order must not matter
    truth = _truth(bought).sample(frac=1, random_state=2)
    for k in (1, 5, 12):
        ap = ap_at_k(pred, truth, k)
        assert list(ap.index) == sorted(bought)
        assert ap.to_numpy() == pytest.approx([slow_ap(bought[c], lists[c], k) for c in ap.index])
        recall = recall_per_customer(pred, truth, k)
        expected = [
            len(set(bought[c]) & set(lists[c][:k])) / len(set(bought[c])) for c in recall.index
        ]
        assert recall.to_numpy() == pytest.approx(expected)


def test_candidate_recall_uses_every_row_and_needs_no_rank():
    pred = _pred({1: list(range(50))}).drop(columns="rank")
    assert recall_at_k(pred, _truth({1: [49, 99]}), k=None) == 0.5


def test_fast_enough_for_a_real_week():
    n = 70_000
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(
        {
            "cid": np.repeat(np.arange(n), 12),
            "aid": rng.integers(0, 100_000, n * 12),
            "rank": np.tile(np.arange(1, 13), n),
        }
    )
    truth = pd.DataFrame(
        {"cid": rng.integers(0, n, 200_000), "aid": rng.integers(0, 100_000, 200_000)}
    )
    start = time.perf_counter()
    ap_at_k(pred, truth)
    assert time.perf_counter() - start < 5


def test_bootstrap_interval():
    rng = np.random.default_rng(0)
    b = pd.Series(rng.random(2000), index=np.arange(2000))
    a = b + rng.normal(0.05, 0.1, 2000)
    result = paired_bootstrap(a.sample(frac=1, random_state=0), b, n=500, seed=1)
    assert 0 < result["ci_low"] < result["diff"] < result["ci_high"]
    # Normal approximation of the same interval.
    half = 1.96 * (a - b).std() / np.sqrt(2000)
    assert result["ci_high"] - result["ci_low"] == pytest.approx(2 * half, rel=0.15)
    assert paired_bootstrap(a, b, n=500, seed=1) == paired_bootstrap(a, b, n=500, seed=1)


def test_bootstrap_of_equal_scores_is_zero_and_mismatch_is_refused():
    a = pd.Series([0.1, 0.2], index=[1, 2])
    same = paired_bootstrap(a, a, n=50)
    assert (same["diff"], same["ci_low"], same["ci_high"]) == (0, 0, 0)
    with pytest.raises(ValueError, match="same customers"):
        paired_bootstrap(a, pd.Series([0.1, 0.2], index=[1, 3]))


def test_score_splits_warm_and_cold():
    truth = _truth({1: [7], 2: [8]})
    result = evaluate.score(_pred({1: [7], 2: [7]}), truth, warm=np.array([1]), n_articles=4)
    assert result["map"] == 0.5
    assert result["warm"] == {"n_customers": 1, "map": 1.0, "recall": 1.0}
    assert result["cold"] == {"n_customers": 1, "map": 0.0, "recall": 0.0}
    assert result["coverage"] == 0.25
    assert result["ap"].to_dict() == {1: 1.0, 2: 0.0}
    assert "ap" not in evaluate.summary(result)


def test_truth_is_the_label_week_only(settings, con):
    tx = con.execute("SELECT * FROM tx").df()
    start, end = (pd.Timestamp(d) for d in settings.label_window(1))
    week = tx[(tx["t_dat"] >= start) & (tx["t_dat"] <= end)]
    expected = week[["cid", "aid"]].drop_duplicates().sort_values(["cid", "aid"])
    got = evaluate.truth(con, settings, 1)
    pd.testing.assert_frame_equal(got, expected.reset_index(drop=True))
    warm = evaluate.warm_cids(con, settings, 1)
    assert set(warm) == set(tx.loc[tx["t_dat"] < start, "cid"])
