from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.features import FEATURES
from recsys.ranker import Ranker, predict, sample_negatives, top_k, train

SMALL = {"num_leaves": 7, "min_data_in_leaf": 5}


def frame(n_customers: int = 120, n_items: int = 40, week: int = 2, seed: int = 0) -> pd.DataFrame:
    """Candidates whose label depends on own_score, with noise in every other column."""
    rng = np.random.default_rng(seed)
    n = n_customers * n_items
    out = pd.DataFrame(rng.random((n, len(FEATURES)), dtype=np.float32), columns=FEATURES)
    out.insert(0, "cid", np.repeat(np.arange(n_customers, dtype=np.int32), n_items))
    out.insert(1, "aid", np.tile(np.arange(n_items, dtype=np.int32), n_customers))
    out["week"] = week
    out["label"] = (out["own_score"] > 0.93).astype("int8")
    return out


def test_sampling_keeps_positives_and_caps_negatives():
    data = frame()
    data.loc[data["cid"] == 5, "label"] = 0
    out = sample_negatives(data, negatives=6, seed=1)
    with_positive = data.groupby("cid")["label"].sum().loc[lambda s: s > 0]
    assert 5 not in set(out["cid"])
    assert out.groupby("cid")["label"].sum().to_dict() == with_positive.to_dict()
    assert ((1 - out["label"]).groupby(out["cid"]).sum() == 6).all()
    shuffled = sample_negatives(data.sample(frac=1, random_state=3), negatives=6, seed=1)
    pd.testing.assert_frame_equal(out, shuffled)
    assert not out.equals(sample_negatives(data, negatives=6, seed=2))


def test_learns_early_stops_and_round_trips(settings, tmp_path):
    model = train(
        sample_negatives(frame(), 15), settings, valid=frame(seed=1), params=SMALL,
        rounds=200, early_stopping=10,
    )  # fmt: skip
    assert 1 <= model.rounds < 200
    test = frame(seed=2)
    top = predict(model, test, fallback=[])
    best = top[top["rank"] == 1].merge(test, on=["cid", "aid"])
    assert best["label"].mean() > 0.9
    assert best["label"].mean() > 3 * test["label"].mean()
    model.save(tmp_path / "ranker")
    loaded = Ranker.load(tmp_path / "ranker")
    assert loaded.features == model.features == FEATURES
    np.testing.assert_allclose(loaded.score(test), model.score(test))


def test_files_and_frame_give_the_same_model(settings, tmp_path):
    parts = [frame(week=2), frame(week=3, seed=1)]
    paths = []
    for i, part in enumerate(parts):
        paths.append(tmp_path / f"{i}.parquet")
        part.sample(frac=1, random_state=0).to_parquet(paths[-1])
    subset = [f for f in FEATURES if not f.startswith("twotower")]
    a = train(paths, settings, params=SMALL, rounds=8, features=subset)
    b = train(pd.concat(parts), settings, params=SMALL, rounds=8, features=subset)
    assert a.rounds == b.rounds == 8
    np.testing.assert_allclose(a.score(parts[0]), b.score(parts[0]))


def test_empty_training_data_is_an_error(settings):
    with pytest.raises(ValueError, match="no training rows"):
        train(frame().head(0), settings)


def test_top_k_orders_breaks_ties_and_fills():
    scored = pd.DataFrame(
        {"cid": [1, 1, 1, 2], "aid": [9, 4, 7, 3], "score": [0.5, 0.5, 0.9, 0.1]}
    )
    out = top_k(scored, fallback=[3, 7, 8, 9, 10], cids=[2, 1, 6], k=4)
    lists = out.sort_values(["cid", "rank"]).groupby("cid")["aid"].agg(list).to_dict()
    assert lists == {1: [7, 4, 9, 3], 2: [3, 7, 8, 9], 6: [3, 7, 8, 9]}
    assert out.groupby("cid")["rank"].agg(list).tolist() == [[1, 2, 3, 4]] * 3
    assert top_k(scored, [], k=2)["rank"].max() == 2
