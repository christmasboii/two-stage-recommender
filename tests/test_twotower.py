from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import torch

from recsys import twotower as tt

K = 1
QUICK = tt.TwoTowerConfig(dim=32, attr_dim=8, hidden=64, epochs=3, batch_size=256, lr=5e-3)


@pytest.fixture(scope="module")
def model(con, settings):
    return tt.train(con, settings, K, "cpu", QUICK, verbose=False)


def test_inputs_match_a_plain_recount(con, settings):
    config = replace(QUICK, window_days=28, history_days=40, history_len=5)
    cutoff = settings.cutoff(K)
    data = tt.training_inputs(con, cutoff, config)
    tx = con.execute("SELECT DISTINCT t_dat, cid, aid FROM tx").df()
    tx["day"] = (tx.t_dat - pd.Timestamp(tt.EPOCH_DAY)).dt.days
    last = tt._day(cutoff)
    window = tx[(tx.day < last) & (tx.day >= last - 28)].sort_values(["cid", "day", "aid"])
    assert data.pair_aid.tolist() == window.aid.tolist()
    assert data.vocab_aids.tolist() == sorted(window.aid.unique())
    lookup = tt._HistoryLookup(data.history, config, torch.device("cpu"))
    seen_history = 0
    for i in np.random.default_rng(0).choice(len(data.pair_aid), 150, replace=False):
        cid, day = data.pair_cid[i], data.pair_day[i]
        mine = tx[tx.cid == cid]
        past = mine[(mine.day < day) & (mine.day >= day - 40)].sort_values(["day", "aid"])
        part = slice(data.hist_start[i], data.hist_end[i])
        assert data.history.aid[part].tolist() == past.aid.tolist()
        assert (data.history.day[part] < day).all()
        basket = slice(data.basket_start[i], data.basket_start[i] + data.basket_len[i])
        assert set(data.pair_aid[basket]) == set(mine[mine.day == day].aid)

        aids, weight = lookup(
            torch.from_numpy(data.hist_start[i : i + 1]), torch.from_numpy(data.hist_end[i : i + 1])
        )
        used = past.iloc[::-1][:5]
        assert aids[0, : len(used)].tolist() == used.aid.tolist()
        if len(used):
            seen_history += 1
            expected = 0.5 ** ((day - used.day.to_numpy()) / config.half_life_days)
            np.testing.assert_allclose(weight[0, : len(used)], expected / expected.sum(), rtol=1e-5)
        assert (weight[0, len(used) :] == 0).all()
    assert seen_history > 20


def test_false_negatives_are_masked():
    # Baskets in pair order: row 0 bought {10, 11}, row 1 {12}, row 2 {10}, row 3 {11, 13}.
    pair_aid = torch.tensor([10, 11, 12, 10, 11, 13], dtype=torch.int32)
    targets = torch.tensor([10, 12, 10, 11])
    mask = tt.false_negative_mask(
        targets, torch.tensor([0, 2, 3, 4]), torch.tensor([2, 1, 1, 2]), pair_aid
    )
    assert mask.tolist() == [
        [False, False, True, True],  # row 2 repeats the item; 11 is in the same basket
        [False, False, False, False],
        [True, False, False, False],
        [False, False, False, False],
    ]


def test_retrieve_is_exact_and_covers_cold_customers(model, con, settings):
    known = con.execute("SELECT count(*) FROM customers").fetchall()[0][0]
    cids = [3, 1, 2, 3, known + 5]
    out = tt.retrieve(model, con, settings, K, cids, topn=20, batch_size=2)
    assert out.columns.tolist() == ["cid", "aid", "score", "rank"]
    assert out.groupby("cid").size().to_dict() == {1: 20, 2: 20, 3: 20, known + 5: 20}
    assert not out.duplicated(["cid", "aid"]).any()
    assert set(out.aid) <= set(model.vocab_aids.tolist())
    assert np.isfinite(out.score).all()
    for _, mine in out.groupby("cid"):
        assert mine["rank"].tolist() == list(range(1, 21))
        assert mine.score.is_monotonic_decreasing
    full = tt.retrieve(model, con, settings, K, cids, topn=10**6)
    assert (full.groupby("cid").size() == len(model.vocab_aids)).all()
    top = full[full["rank"] <= 20].reset_index(drop=True)
    np.testing.assert_allclose(top.score, out.score, atol=1e-5)


def test_only_cold_customers(model, con, settings):
    out = tt.retrieve(model, con, settings, K, [10**6, 10**6 + 1], topn=5)
    assert len(out) == 10


def test_checkpoint_round_trip_and_wrong_week(model, con, settings, tmp_path):
    loaded = tt.load(settings, K)
    assert loaded.cutoff == settings.cutoff(K) and loaded.config == QUICK
    a, b = (tt.retrieve(m, con, settings, K, range(50), topn=10) for m in (model, loaded))
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(tt.CutoffMismatchError):
        tt.load(settings, K + 1, path=tt.checkpoint_path(settings, K))
    with pytest.raises(tt.CutoffMismatchError):
        tt.retrieve(model, con, settings, K - 1, [1])


def test_same_seed_gives_the_same_model(model, con, settings):
    again = tt.train(con, settings, K, "cpu", QUICK, save=False, verbose=False)
    for name, value in model.state_dict().items():
        assert torch.equal(value, again.state_dict()[name]), name
    other = tt.train(
        con, settings, K, "cpu", replace(QUICK, seed=1, epochs=1), save=False, verbose=False
    )
    assert not torch.equal(other.id_emb.weight, model.id_emb.weight)


def test_beats_random_on_held_out_days(con, settings):
    result = tt.holdout_recall(con, settings, K, "cpu", QUICK, ns=(12, 50), verbose=False)
    print(result)
    assert result["until"] == settings.cutoff(K).isoformat()
    assert result["two_tower"][12] > 2 * result["random"][12]
    assert result["two_tower"][50] > 1.3 * result["random"][50]
    assert result["log"][-1]["loss"] < result["log"][0]["loss"]


def _assert_same(a, b):
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    else:
        for name in vars(a):
            _assert_same(getattr(a, name), getattr(b, name))


def test_purchases_from_the_cutoff_on_change_nothing(fresh_db):
    con_a, settings_a = fresh_db()
    con_b, settings_b = fresh_db()
    k = 2
    cutoff = settings_b.cutoff(k)
    insert = (
        "INSERT INTO tx (t_dat, cid, aid) SELECT ?::DATE, range % 50, range % 9 FROM range(900)"
    )
    con_b.execute("DELETE FROM tx WHERE t_dat >= ? AND cid % 2 = 0", [cutoff])
    con_b.execute("UPDATE tx SET aid = (aid + 7) % 300 WHERE t_dat >= ?", [cutoff])
    con_b.execute(insert, [cutoff])
    config = replace(QUICK, epochs=1)
    before = tt.training_inputs(con_a, cutoff, config)
    _assert_same(before, tt.training_inputs(con_b, cutoff, config))

    found = [
        tt.retrieve(tt.train(c, s, k, "cpu", config, verbose=False), c, s, k, range(80), topn=30)
        for c, s in ((con_a, settings_a), (con_b, settings_b))
    ]
    pd.testing.assert_frame_equal(*found, check_exact=True)

    con_b.execute(insert, [cutoff - timedelta(days=1)])
    after = tt.training_inputs(con_b, cutoff, config)
    assert len(after.pair_aid) != len(before.pair_aid)


def test_recent_purchases_weigh_more():
    as_of = tt.EPOCH_DAY + timedelta(days=100)
    days = np.array([99, 92, 85], dtype=np.int32)
    weight = tt._pair_weights(days, as_of, replace(QUICK, pair_half_life_days=7))
    np.testing.assert_allclose(weight / weight[0], [1, 0.5, 0.25], rtol=1e-5)
    assert weight.mean() == pytest.approx(1, abs=1e-5)
    assert (tt._pair_weights(days, as_of, replace(QUICK, pair_half_life_days=0)) == 1).all()


def test_pair_scores_agree_with_the_search(model, con, settings):
    known = con.execute("SELECT count(*) FROM customers").fetchall()[0][0]
    found = tt.retrieve(model, con, settings, K, [*range(40), known + 5], topn=15)
    rows = found.sample(frac=1, random_state=0)
    out = tt.pair_scores(model, con, settings, K, rows, batch_size=64)
    assert out.index.equals(rows.index)
    np.testing.assert_allclose(out["twotower_match"], rows["score"], atol=1e-5)
    # An item is most like itself, and a customer with no history has nothing to compare with.
    last = con.execute(
        "SELECT cid, max(aid) AS aid FROM tx t WHERE t_dat < ? AND t_dat = (SELECT max(t_dat) "
        "FROM tx u WHERE u.cid = t.cid AND u.t_dat < ?) AND cid < 40 GROUP BY cid ORDER BY cid",
        [settings.cutoff(K)] * 2,
    ).df()
    same = tt.pair_scores(model, con, settings, K, last)
    np.testing.assert_allclose(same[["twotower_like_newest", "twotower_like_recent"]], 1, atol=1e-5)
    cold = out[rows["cid"] == known + 5]
    assert cold["twotower_match"].notna().all()
    assert cold[["twotower_like_newest", "twotower_like_recent"]].isna().all().all()
    with pytest.raises(tt.CutoffMismatchError):
        tt.pair_scores(model, con, settings, K - 1, rows)
