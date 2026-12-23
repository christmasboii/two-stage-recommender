from __future__ import annotations

from collections import Counter
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from recsys import evaluate
from recsys.baselines import buy_again, popularity, rules

METHODS = [popularity, buy_again, rules]


@pytest.fixture(scope="module")
def everyone(con) -> np.ndarray:
    return con.execute("SELECT cid FROM customers").df()["cid"].to_numpy()


def _lists(pred: pd.DataFrame) -> dict[int, list[int]]:
    return pred.sort_values(["cid", "rank"]).groupby("cid")["aid"].agg(list).to_dict()


def _before(settings, days: int) -> pd.Timestamp:
    return pd.Timestamp(settings.cutoff(1) - timedelta(days=days))


def _tx(con) -> pd.DataFrame:
    return con.execute("SELECT * FROM tx").df()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 5])
def test_twelve_distinct_items_ranked_one_to_twelve(con, settings, everyone, method, k):
    pred = method(con, settings, k, everyone)
    assert list(pred.columns) == ["cid", "aid", "rank"]
    assert set(pred["cid"]) == set(everyone)
    assert not pred.duplicated(["cid", "aid"]).any()
    assert pred.groupby("cid")["rank"].agg(list).map(lambda r: r == list(range(1, 13))).all()
    assert not pred.isna().any().any()


@pytest.mark.parametrize("method", METHODS)
def test_repeatable_and_independent_of_who_else_is_asked(con, settings, everyone, method):
    full = method(con, settings, 1, everyone)
    pd.testing.assert_frame_equal(full, method(con, settings, 1, everyone[::-1]))
    some = [int(c) for c in everyone[:20]]
    part = method(con, settings, 1, some + some)  # repeated ids are asked once
    expected = full[full["cid"].isin(some)].reset_index(drop=True)
    pd.testing.assert_frame_equal(part, expected)


@pytest.mark.parametrize("method", METHODS)
def test_no_customers_gives_an_empty_frame(con, settings, method):
    pred = method(con, settings, 1, [])
    assert list(pred.columns) == ["cid", "aid", "rank"] and pred.empty


def test_popularity_matches_a_plain_count(con, settings):
    tx = _tx(con)
    cutoff = pd.Timestamp(settings.cutoff(1))
    past = tx[tx["t_dat"] < cutoff]
    recent = Counter(past.loc[past["t_dat"] >= _before(settings, 7), "aid"])
    overall = Counter(past["aid"])
    n_items = con.execute("SELECT count(*) FROM articles").fetchone()[0]
    expected = sorted(range(n_items), key=lambda a: (-recent[a], -overall[a], a))[:12]
    assert _lists(popularity(con, settings, 1, [0]))[0] == expected


def test_buy_again_puts_own_items_first_then_popularity(con, settings, everyone):
    tx = _tx(con)
    cutoff = pd.Timestamp(settings.cutoff(1))
    start = _before(settings, settings.buy_again_days)
    recent = tx[(tx["t_dat"] >= start) & (tx["t_dat"] < cutoff)]
    popular = _lists(popularity(con, settings, 1, [0]))[0]
    now = tx[(tx["t_dat"] >= _before(settings, settings.popularity_days)) & (tx["t_dat"] < cutoff)]
    sales = Counter(now["aid"])
    lists = _lists(buy_again(con, settings, 1, everyone))
    for cid in everyone[:150]:
        mine = recent[recent["cid"] == cid].groupby("aid")["t_dat"].agg(["max", "size"])
        order = [(-mine["max"][a].value, -sales[a], -mine["size"][a], a) for a in mine.index]
        own = [row[-1] for row in sorted(order)][:12]
        expected = (own + [a for a in popular if a not in own])[:12]
        assert lists[cid] == expected


def test_rules_matches_a_plain_python_version(con, settings, everyone):
    tx = _tx(con)
    customers = con.execute("SELECT cid, age_bucket FROM customers").df()
    bucket = customers.set_index("cid")["age_bucket"]
    cutoff = pd.Timestamp(settings.cutoff(1))
    past = tx[tx["t_dat"] < cutoff]
    window = past[past["t_dat"] >= _before(settings, settings.copurchase_days)]
    week = past[past["t_dat"] >= _before(settings, settings.popularity_days)]
    baskets = window.groupby("cid")["aid"].agg(set)
    assert baskets.map(len).max() <= 30  # so the basket cap does not matter here
    buyers = Counter(a for items in baskets for a in items)
    together = Counter((a, b) for items in baskets for a in items for b in items if a != b)
    popular = _lists(popularity(con, settings, 1, [0]))[0]
    by_age = {
        b: Counter(group["aid"]) for b, group in week.groupby(week["cid"].map(bucket))
    }
    again = _lists(buy_again(con, settings, 1, everyone))
    got = _lists(rules(con, settings, 1, everyone))
    with_pairs = 0
    for cid in everyone[:150]:
        own = [a for a in again[cid] if a in baskets.get(cid, set())]
        weight: Counter = Counter()
        for (src, other), n in together.items():
            if src in own and n >= 2 and other not in own:
                weight[other] += n / buyers[src]
        pairs = sorted(weight, key=lambda a: (-round(weight[a], 9), a))[: settings.rules_max_pairs]
        with_pairs += bool(pairs)
        ages = by_age.get(bucket[cid], Counter())
        aged = sorted(ages, key=lambda a: (-ages[a], a))[:12]
        assert got[cid] == list(dict.fromkeys(own + pairs + aged + popular))[:12]
    assert with_pairs > 20


def test_small_catalogue_returns_every_item(fresh_db):
    con, settings = fresh_db()
    con.execute("DELETE FROM tx WHERE aid >= 5")
    con.execute("DELETE FROM articles WHERE aid >= 5")
    for method in METHODS:
        assert sorted(_lists(method(con, settings, 1, [0]))[0]) == [0, 1, 2, 3, 4]


def test_personal_methods_beat_popularity_on_validation(con, settings):
    truth = evaluate.truth(con, settings, 1)
    cids = truth["cid"].unique()
    scores = {m.__name__: evaluate.score_week(con, settings, 1, m(con, settings, 1, cids))
              for m in METHODS}
    assert scores["buy_again"]["map"] > scores["popularity"]["map"]
    assert scores["popularity"]["cold"]["n_customers"] > 0
    assert 0 < scores["popularity"]["coverage"] < scores["rules"]["coverage"] <= 1
