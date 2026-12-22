"""Predictions for week k may not move when purchases on or after cutoff(k) change."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

from recsys.baselines import buy_again, popularity, rules
from recsys.evaluate import truth, warm_cids

METHODS = [popularity, buy_again, rules]


def _flood(con, day, aid: int) -> None:
    """Every customer buys `aid` (and its neighbour) on `day`: enough to change any count."""
    con.execute(
        """INSERT INTO tx SELECT $1::DATE, cid, $2 + i::INTEGER, 0.02, 2
           FROM customers, range(2) r(i)""",
        [day, aid],
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [0, 1, 3])
def test_future_purchases_do_not_change_predictions(fresh_db, method, k):
    con, settings = fresh_db()
    cids = con.execute("SELECT cid FROM customers").df()["cid"].to_numpy()
    before = method(con, settings, k, cids)
    cutoff = settings.cutoff(k)

    con.execute("UPDATE tx SET aid = 299 - aid, price = 1 WHERE t_dat >= ?", [cutoff])
    pd.testing.assert_frame_equal(before, method(con, settings, k, cids))

    _flood(con, cutoff, 200)  # the first day of the label week itself
    _flood(con, cutoff + timedelta(days=6), 210)
    pd.testing.assert_frame_equal(before, method(con, settings, k, cids))

    con.execute("DELETE FROM tx WHERE t_dat >= ?", [cutoff])
    pd.testing.assert_frame_equal(before, method(con, settings, k, cids))


@pytest.mark.parametrize("method", METHODS)
def test_the_day_before_the_cutoff_does_count(fresh_db, method):
    """Shows that the test above can fail: the same flood one day earlier changes the lists."""
    con, settings = fresh_db()
    _flood(con, settings.cutoff(1) - timedelta(days=1), 200)
    pred = method(con, settings, 1, [0, 1, 2])
    assert pred.loc[pred["aid"].isin([200, 201])].groupby("cid").size().tolist() == [2, 2, 2]


def test_warm_customers_ignore_the_label_week(fresh_db):
    con, settings = fresh_db()
    before = warm_cids(con, settings, 1).tolist()
    _flood(con, settings.cutoff(1), 200)
    assert warm_cids(con, settings, 1).tolist() == before
    assert len(truth(con, settings, 1)["cid"].unique()) == 600
