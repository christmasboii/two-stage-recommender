from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys import features
from recsys.features import CATEGORICAL, FEATURES, SOURCE_FEATURES, add_features

K = 2


def frame(con, n_customers: int = 80, per_customer: int = 12, seed: int = 0) -> pd.DataFrame:
    """Random customer x item pairs plus some items the customers really bought."""
    rng = np.random.default_rng(seed)
    n_items = con.execute("SELECT count(*) FROM articles").fetchone()[0]
    rows = pd.DataFrame(
        {
            "cid": np.repeat(np.arange(n_customers), per_customer),
            "aid": rng.integers(0, n_items, n_customers * per_customer),
        }
    )
    bought = con.execute(
        "SELECT DISTINCT cid, aid FROM tx WHERE cid < ? AND t_dat < DATE '2020-06-15'",
        [n_customers],
    ).df()
    rows = pd.concat([rows, bought]).drop_duplicates().sample(frac=1, random_state=seed)
    rows = rows.astype("int32").reset_index(drop=True)
    for column in SOURCE_FEATURES:
        rows[column] = np.float32(1)
    return rows


def test_keeps_rows_order_and_columns(con, settings):
    cands = frame(con).assign(label=1)
    out = add_features(con, settings, K, cands)
    pd.testing.assert_frame_equal(out[["cid", "aid"]], cands[["cid", "aid"]])
    assert out.columns.tolist() == ["cid", "aid", "label", *FEATURES]
    assert (out[FEATURES].dtypes == "float32").all()
    assert len(set(FEATURES)) == len(FEATURES)
    assert set(CATEGORICAL) <= set(FEATURES)


def test_values_match_a_plain_pandas_calculation(con, settings):
    cands = frame(con)
    out = add_features(con, settings, K, cands).set_index(["cid", "aid"])
    cutoff = pd.Timestamp(settings.cutoff(K))
    tx = con.execute("SELECT t.*, product_code FROM tx t JOIN articles USING (aid)").df()
    tx = tx[tx["t_dat"] < cutoff]
    articles = con.execute("SELECT * FROM articles ORDER BY aid").df()
    checked = 0
    for (cid, aid), row in out.sample(150, random_state=1).iterrows():
        mine, item = tx[tx["cid"] == cid], tx[tx["aid"] == aid]
        assert row["cust_purchases"] == len(mine)
        for weeks in (1, 2, 4):
            expected = (item["t_dat"] >= cutoff - pd.DateOffset(days=7 * weeks)).sum()
            if len(item):
                assert row[f"item_sales_{weeks}w"] == expected
        if mine.empty:
            continue
        pair = mine[mine["aid"] == aid]
        assert row["pair_times_bought"] == len(pair)
        if len(pair):
            assert row["pair_days_since_bought"] == (cutoff - pair["t_dat"].max()).days
            checked += 1
        else:
            assert np.isnan(row["pair_days_since_bought"])
        code = articles.at[aid, "product_code"]
        assert row["pair_times_same_product"] == (mine["product_code"] == code).sum()
        kinds = articles["product_type_no"].to_numpy()[mine["aid"]]
        share = (kinds == articles.at[aid, "product_type_no"]).mean()
        assert row["pair_share_product_type"] == pytest.approx(share, abs=1e-6)
        assert row["cust_mean_price"] == pytest.approx(mine["price"].mean(), rel=1e-4)
    assert checked > 10


def test_unknown_is_null_not_zero(con, settings):
    cutoff = settings.cutoff(K)
    cold = con.execute(
        "SELECT cid FROM customers WHERE cid NOT IN (SELECT cid FROM tx WHERE t_dat < ?)", [cutoff]
    ).df()["cid"]
    assert len(cold)
    cands = pd.DataFrame({"cid": cold.astype("int32"), "aid": np.int32(0)})
    out = add_features(con, settings, K, cands.assign(**dict.fromkeys(SOURCE_FEATURES, np.nan)))
    assert (out["cust_purchases"] == 0).all()
    unknown = ["cust_days_since_last", "cust_mean_price", "pair_times_bought", "pair_price_gap",
               "pair_share_section", "own_rank"]  # fmt: skip
    assert out[unknown].isna().all().all()


def test_later_purchases_do_not_change_features(fresh_db):
    con_a, settings = fresh_db()
    con_b, _ = fresh_db()
    cutoff = settings.cutoff(K)
    con_b.execute("DELETE FROM tx WHERE t_dat >= ? AND cid % 2 = 0", [cutoff])
    con_b.execute(
        "UPDATE tx SET aid = 0, price = price * 100, channel = 1 WHERE t_dat >= ?", [cutoff]
    )
    con_b.execute(
        "INSERT INTO tx SELECT ?::DATE, cid, 1, 9.0, 1 FROM customers, range(3)", [cutoff]
    )
    cands = frame(con_a)
    before = add_features(con_a, settings, K, cands)
    pd.testing.assert_frame_equal(before, add_features(con_b, settings, K, cands))
    # The same edit one day earlier must show, or this test proves nothing.
    con_b.execute("UPDATE tx SET t_dat = t_dat - 1 WHERE t_dat = ?", [cutoff])
    features.reset(con_b)
    assert not before.equals(add_features(con_b, settings, K, cands))


def test_aggregates_are_reused_between_chunks(con, settings):
    cands = frame(con)
    whole = add_features(con, settings, K, cands)
    made = con.execute("SELECT table_oid FROM duckdb_tables() WHERE table_name = 'feat_item_w2'")
    oid = made.fetchone()
    parts = [add_features(con, settings, K, cands[cands["cid"] % 3 == i]) for i in range(3)]
    joined = pd.concat(parts).set_index(["cid", "aid"]).sort_index()
    pd.testing.assert_frame_equal(joined, whole.set_index(["cid", "aid"]).sort_index())
    again = con.execute("SELECT table_oid FROM duckdb_tables() WHERE table_name = 'feat_item_w2'")
    assert again.fetchone() == oid


def test_rejects_unknown_articles(con, settings):
    cands = frame(con).head(3)
    cands.loc[0, "aid"] = 10**6
    with pytest.raises(ValueError, match="unknown"):
        add_features(con, settings, K, cands)


def test_negative_category_codes_become_null(fresh_db):
    con, settings = fresh_db()
    con.execute("UPDATE articles SET product_type_no = -1, colour_group_code = -1 WHERE aid = 0")
    cands = frame(con).drop_duplicates("cid").assign(aid=np.int32(0))
    out = add_features(con, settings, K, cands)
    assert out[["product_type_no", "colour_group_code"]].isna().all().all()
    assert out["department_no"].notna().all()
