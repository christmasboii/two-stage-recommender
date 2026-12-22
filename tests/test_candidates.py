from dataclasses import replace
from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from recsys.candidates import (
    CANDIDATE_COLUMNS,
    SOURCES,
    CandidateParams,
    CopurchaseParams,
    copurchase_table,
    generate,
)
from recsys.config import Settings

K = 1
LOOSE = CopurchaseParams(min_pair_count=1, shrink=0.0)


@pytest.fixture
def tiny(tmp_path):
    """Hand-made shop. Purchases are given as (days before the cutoff, cid, aid)."""
    opened = []

    def make(purchases, ages=(2, 2, 3, 3, None), products=(1, 1, 2, 3, 4, 5)):
        settings = Settings(root=tmp_path / str(len(opened)))
        con = duckdb.connect()
        opened.append(con)
        con.execute("CREATE TABLE customers (cid INT, age_bucket INT)")
        con.executemany("INSERT INTO customers VALUES (?, ?)", list(enumerate(ages)))
        con.execute("CREATE TABLE articles (aid INT, product_code INT)")
        con.executemany("INSERT INTO articles VALUES (?, ?)", list(enumerate(products)))
        con.execute("CREATE TABLE tx (t_dat DATE, cid INT, aid INT)")
        cutoff = settings.cutoff(K)
        rows = [(cutoff - timedelta(days=d), c, a) for d, c, a in purchases]
        con.executemany("INSERT INTO tx VALUES (?, ?, ?)", rows)
        return con, settings

    yield make
    for con in opened:
        con.close()


def rows_of(frame, cid, source):
    got = frame[(frame.cid == cid) & frame[f"{source}_rank"].notna()]
    return got.sort_values(f"{source}_rank")


def test_own_purchases_by_recency(tiny):
    con, settings = tiny([(30, 0, 3), (1, 0, 2), (60, 0, 3), (400, 0, 4)])
    own = rows_of(generate(con, settings, K, [0]), 0, "own")
    assert own.aid.tolist() == [2, 3, 4]
    assert own.own_rank.tolist() == [1, 2, 3]
    assert own.own_score.iloc[1] == pytest.approx(0.5)


def test_copurchase_scores_damp_popular_items(tiny):
    # 2 and 3 share two buyers. 5 is bought by everyone, so it matches 2 less than 3 does.
    con, settings = tiny(
        [(20, 0, 2), (20, 0, 3), (20, 1, 2), (20, 1, 3), (20, 0, 5), (20, 1, 5)]
        + [(20, 2, 5), (20, 3, 5), (100, 0, 4)]
    )
    pairs = pd.read_parquet(copurchase_table(con, settings, K, LOOSE))
    score = pairs.set_index(["aid", "other"]).score
    assert score[(2, 3)] == pytest.approx(1.0)
    assert score[(2, 5)] == pytest.approx(2 / np.sqrt(2 * 4))
    assert score[(2, 5)] == score[(5, 2)]
    assert 4 not in set(pairs.aid)  # outside the window
    assert pairs[pairs.aid == 2].sort_values("rank").other.tolist() == [3, 5]

    con.execute("INSERT INTO tx VALUES (?, 4, 2)", [settings.cutoff(K) - timedelta(days=50)])
    params = CandidateParams(copurchase=LOOSE)
    found = rows_of(generate(con, settings, K, [4], params=params), 4, "copurchase")
    assert found.aid.tolist() == [3, 5]
    assert found.copurchase_score.iloc[0] == pytest.approx(1.0)


def test_heavy_buyer_is_capped_to_recent_items(tiny):
    con, settings = tiny([(d, 0, a) for d, a in ((1, 0), (2, 1), (3, 2), (4, 3))])
    params = replace(LOOSE, max_items_per_customer=2)
    pairs = pd.read_parquet(copurchase_table(con, settings, K, params))
    assert set(zip(pairs.aid, pairs.other, strict=True)) == {(0, 1), (1, 0)}


def test_copurchase_is_cached_per_settings_and_data(tiny):
    con, settings = tiny([(5, 0, 2), (5, 0, 3)])
    first = copurchase_table(con, settings, K, LOOSE)
    stamp = first.stat().st_mtime_ns
    assert copurchase_table(con, settings, K, LOOSE) == first
    assert first.stat().st_mtime_ns == stamp
    assert copurchase_table(con, settings, K, replace(LOOSE, top_n=1)) != first
    con.execute("INSERT INTO tx VALUES (?, 1, 2)", [settings.cutoff(K) - timedelta(days=1)])
    assert copurchase_table(con, settings, K, LOOSE) != first
    assert not list(settings.artifacts_dir.glob("*.tmp"))


def test_popularity_age_and_same_product(tiny):
    con, settings = tiny(
        [(1, 0, 0), (1, 1, 3), (2, 1, 3), (3, 1, 3), (7, 2, 4), (7, 3, 4), (8, 2, 2), (10, 1, 1)]
    )
    out = generate(con, settings, K, [0, 2, 4])
    pop = rows_of(out, 0, "pop")
    assert pop.aid.tolist() == [3, 4, 0]  # day 7 counts, day 8 does not
    assert pop.pop_score.tolist() == [3, 2, 1]
    assert rows_of(out, 0, "agepop").aid.tolist() == [3, 0]
    assert rows_of(out, 2, "agepop").aid.tolist() == [4]
    # Customer 0 owns article 0; article 1 is the same product and still sells.
    assert rows_of(out, 0, "product").aid.tolist() == [1]
    # Customer 4 has no history and no age: popularity still answers.
    assert out[out.cid == 4].aid.tolist() == [3, 4, 0]


def test_retrieval_is_merged_and_counted(tiny):
    con, settings = tiny([(1, 0, 0)])
    retrieval = pd.DataFrame(
        {"cid": [0, 0, 3], "aid": [0, 5, 5], "score": [0.9, 0.2, 0.1], "rank": [1, 2, 1]}
    )
    out = generate(con, settings, K, [0], retrieval=retrieval).set_index("aid")
    assert out.cid.unique().tolist() == [0]  # customer 3 was not asked for
    assert out.loc[0, "twotower_score"] == pytest.approx(0.9)
    assert out.loc[0, "n_sources"] == 4  # own, pop, agepop, twotower
    assert out.loc[5, "n_sources"] == 1
    assert np.isnan(out.loc[5, "own_rank"])


def test_cap_follows_the_blend(tiny):
    con, settings = tiny([(100, 0, 5), (1, 1, 1), (1, 1, 1), (1, 1, 2)])
    settings = replace(settings, n_candidates=2)
    # Own purchase first, although it no longer sells; then the best seller.
    assert generate(con, settings, K, [0]).aid.tolist() == [5, 1]


def test_shape_and_types_on_synthetic(con, settings):
    known = con.execute("SELECT count(*) FROM customers").fetchall()[0][0]
    small = replace(settings, n_candidates=40)
    cids = [*range(100), 5, 5, known + 10]
    out = generate(con, small, K, cids)
    assert list(out.columns) == CANDIDATE_COLUMNS
    assert not out.duplicated(["cid", "aid"]).any()
    assert set(out.cid) == set(cids)
    assert out.groupby("cid").size().max() == 40
    assert out.dtypes[["cid", "aid", "n_sources"]].eq("int32").all()
    assert out.drop(columns=["cid", "aid", "n_sources"]).dtypes.eq("float32").all()
    ranks = out[[f"{s}_rank" for s in SOURCES]]
    assert (ranks.notna().sum(axis=1) == out.n_sources).all() and (out.n_sources >= 1).all()
    assert out.twotower_rank.isna().all()
    for source in SOURCES[:-1]:
        assert out[f"{source}_rank"].notna().any(), source


def test_chunks_give_the_same_rows(con, settings):
    whole = generate(con, settings, K, range(60))
    parts = [generate(con, settings, K, range(a, a + 20)) for a in (0, 20, 40)]
    pd.testing.assert_frame_equal(whole, pd.concat(parts, ignore_index=True))


def test_purchases_from_the_cutoff_on_change_nothing(fresh_db):
    con_a, settings_a = fresh_db()
    con_b, settings_b = fresh_db()
    k = 2
    cutoff = settings_b.cutoff(k)
    con_b.execute("DELETE FROM tx WHERE t_dat >= ? AND cid % 2 = 0", [cutoff])
    con_b.execute("UPDATE tx SET aid = (aid + 7) % 300 WHERE t_dat >= ?", [cutoff])
    con_b.execute(
        "INSERT INTO tx (t_dat, cid, aid) SELECT ?::DATE, range % 50, 3 FROM range(2000)", [cutoff]
    )
    a = generate(con_a, settings_a, k, range(200))
    pd.testing.assert_frame_equal(a, generate(con_b, settings_b, k, range(200)), check_exact=True)
    # The same change one day earlier must show, or this test could not catch a leak.
    con_b.execute(
        "INSERT INTO tx (t_dat, cid, aid) SELECT ?::DATE, range % 50, 3 FROM range(2000)",
        [cutoff - timedelta(days=1)],
    )
    assert not a.equals(generate(con_b, settings_b, k, range(200)))
