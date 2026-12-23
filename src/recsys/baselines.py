"""Hand-made recommenders the learned system has to beat.

Each returns `(cid, aid, rank)` with ranks 1..12 and no repeated item for a customer, and reads only
purchases with `t_dat < cutoff(k)`. Lists are built from tiers: a tier's items come before every
item of the next tier, and an item in several tiers keeps its best place. Global popularity is
always the last tier, and has 12 items whenever the catalogue does, so lists are always full.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd

from recsys.config import Settings

TOP = 12
_MAX_BASKET = 30  # most recent distinct items per customer used for co-purchase counts

# Sales in the recent window first; longer history and then aid settle ties and fill gaps.
_POPULAR = """
    SELECT aid, row_number() OVER (ORDER BY n_recent DESC, n_all DESC, aid) AS pos
    FROM (
        SELECT a.aid, coalesce(s.n_recent, 0) AS n_recent, coalesce(s.n_all, 0) AS n_all
        FROM articles a
        LEFT JOIN (
            SELECT aid, count(*) AS n_all, count(*) FILTER (t_dat >= $pop_from) AS n_recent
            FROM tx WHERE t_dat < $cutoff GROUP BY aid
        ) s USING (aid)
    )
    QUALIFY pos <= $top
"""

# Own items: latest purchase first. Items from the same day are ordered by what sells now.
_OWN = """
    SELECT cid, aid,
           row_number() OVER (
               PARTITION BY cid ORDER BY last_day DESC, coalesce(n_recent, 0) DESC, n DESC, aid
           ) AS pos
    FROM (
        SELECT cid, aid, max(t_dat) AS last_day, count(*) AS n
        FROM tx SEMI JOIN target_cids USING (cid)
        WHERE t_dat >= $own_from AND t_dat < $cutoff
        GROUP BY cid, aid
    )
    LEFT JOIN (
        SELECT aid, count(*) AS n_recent
        FROM tx WHERE t_dat >= $pop_from AND t_dat < $cutoff GROUP BY aid
    ) USING (aid)
    QUALIFY pos <= $top
"""

_AGE_POPULAR = """
    SELECT age_bucket, aid,
           row_number() OVER (PARTITION BY age_bucket ORDER BY count(*) DESC, aid) AS pos
    FROM tx JOIN customers USING (cid)
    WHERE t_dat >= $pop_from AND t_dat < $cutoff
    GROUP BY age_bucket, aid
    QUALIFY pos <= $top
"""

# For each item a customer owns, other items bought by the same people in the window. The weight
# is the share of the owned item's buyers who also bought the other one, summed over owned items.
_PAIRS = """
    baskets AS (
        SELECT cid, aid FROM (
            SELECT cid, aid, max(t_dat) AS last_day FROM tx
            WHERE t_dat >= $pair_from AND t_dat < $cutoff GROUP BY cid, aid
        )
        QUALIFY row_number() OVER (PARTITION BY cid ORDER BY last_day DESC, aid) <= $max_basket
    ),
    buyers AS (SELECT aid, count(*) AS n FROM baskets GROUP BY aid),
    pair_counts AS (
        SELECT l.aid AS src, r.aid AS aid, count(*) AS n
        FROM baskets l JOIN baskets r ON l.cid = r.cid AND l.aid <> r.aid
        WHERE l.aid IN (SELECT aid FROM own)
        GROUP BY l.aid, r.aid
        HAVING count(*) >= 2
    ),
    pair_scores AS (
        SELECT own.cid, p.aid, round(sum(p.n / b.n), 9) AS weight
        FROM own JOIN pair_counts p ON p.src = own.aid JOIN buyers b ON b.aid = p.src
        GROUP BY own.cid, p.aid
    ),
    pairs AS (
        SELECT cid, aid, row_number() OVER (PARTITION BY cid ORDER BY weight DESC, aid) AS pos
        FROM pair_scores ANTI JOIN own USING (cid, aid)
        QUALIFY pos <= $max_pairs
    )
"""


def _run(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    cids: Sequence[int] | np.ndarray,
    ctes: str,
    tiers: str,
) -> pd.DataFrame:
    """Merge the tiers into one ranked list per customer."""
    sql = f"""
        WITH popular AS ({_POPULAR}){ctes},
        tiers AS ({tiers}
            SELECT cid, aid, 9 AS tier, pos FROM target_cids CROSS JOIN popular
        ),
        best AS (SELECT cid, aid, min(tier * 1000 + pos) AS place FROM tiers GROUP BY cid, aid)
        SELECT cid, aid,
               CAST(row_number() OVER (PARTITION BY cid ORDER BY place, aid) AS INTEGER) AS rank
        FROM best
        QUALIFY rank <= $top
        ORDER BY cid, rank
    """
    cutoff = settings.cutoff(k)
    params = {
        "cutoff": cutoff,
        "top": TOP,
        "pop_from": cutoff - timedelta(days=settings.popularity_days),
        "own_from": cutoff - timedelta(days=settings.buy_again_days),
        "pair_from": cutoff - timedelta(days=settings.copurchase_days),
        "max_pairs": settings.rules_max_pairs,
        "max_basket": _MAX_BASKET,
    }
    targets = pd.DataFrame({"cid": np.unique(np.asarray(cids, dtype=np.int32))})
    # A cursor keeps `target_cids` private, and works even when the caller's connection still
    # holds an unfinished result (DuckDB 2 refuses `register` on it then).
    with con.cursor() as cur:
        cur.register("target_cids", targets)
        return cur.execute(sql, {n: v for n, v in params.items() if f"${n}" in sql}).df()


def popularity(
    con: duckdb.DuckDBPyConnection, settings: Settings, k: int, cids: Sequence[int] | np.ndarray
) -> pd.DataFrame:
    """The same list for everyone: best sellers of the days just before the cutoff."""
    return _run(con, settings, k, cids, "", "")


def buy_again(
    con: duckdb.DuckDBPyConnection, settings: Settings, k: int, cids: Sequence[int] | np.ndarray
) -> pd.DataFrame:
    """The customer's own recent items, newest first, then popularity."""
    tiers = "SELECT cid, aid, 1 AS tier, pos FROM own UNION ALL"
    return _run(con, settings, k, cids, f", own AS ({_OWN})", tiers)


def rules(
    con: duckdb.DuckDBPyConnection, settings: Settings, k: int, cids: Sequence[int] | np.ndarray
) -> pd.DataFrame:
    """Own recent items, then co-purchased items, then the age group's best sellers."""
    ctes = f", own AS ({_OWN}), {_PAIRS}, age_popular AS ({_AGE_POPULAR})"
    tiers = """
        SELECT cid, aid, 1 AS tier, pos FROM own UNION ALL
        SELECT cid, aid, 2 AS tier, pos FROM pairs UNION ALL
        SELECT t.cid, p.aid, 3 AS tier, p.pos
        FROM target_cids t JOIN customers c USING (cid) JOIN age_popular p USING (age_bucket)
        UNION ALL
    """
    return _run(con, settings, k, cids, ctes, tiers)
