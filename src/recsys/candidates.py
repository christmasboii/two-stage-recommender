"""Stage 1: collect a short list of candidate articles for each customer.

Every source reads only rows with ``t_dat < cutoff(k)``. `generate` returns one row per
``(cid, aid)`` with ``<source>_rank`` (1 = best) and ``<source>_score`` for each source, NaN when
that source did not return the article, and ``n_sources``.

Which candidates survive the cap
--------------------------------
Each candidate gets a weighted reciprocal-rank blend, ``sum of w / (blend_c + rank)`` over sources,
and the ``settings.n_candidates`` highest are kept (ties: lower ``aid``). An article from several
sources rises, and the weights (`CandidateParams.weights`) set the priority: own purchases first,
then co-purchase and two-tower, then same product and age-group popularity, then popularity.
Rows come back ordered by ``cid`` and then by that blend.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from recsys.config import Settings

SOURCES = ("own", "copurchase", "pop", "agepop", "product", "twotower")
CANDIDATE_COLUMNS = [
    "cid",
    "aid",
    *[f"{s}_{c}" for s in SOURCES for c in ("rank", "score")],
    "n_sources",
]


def _default_weights() -> dict[str, float]:
    return {
        "own": 1.5,
        "copurchase": 0.8,
        "twotower": 0.8,
        "product": 0.6,
        "agepop": 0.6,
        "pop": 0.4,
    }


@dataclass(frozen=True)
class CopurchaseParams:
    """Settings of the item-to-item table. Changing any of them gives a new cached file."""

    window_days: int = 42
    max_items_per_customer: int = 30  # most recent ones; a buyer of n items makes n*(n-1) pairs
    top_n: int = 50
    min_pair_count: int = 2
    shrink: float = 5.0  # pulls down scores that rest on a few shared buyers


@dataclass(frozen=True)
class CandidateParams:
    own_n: int = 30
    own_half_life_days: float = 30.0
    n_seeds: int = 12  # recent distinct items that start the co-purchase and product sources
    seed_decay: float = 0.9
    copurchase_n: int = 60
    pop_n: int = 100
    pop_days: int = 7
    product_n: int = 20
    product_days: int = 14
    blend_c: float = 20.0
    weights: dict[str, float] = field(default_factory=_default_weights)
    copurchase: CopurchaseParams = field(default_factory=CopurchaseParams)


def _fingerprint(con: duckdb.DuckDBPyConnection, start: date, end: date) -> str:
    """Identify the window's purchases, so a rebuilt database never reuses an old table."""
    n, total = con.execute(
        "SELECT count(*), coalesce(sum(hash(t_dat, cid, aid)), 0)::VARCHAR FROM tx "
        "WHERE t_dat >= ? AND t_dat < ?",
        [start, end],
    ).fetchall()[0]
    return f"{n}:{total}"


def copurchase_table(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    params: CopurchaseParams | None = None,
) -> Path:
    """Return the parquet ``(aid, other, n_both, score, rank)`` for week k, building it once.

    ``score = n_both / (sqrt(n_aid * n_other) + shrink)`` over customers in the window, which is the
    cosine between two articles' buyer sets, so an article everyone buys does not match everything.
    """
    params = params or CopurchaseParams()
    end = settings.cutoff(k)
    start = end - timedelta(days=params.window_days)
    cur = con.cursor()
    key = json.dumps([asdict(params), str(start), str(end), _fingerprint(cur, start, end)])
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    folder = Path(settings.artifacts_dir)
    path = folder / f"copurchase_w{k}_{digest}.parquet"
    if path.exists():
        return path

    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{path.stem}.{uuid.uuid4().hex}.tmp"
    query = """
        CREATE OR REPLACE TEMP TABLE cp_pairs AS
        WITH items AS (
            SELECT cid, aid, max(t_dat) AS last_dat
            FROM tx WHERE t_dat >= $start AND t_dat < $end
            GROUP BY cid, aid
            QUALIFY row_number() OVER (PARTITION BY cid ORDER BY last_dat DESC, aid) <= $cap
        ),
        n AS (SELECT aid, count(*) AS n FROM items GROUP BY aid),
        half AS (
            SELECT a.aid AS x, b.aid AS y, count(*) AS n_both
            FROM items a JOIN items b ON a.cid = b.cid AND a.aid < b.aid
            GROUP BY a.aid, b.aid HAVING count(*) >= $min_pair
        ),
        scored AS (
            SELECT x, y, n_both, n_both / (sqrt(nx.n * ny.n) + $shrink) AS score
            FROM half JOIN n nx ON nx.aid = x JOIN n ny ON ny.aid = y
        ),
        both_ways AS (
            SELECT x AS aid, y AS other, n_both, score FROM scored
            UNION ALL
            SELECT y, x, n_both, score FROM scored
        )
        SELECT aid::INT AS aid, other::INT AS other, n_both::INT AS n_both, score::DOUBLE AS score,
               row_number() OVER (PARTITION BY aid ORDER BY score DESC, other)::INT AS rank
        FROM both_ways
        QUALIFY rank <= $top_n
    """
    try:
        cur.execute(
            query,
            {
                "start": start,
                "end": end,
                "cap": params.max_items_per_customer,
                "min_pair": params.min_pair_count,
                "shrink": params.shrink,
                "top_n": params.top_n,
            },
        )
        target = str(tmp).replace("'", "''")
        cur.execute(f"COPY (FROM cp_pairs ORDER BY aid, rank) TO '{target}' (FORMAT parquet)")
        cur.execute("DROP TABLE cp_pairs")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
        cur.close()
    return path


# Each block yields (cid, aid, src, rank, score). Sums that decide a rank are done on integers:
# parallel float sums can differ in the last digit between runs and would make ties unstable.
_SQL = """
WITH target AS MATERIALIZED (
    SELECT q.cid, coalesce(c.age_bucket, -1) AS age_bucket
    FROM cand_cids q LEFT JOIN customers c USING (cid)
),
history AS MATERIALIZED (
    SELECT cid, aid, max(t_dat) AS last_dat,
           row_number() OVER (PARTITION BY cid ORDER BY max(t_dat) DESC, count(*) DESC, aid) AS rank
    FROM tx JOIN target USING (cid)
    WHERE t_dat < $cutoff
    GROUP BY cid, aid
),
own AS (
    SELECT cid, aid, 'own' AS src, rank,
           pow(0.5, date_diff('day', last_dat, $cutoff::DATE) / $half_life) AS score
    FROM history WHERE rank <= $own_n
),
seeds AS MATERIALIZED (
    SELECT cid, aid, pow($seed_decay, rank - 1) AS w FROM history WHERE rank <= $n_seeds
),
copurchase_sum AS (
    SELECT s.cid, p.other AS aid, sum(round(s.w * p.score * 1e9)::BIGINT) AS s
    FROM seeds s JOIN read_parquet($pairs) p ON p.aid = s.aid
    GROUP BY s.cid, p.other
),
copurchase AS (
    SELECT cid, aid, 'copurchase' AS src,
           row_number() OVER (PARTITION BY cid ORDER BY s DESC, aid) AS rank, s / 1e9 AS score
    FROM copurchase_sum QUALIFY rank <= $copurchase_n
),
pop_items AS (
    SELECT aid, count(*) AS score, row_number() OVER (ORDER BY count(*) DESC, aid) AS rank
    FROM tx WHERE t_dat >= $pop_start AND t_dat < $cutoff
    GROUP BY aid QUALIFY rank <= $pop_n
),
pop AS (
    SELECT cid, aid, 'pop' AS src, rank, score FROM target CROSS JOIN pop_items
),
agepop_items AS (
    SELECT coalesce(c.age_bucket, -1) AS age_bucket, t.aid, count(*) AS score,
           row_number() OVER (
               PARTITION BY coalesce(c.age_bucket, -1) ORDER BY count(*) DESC, t.aid
           ) AS rank
    FROM tx t JOIN customers c USING (cid)
    WHERE t.t_dat >= $pop_start AND t.t_dat < $cutoff
    GROUP BY 1, 2 QUALIFY rank <= $pop_n
),
agepop AS (
    SELECT cid, aid, 'agepop' AS src, rank, score
    FROM target JOIN agepop_items USING (age_bucket)
),
product_sales AS (
    SELECT a.product_code, a.aid, count(*) AS n
    FROM tx t JOIN articles a USING (aid)
    WHERE t.t_dat >= $product_start AND t.t_dat < $cutoff
    GROUP BY 1, 2
),
product_best AS (
    SELECT s.cid, p.aid, max(s.w * p.n) AS score
    FROM seeds s
    JOIN articles a ON a.aid = s.aid
    JOIN product_sales p ON p.product_code = a.product_code AND p.aid <> s.aid
    GROUP BY s.cid, p.aid
),
product AS (
    SELECT cid, aid, 'product' AS src,
           row_number() OVER (PARTITION BY cid ORDER BY score DESC, aid) AS rank, score
    FROM product_best QUALIFY rank <= $product_n
),
twotower AS (
    SELECT cid, aid, 'twotower' AS src, rank, score
    FROM cand_retrieval SEMI JOIN target USING (cid)
),
found AS (
    SELECT * FROM own
    UNION ALL SELECT * FROM copurchase
    UNION ALL SELECT * FROM pop
    UNION ALL SELECT * FROM agepop
    UNION ALL SELECT * FROM product
    UNION ALL SELECT * FROM twotower
),
wide AS (
    SELECT cid, aid, {pivot}, count(DISTINCT src) AS n_sources
    FROM found GROUP BY cid, aid
)
SELECT cid::INT AS cid, aid::INT AS aid, {columns}, n_sources::INT AS n_sources
FROM wide
QUALIFY row_number() OVER (PARTITION BY cid ORDER BY {blend} DESC, aid) <= $n_candidates
ORDER BY cid, {blend} DESC, aid
"""


def _build_sql(params: CandidateParams) -> str:
    unknown = set(params.weights) ^ set(SOURCES)
    if unknown:
        raise ValueError(f"weights must name exactly the sources {SOURCES}; check {unknown}")
    pivot = ", ".join(
        f"{agg}(CASE WHEN src = '{s}' THEN {c} END)::DOUBLE AS {s}_{c}"
        for s in SOURCES
        for c, agg in (("rank", "min"), ("score", "max"))
    )
    columns = ", ".join(f"{s}_{c}::FLOAT AS {s}_{c}" for s in SOURCES for c in ("rank", "score"))
    c = float(params.blend_c)
    blend = " + ".join(
        f"coalesce({float(params.weights[s])!r}::DOUBLE / ({c!r} + {s}_rank), 0)" for s in SOURCES
    )
    return _SQL.format(pivot=pivot, columns=columns, blend=f"({blend})")


def generate(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    cids: Sequence[int] | np.ndarray,
    retrieval: pd.DataFrame | None = None,
    params: CandidateParams | None = None,
) -> pd.DataFrame:
    """Candidates for week k. Pass customers in chunks (about 20,000) to bound memory.

    `retrieval` is the two-tower output ``(cid, aid, score, rank)``. Its columns are always present
    in the result, all NaN when it is not given. Repeated customers are returned once.
    """
    params = params or CandidateParams()
    cutoff = settings.cutoff(k)
    ids = pd.DataFrame({"cid": np.unique(np.asarray(cids, dtype=np.int32))})
    if retrieval is None:
        retrieval = pd.DataFrame({"cid": [], "aid": [], "score": [], "rank": []})
    tower = retrieval[["cid", "aid", "score", "rank"]].astype(
        {"cid": "int32", "aid": "int32", "score": "float32", "rank": "int32"}
    )
    pairs = copurchase_table(con, settings, k, params.copurchase)

    cur = con.cursor()  # keeps the registered inputs off the caller's connection
    try:
        cur.register("cand_cids", ids)
        cur.register("cand_retrieval", tower)
        out = cur.execute(
            _build_sql(params),
            {
                "cutoff": cutoff,
                "pop_start": cutoff - timedelta(days=params.pop_days),
                "product_start": cutoff - timedelta(days=params.product_days),
                "pairs": str(pairs),
                "half_life": params.own_half_life_days,
                "own_n": params.own_n,
                "n_seeds": params.n_seeds,
                "seed_decay": params.seed_decay,
                "copurchase_n": params.copurchase_n,
                "pop_n": params.pop_n,
                "product_n": params.product_n,
                "n_candidates": settings.n_candidates,
            },
        ).df()
    finally:
        cur.close()
    return out[CANDIDATE_COLUMNS]
