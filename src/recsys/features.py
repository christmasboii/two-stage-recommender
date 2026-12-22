"""Ranker features for a candidate frame, computed in DuckDB from purchases before the cutoff.

Item and customer aggregates are built once per (connection, week) as temp tables, because callers
pass customers in chunks. Customer x item features are computed per chunk.

Unknown values stay null (NaN). A zero is a real zero: "has history, but not of this item".

Categorical features (`CATEGORICAL`) are the source's own small integer codes, passed to LightGBM as
categories. They need no fitted vocabulary, so nothing about later weeks can leak in through the
encoding, and LightGBM treats a code it did not see in training as missing.
"""

from __future__ import annotations

from collections.abc import Iterable

import duckdb
import pandas as pd

from recsys.candidates import CANDIDATE_COLUMNS
from recsys.config import Settings

SOURCE_FEATURES = [c for c in CANDIDATE_COLUMNS if c not in ("cid", "aid")]
CUSTOMER_FEATURES = [
    "cust_age",
    "cust_club_status",
    "cust_purchases",
    "cust_purchases_4w",
    "cust_days_since_last",
    "cust_mean_price",
    "cust_online_share",
    "cust_basket_size",
]
ITEM_FEATURES = [
    "item_sales_1w",
    "item_sales_2w",
    "item_sales_4w",
    "item_trend",
    "item_days_since_first_sale",
    "item_days_since_last_sale",
    "item_mean_price",
    "item_mean_buyer_age",
    "item_repeat_rate",
]
ARTICLE_FEATURES = [
    "product_type_no",
    "department_no",
    "section_no",
    "colour_group_code",
    "garment_group_no",
    "index_group_no",
]
PAIR_FEATURES = [
    "pair_times_bought",
    "pair_days_since_bought",
    "pair_times_same_product",
    "pair_days_since_same_product",
    "pair_share_product_type",
    "pair_share_department",
    "pair_share_section",
    "pair_share_colour",
    "pair_share_index_group",
    "pair_price_gap",
    "pair_age_gap",
]

# The exact order of the model's input columns.
FEATURES = SOURCE_FEATURES + CUSTOMER_FEATURES + ITEM_FEATURES + ARTICLE_FEATURES + PAIR_FEATURES
CATEGORICAL = ["cust_club_status", *ARTICLE_FEATURES]
TWO_TOWER_FEATURES = [f for f in SOURCE_FEATURES if f.startswith("twotower_")]

_CACHED = {"feat_item": "feat_item.sql", "feat_customer": "feat_customer.sql"}


def _render(settings: Settings, name: str, **values: str) -> str:
    return (settings.sql_dir / name).read_text(encoding="utf-8").format(**values)


def _temp_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute("SELECT table_name FROM duckdb_tables() WHERE temporary").fetchall()
    return {row[0] for row in rows}


def reset(con: duckdb.DuckDBPyConnection) -> None:
    """Drop the cached aggregates. Needed only if `tx` was edited on this same connection."""
    for name in _temp_tables(con):
        if name.startswith("feat_"):
            con.execute(f"DROP TABLE {name}")


def prepare(con: duckdb.DuckDBPyConnection, settings: Settings, k: int) -> dict[str, str]:
    """Build the week's item and customer aggregates if this connection lacks them.

    Only one week is kept at a time, to bound memory. Returns the temp table names.
    """
    tables = {base: f"{base}_w{k}" for base in _CACHED}
    present = _temp_tables(con)
    for old in present:
        if old.startswith("feat_") and old not in tables.values():
            con.execute(f"DROP TABLE {old}")
    for base, table in tables.items():
        if table not in present:
            sql = _render(settings, _CACHED[base], cutoff=str(settings.cutoff(k)), table=table)
            con.execute(sql)
    return tables


def add_features(
    con: duckdb.DuckDBPyConnection, settings: Settings, k: int, cands: pd.DataFrame
) -> pd.DataFrame:
    """Return `cands` with every column of `FEATURES`, same rows and order, features as float32.

    Reads only purchases with `t_dat < cutoff(k)`. Extra columns of `cands` are kept.
    """
    missing = [c for c in ("cid", "aid", *SOURCE_FEATURES) if c not in cands.columns]
    if missing:
        raise ValueError(f"candidate frame lacks {missing}")
    tables = prepare(con, settings, k)
    keys = cands[["cid", "aid"]].astype("int32").reset_index(drop=True)
    keys["feat_row"] = range(len(keys))
    con.register("feat_cands", keys)
    try:
        cutoff = str(settings.cutoff(k))
        con.execute(_render(settings, "feat_history.sql", cutoff=cutoff))
        joined = con.execute(
            _render(
                settings,
                "feat_join.sql",
                cutoff=cutoff,
                item_table=tables["feat_item"],
                customer_table=tables["feat_customer"],
            )
        ).df()
    finally:
        con.unregister("feat_cands")
        con.execute("DROP TABLE IF EXISTS feat_history")
    if len(joined) != len(cands):
        raise ValueError(
            f"{len(cands)} candidates became {len(joined)} rows: unknown or repeated ids"
        )
    computed = [f for f in FEATURES if f not in SOURCE_FEATURES]
    base = cands.drop(columns=_present(cands, computed)).reset_index(drop=True)
    base = base.astype(dict.fromkeys(SOURCE_FEATURES, "float32"))
    out = pd.concat([base, joined[computed].astype("float32")], axis=1)
    others = [c for c in out.columns if c not in FEATURES]
    return out[[*others, *FEATURES]]


def _present(frame: pd.DataFrame, names: Iterable[str]) -> list[str]:
    return [n for n in names if n in frame.columns]
