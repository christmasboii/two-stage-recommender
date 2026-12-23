"""Load the raw CSVs into DuckDB and check them."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import duckdb

from recsys.config import Settings

SOURCES = ("customers", "articles", "transactions_train")
TABLES = ("customers", "articles", "tx")
N_LABEL_WEEKS = 6  # w0..w5


class DataCheckError(RuntimeError):
    """A data check failed. The full list is in reports/data_checks.json."""


class MissingDataError(FileNotFoundError):
    """A raw file is not in data/raw."""


def connect(settings: Settings, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the project database with the memory, thread and spill limits applied.

    DuckDB refuses two open connections to one file with different options in one process, so do
    not mix `read_only=True` and `read_only=False` on the same database at the same time.
    """
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(
        str(settings.db_path),
        read_only=read_only,
        config={
            "memory_limit": settings.memory_limit,
            "threads": settings.threads,
            "temp_directory": str(settings.tmp_dir),
        },
    )


def ensure_csv(raw_dir: Path, name: str) -> Path:
    """Return `name`.csv, extracting it from `name`.csv.zip first when only the zip is there."""
    csv_path = Path(raw_dir) / f"{name}.csv"
    if csv_path.exists():
        return csv_path
    zip_path = Path(raw_dir) / f"{name}.csv.zip"
    if not zip_path.exists():
        raise MissingDataError(f"neither {csv_path} nor {zip_path} exists")
    part = csv_path.with_suffix(".csv.part")  # renamed at the end, so a stop leaves no half file
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(f"{name}.csv") as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    part.replace(csv_path)
    return csv_path


def _run_sql(con: duckdb.DuckDBPyConnection, settings: Settings, name: str) -> None:
    con.execute((settings.sql_dir / name).read_text(encoding="utf-8"))


def _one(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> tuple:
    # fetchall, not fetchone: in DuckDB 2 fetchone leaves the result open on the connection.
    return con.execute(sql, params or []).fetchall()[0]


def _csv_rows(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    """Row count straight from the file, independent of the load SQL."""
    sql = """SELECT count(*) FROM read_csv(?, header = true, delim = ',', quote = '"',
             escape = '"', all_varchar = true)"""
    return _one(con, sql, [str(path)])[0]


def _count_duplicates(con: duckdb.DuckDBPyConnection) -> int:
    """Rows that exactly repeat another one. Goes month by month to keep memory low."""
    months = con.execute(
        "SELECT DISTINCT date_trunc('month', t_dat)::DATE FROM tx ORDER BY 1"
    ).fetchall()
    total = 0
    for (month,) in months:
        total += _one(
            con,
            """SELECT coalesce(sum(n - 1), 0)::BIGINT FROM (
                   SELECT count(*) AS n FROM tx
                   WHERE t_dat >= $1::DATE AND t_dat < $1::DATE + INTERVAL 1 MONTH
                   GROUP BY t_dat, cid, aid, price, channel)""",
            [month],
        )[0]
    return total


def _dimension_checks(
    con: duckdb.DuckDBPyConnection, table: str, text_id: str, num_id: str, csv_rows: int
) -> list[dict]:
    rows, nulls, distinct, low, high = _one(
        con,
        f"""SELECT count(*), count(*) FILTER ({text_id} IS NULL), count(DISTINCT {text_id}),
                   min({num_id}), max({num_id}) FROM {table}""",
    )
    return [
        _check(f"{table}_rows_match_csv", rows, csv_rows),
        _check(f"{table}_null_ids", nulls, 0),
        _check(f"{table}_duplicate_ids", rows - nulls - distinct, 0),
        _check(f"{table}_{num_id}_dense", [low, high], [0, rows - 1]),
    ]


def _check(name: str, value: object, expected: object) -> dict:
    return {"name": name, "ok": value == expected, "value": value, "expected": expected}


def _source_sizes(settings: Settings) -> dict[str, int]:
    paths = {name: settings.raw_dir / f"{name}.csv" for name in SOURCES}
    return {name: path.stat().st_size for name, path in paths.items() if path.exists()}


def _finished_report(settings: Settings) -> dict | None:
    """The saved report when an earlier build passed and the CSVs have not changed since."""
    path = settings.reports_dir / "data_checks.json"
    if not path.exists() or not settings.db_path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["ok"]:
        return None
    if any(report["source_bytes"].get(n) != size for n, size in _source_sizes(settings).items()):
        return None
    with connect(settings) as con:
        present = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    return report if present.issuperset(TABLES) else None


def build(settings: Settings, force: bool = False) -> dict:
    """Load the CSVs, run the data checks and write reports/data_checks.json.

    Returns the report. Raises DataCheckError when a check fails, after writing the report.
    A finished build of the same files is reused unless `force` is set.
    """
    if not force and (done := _finished_report(settings)):
        return done
    # Before anything is removed, so a missing file leaves the last report and database alone.
    paths = {name: ensure_csv(settings.raw_dir, name) for name in SOURCES}
    report_path = settings.reports_dir / "data_checks.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.unlink(missing_ok=True)

    with connect(settings) as con:
        con.execute("DROP TABLE IF EXISTS tx")
        con.execute("SET preserve_insertion_order = false")  # needs far less memory on a big load
        for variable, name in (
            ("customers_csv", "customers"),
            ("articles_csv", "articles"),
            ("transactions_csv", "transactions_train"),
        ):
            escaped = str(paths[name]).replace("'", "''")
            con.execute(f"SET VARIABLE {variable} = '{escaped}'")
        _run_sql(con, settings, "01_customers.sql")
        _run_sql(con, settings, "02_articles.sql")
        _run_sql(con, settings, "03_tx_stage.sql")

        checks = _dimension_checks(
            con, "customers", "customer_id", "cid", _csv_rows(con, paths["customers"])
        )
        checks += _dimension_checks(
            con, "articles", "article_id", "aid", _csv_rows(con, paths["articles"])
        )
        bad_articles = _one(
            con,
            """SELECT count(*) FROM articles
               WHERE length(article_id) <> 10 OR NOT starts_with(article_id, '0')""",
        )[0]
        checks.append(_check("articles_leading_zero_kept", bad_articles, 0))

        staged, nulls, bad_format, no_customer, no_article = _one(
            con,
            """SELECT count(*), count(*) FILTER (bad_null), count(*) FILTER (bad_format),
                      count(*) FILTER (cid IS NULL AND NOT bad_null),
                      count(*) FILTER (aid IS NULL AND NOT bad_null) FROM tx_stage""",
        )
        csv_rows = _csv_rows(con, paths["transactions_train"])
        checks += [
            _check("tx_rows_kept_through_joins", staged, csv_rows),
            _check("tx_null_ids_or_dates", nulls, 0),
            _check("tx_leading_zero_kept", bad_format, 0),
            _check("tx_orphan_customers", no_customer, 0),
            _check("tx_orphan_articles", no_article, 0),
        ]
        _run_sql(con, settings, "04_tx.sql")
        rows, first, last, bad_values, buyers, sold = _one(
            con,
            """SELECT count(*), min(t_dat), max(t_dat),
                      count(*) FILTER (price IS NULL OR price <= 0 OR channel IS NULL),
                      count(DISTINCT cid), count(DISTINCT aid) FROM tx""",
        )
        checks += [
            _check("tx_final_rows", rows, csv_rows),
            _check("tx_last_date", str(last), str(settings.end_date)),
            {
                "name": "tx_first_date_not_before_start",
                "ok": first is not None and first >= settings.start_date,
                "value": str(first),
                "expected": f">= {settings.start_date}",
            },
            _check("tx_missing_price_or_channel", bad_values, 0),
        ]
        weeks = {}
        for k in range(N_LABEL_WEEKS):
            window = list(settings.label_window(k))
            weeks[f"w{k}"] = _one(
                con, "SELECT count(*) FROM tx WHERE t_dat BETWEEN ? AND ?", window
            )[0]
        empty_weeks = [week for week, n in weeks.items() if n == 0]
        checks.append(_check("label_weeks_without_rows", empty_weeks, []))
        info = {
            "rows": {"customers": checks[0]["value"], "articles": checks[4]["value"], "tx": rows},
            "exact_duplicate_rows_kept": _count_duplicates(con),
            "customers_with_purchases": buyers,
            "articles_sold": sold,
            "rows_per_label_week": weeks,
        }
        con.execute("CHECKPOINT")

    report = {
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "info": info,
        "source_bytes": _source_sizes(settings),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["ok"]:
        failed = ", ".join(f"{c['name']}={c['value']}" for c in checks if not c["ok"])
        raise DataCheckError(f"data checks failed: {failed} (see {report_path})")
    return report
