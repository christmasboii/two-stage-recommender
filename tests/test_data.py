from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from recsys import data
from recsys.config import REPO_ROOT, Settings
from recsys.synth import write_synthetic


@pytest.fixture
def small(tmp_path: Path) -> Settings:
    made = Settings(root=tmp_path, threads=2, memory_limit="1GB")
    write_synthetic(made.raw_dir, n_customers=80, n_articles=40, n_weeks=8, seed=1)
    return made


def _edit_tx(settings: Settings, change) -> None:
    path = settings.raw_dir / "transactions_train.csv"
    frame = pd.read_csv(path, dtype=str)
    change(frame).to_csv(path, index=False)


def test_time_split_matches_design():
    s = Settings.default()
    assert s.label_window(0) == (date(2020, 9, 16), date(2020, 9, 22))
    assert s.label_window(1) == (date(2020, 9, 9), date(2020, 9, 15))
    assert s.label_window(5) == (date(2020, 8, 12), date(2020, 8, 18))
    assert s.cutoff(1) == date(2020, 9, 9)
    with pytest.raises(ValueError):
        s.cutoff(-1)


def test_sql_dir_does_not_follow_root(tmp_path: Path):
    assert Settings(root=tmp_path).sql_dir == REPO_ROOT / "sql"


def test_tables_have_contract_columns(con):
    def columns(table):
        return dict(con.execute(f"SELECT name, type FROM pragma_table_info('{table}')").fetchall())

    assert columns("tx") == {
        "t_dat": "DATE", "cid": "INTEGER", "aid": "INTEGER", "price": "FLOAT", "channel": "INTEGER",
    }
    assert list(columns("customers")) == [
        "cid", "customer_id", "age", "age_bucket", "club_member_status",
        "fashion_news_frequency", "postal_code",
    ]
    assert list(columns("articles")) == [
        "aid", "article_id", "product_code", "prod_name", "product_type_no",
        "graphical_appearance_no", "colour_group_code", "department_no", "index_code",
        "index_group_no", "section_no", "garment_group_no",
    ]
    assert columns("articles")["article_id"] == "VARCHAR"


def test_loaded_rows_equal_csv_rows(settings, con):
    raw = pd.read_csv(settings.raw_dir / "transactions_train.csv", dtype={"article_id": str})
    got = con.execute(
        """SELECT strftime(t.t_dat, '%Y-%m-%d') AS t_dat, c.customer_id, a.article_id,
                  t.channel AS sales_channel_id
           FROM tx t JOIN customers c USING (cid) JOIN articles a USING (aid)"""
    ).df()
    keys = ["t_dat", "customer_id", "article_id", "sales_channel_id"]
    left = raw[keys].sort_values(keys).reset_index(drop=True)
    right = got[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_tx_is_stored_in_date_order(con):
    dates = con.execute("SELECT t_dat FROM tx").df()["t_dat"]
    assert dates.is_monotonic_increasing


def test_report_contents(settings):
    report = json.loads((settings.reports_dir / "data_checks.json").read_text())
    assert report["ok"] and all(c["ok"] for c in report["checks"])
    raw = pd.read_csv(settings.raw_dir / "transactions_train.csv", dtype=str)
    assert report["info"]["rows"]["tx"] == len(raw)
    duplicates = int(raw.duplicated().sum())
    assert duplicates > 0
    assert report["info"]["exact_duplicate_rows_kept"] == duplicates


def test_synthetic_has_history_cold_customers_and_nulls(settings, con):
    for k in range(6):
        cold, warm = con.execute(
            """SELECT count(DISTINCT cid) FILTER (first >= $1), count(DISTINCT cid)
                      FILTER (first < $1)
               FROM (SELECT cid, t_dat, min(t_dat) OVER (PARTITION BY cid) AS first FROM tx)
               WHERE t_dat BETWEEN $1 AND $2""",
            list(settings.label_window(k)),
        ).fetchone()
        assert warm > 50
        if k < 2:
            assert cold > 0
    first = con.execute("SELECT min(t_dat) FROM tx").fetchone()[0]
    assert (settings.cutoff(5) - first).days >= 70
    assert con.execute("SELECT count(*) FROM customers WHERE age IS NULL").fetchone()[0] > 0
    assert con.execute(
        "SELECT count(*) FROM customers WHERE (age IS NULL) <> (age_bucket = 0)"
    ).fetchone()[0] == 0


def test_synthetic_is_deterministic(tmp_path: Path):
    for name in ("a", "b"):
        write_synthetic(tmp_path / name, 50, 30, 6, seed=3)
    for file in ("articles.csv", "customers.csv", "transactions_train.csv"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()


def test_build_from_zip(small: Settings):
    for csv in list(small.raw_dir.glob("*.csv")):
        with zipfile.ZipFile(f"{csv}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(csv, csv.name)
        csv.unlink()
    assert data.build(small)["ok"]
    assert not list(small.raw_dir.glob("*.part"))


def test_missing_source_is_named(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="customers.csv"):
        data.build(Settings(root=tmp_path))


def test_build_is_reused_until_the_source_changes(small: Settings):
    data.build(small)
    with data.connect(small) as con:
        con.execute("CREATE TABLE marker AS SELECT 1 AS x")
        con.execute("DELETE FROM tx")
    data.build(small)
    with data.connect(small) as con:
        assert con.execute("SELECT count(*) FROM tx").fetchone()[0] == 0  # reused, not reloaded
    _edit_tx(small, lambda f: pd.concat([f, f.tail(1)]))
    assert data.build(small)["info"]["rows"]["tx"] > 0


@pytest.mark.parametrize(
    ("column", "value", "check"),
    [
        ("customer_id", "f" * 64, "tx_orphan_customers"),
        ("article_id", "0999999999", "tx_orphan_articles"),
        ("customer_id", None, "tx_null_ids_or_dates"),
        ("t_dat", "2020-09-23", "tx_last_date"),
        ("t_dat", "2018-09-19", "tx_first_date_not_before_start"),
    ],
)
def test_bad_rows_fail_the_build(small: Settings, column, value, check):
    def change(frame):
        frame.loc[frame.index[-1], column] = value
        return frame

    _edit_tx(small, change)
    with pytest.raises(data.DataCheckError, match=check):
        data.build(small)
    report = json.loads((small.reports_dir / "data_checks.json").read_text())
    assert not report["ok"]
    assert check in {c["name"] for c in report["checks"] if not c["ok"]}


@pytest.mark.parametrize("name", data.SOURCES)
def test_wrong_header_is_named_and_removes_nothing(small: Settings, name):
    data.build(small)
    saved = (small.reports_dir / "data_checks.json").read_bytes()
    path = small.raw_dir / f"{name}.csv"
    frame = pd.read_csv(path, dtype=str)
    frame.rename(columns={frame.columns[1]: "surprise"}).to_csv(path, index=False)
    with pytest.raises(data.DataCheckError, match=name):
        data.build(small)
    assert (small.reports_dir / "data_checks.json").read_bytes() == saved


def test_swapped_transaction_columns_are_refused(small: Settings):
    _edit_tx(small, lambda f: f[["t_dat", "customer_id", "article_id", *f.columns[:2:-1]]])
    with pytest.raises(data.DataCheckError, match="must have the columns"):
        data.build(small)


@pytest.mark.parametrize("name", ["customers", "transactions_train"])
def test_garbage_row_gives_a_data_error(small: Settings, name):
    with (small.raw_dir / f"{name}.csv").open("a", encoding="utf-8") as file:
        file.write("not,a,real,row,at,all,x\n")
    with pytest.raises(data.DataCheckError, match="could not be loaded"):
        data.build(small)


def test_empty_file_is_refused(small: Settings):
    (small.raw_dir / "articles.csv").write_text("")
    with pytest.raises(data.DataCheckError, match="articles"):
        data.build(small)


def test_damaged_database_is_named(tmp_path: Path):
    own = Settings(root=tmp_path)
    own.db_path.parent.mkdir(parents=True, exist_ok=True)
    own.db_path.write_bytes(b"not a database" * 1000)
    with pytest.raises(data.DatabaseOpenError, match="cannot open"):
        data.connect(own)


def test_lost_leading_zeros_fail_the_build(small: Settings):
    _edit_tx(small, lambda f: f.assign(article_id=f["article_id"].str.lstrip("0")))
    with pytest.raises(data.DataCheckError, match="tx_leading_zero_kept"):
        data.build(small)


def test_duplicate_article_ids_fail_the_build(small: Settings):
    path = small.raw_dir / "articles.csv"
    frame = pd.read_csv(path, dtype=str)
    pd.concat([frame, frame]).to_csv(path, index=False)
    with pytest.raises(data.DataCheckError, match="tx_rows_kept_through_joins"):
        data.build(small)


def test_fresh_db_is_a_private_copy(con, fresh_db):
    before = con.execute("SELECT count(*) FROM tx").fetchone()[0]
    own, own_settings = fresh_db()
    own.execute("DELETE FROM tx")
    assert con.execute("SELECT count(*) FROM tx").fetchone()[0] == before
    assert own_settings.db_path.exists()
