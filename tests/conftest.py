"""Shared fixtures: one small made-up dataset per test session."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from recsys import data
from recsys.config import Settings
from recsys.synth import write_synthetic


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Settings on a temp root whose database is already built. Treat the data as read-only."""
    made = Settings(root=tmp_path_factory.mktemp("recsys"), threads=2, memory_limit="1GB")
    write_synthetic(made.raw_dir, n_customers=600, n_articles=300, n_weeks=20, seed=7)
    data.build(made)
    # An open database is locked on Windows, so `fresh_db` copies this untouched snapshot.
    shutil.copyfile(made.db_path, made.root / "snapshot.duckdb")
    return made


@pytest.fixture(scope="session")
def con(settings: Settings) -> Iterator[duckdb.DuckDBPyConnection]:
    """Shared connection. Do not change customers, articles or tx here; use `fresh_db`."""
    connection = data.connect(settings)
    yield connection
    connection.close()


@pytest.fixture
def fresh_db(
    settings: Settings, tmp_path: Path
) -> Iterator[Callable[[], tuple[duckdb.DuckDBPyConnection, Settings]]]:
    """Factory of private `(con, settings)` copies that a test may change (leakage tests)."""
    opened: list[duckdb.DuckDBPyConnection] = []

    def make() -> tuple[duckdb.DuckDBPyConnection, Settings]:
        root = tmp_path / f"copy{len(opened)}"
        root.mkdir()
        own = replace(
            settings,
            root=root,
            db_path=root / "recsys.duckdb",
            artifacts_dir=root / "artifacts",
            reports_dir=root / "reports",
            tmp_dir=root / "tmp",
        )
        shutil.copyfile(settings.root / "snapshot.duckdb", own.db_path)
        connection = data.connect(own)
        opened.append(connection)
        return connection, own

    yield make
    for connection in opened:
        connection.close()
