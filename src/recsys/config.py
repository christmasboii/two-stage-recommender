"""Paths, limits and the time split. Every module takes a `Settings` instead of hard-coding."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Paths left as None are derived from `root` (`sql_dir` from the package location)."""

    root: Path
    raw_dir: Path = None  # type: ignore[assignment]
    db_path: Path = None  # type: ignore[assignment]
    artifacts_dir: Path = None  # type: ignore[assignment]
    reports_dir: Path = None  # type: ignore[assignment]
    tmp_dir: Path = None  # type: ignore[assignment]
    sql_dir: Path = None  # type: ignore[assignment]
    start_date: date = date(2018, 9, 20)
    end_date: date = date(2020, 9, 22)
    seed: int = 42
    n_candidates: int = 100
    threads: int = 6
    memory_limit: str = "3GB"
    # Baseline windows, in days before the cutoff.
    popularity_days: int = 7
    buy_again_days: int = 28
    copurchase_days: int = 28
    # `rules` gives at most this many places to co-purchased items.
    rules_max_pairs: int = 4

    def __post_init__(self) -> None:
        root = Path(self.root)
        derived = {
            "root": root,
            "raw_dir": self.raw_dir or root / "data" / "raw",
            "db_path": self.db_path or root / "data" / "recsys.duckdb",
            "artifacts_dir": self.artifacts_dir or root / "artifacts",
            "reports_dir": self.reports_dir or root / "reports",
            "tmp_dir": self.tmp_dir or root / "data" / "tmp",
            "sql_dir": self.sql_dir or REPO_ROOT / "sql",
        }
        for name, value in derived.items():
            object.__setattr__(self, name, Path(value))

    @classmethod
    def default(cls) -> Settings:
        """The real data, inside this repository."""
        return cls(root=REPO_ROOT)

    @classmethod
    def sample(cls) -> Settings:
        """A separate root for made-up data, so it can never mix with real results."""
        return cls(root=REPO_ROOT / "data" / "sample")

    def cutoff(self, k: int) -> date:
        """First day of label week k. Predicting week k may only read `t_dat < cutoff(k)`."""
        if k < 0:
            raise ValueError(f"week must be >= 0, got {k}")
        return self.end_date - timedelta(days=7 * k + 6)

    def label_window(self, k: int) -> tuple[date, date]:
        """First and last day of label week k, both inclusive."""
        start = self.cutoff(k)
        return start, start + timedelta(days=6)
