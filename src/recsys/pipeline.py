"""Command line: build -> retrieval -> tune -> final -> report.

    python -m recsys.pipeline {build,retrieval,tune,final,report,all} [--sample] [--no-twotower]

Every step can be stopped and started again: finished checkpoints, frame files and tuning trials are
reused when nothing they depend on has changed. `final` is the only step that reads the purchases of
week 0. It records the opening in reports/test_week_opened.json just before it reads them, and
refuses to run again without --force, even if it crashed after that point.

`--sample` uses made-up data in its own root (`data/sample`), and with no step named it wipes that
root and runs everything. A marker file in the root makes every output say it is synthetic.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from recsys import baselines, candidates, data, evaluate, features, ranker
from recsys.candidates import SOURCES, CandidateParams, generate
from recsys.config import Settings
from recsys.features import FEATURES, TOWER_PAIR_FEATURES, TWO_TOWER_FEATURES, add_features
from recsys.metrics import paired_bootstrap, recall_per_customer
from recsys.ranker import DEFAULT_PARAMS, Ranker, predict, sample_negatives, top_k, train

if TYPE_CHECKING:
    from recsys.twotower import TwoTower, TwoTowerConfig

TEST_WEEK, VALID_WEEK = 0, 1
TUNE_TRAIN_WEEKS = (5, 4, 3, 2)
FINAL_TRAIN_WEEKS = (5, 4, 3, 2, 1)
TT, NO_TT = "twotower", "no_twotower"
SYNTHETIC_MARKER = "SYNTHETIC_DATA.txt"
SYNTHETIC_NOTE = "SYNTHETIC DATA: made-up purchases. These numbers say nothing about real quality."

POPULARITY_DAYS = (3, 7, 14, 28)
BUY_AGAIN_DAYS = (7, 14, 28, 56, 365)
# `rules` has four settings. They are searched one after another, starting from the best windows of
# the two simpler baselines, so the reference is tuned as carefully as the system it is judged by.
RULES_GRID: dict[str, tuple[int, ...]] = {
    "copurchase_days": (14, 28, 56),
    "rules_max_pairs": (0, 2, 4, 8),
    "buy_again_days": BUY_AGAIN_DAYS,
    "popularity_days": POPULARITY_DAYS,
}
GRID: dict[str, dict] = {
    "default": {},
    "slow": {"learning_rate": 0.03, "feature_fraction": 0.6},
    "sparse": {"learning_rate": 0.03, "feature_fraction": 0.3},
}


class PipelineError(RuntimeError):
    """A step cannot run. The message says what to do; the CLI prints it without a traceback."""


@dataclass
class Options:
    device: str = "cpu"
    min_free_gb: float = 2.5
    twotower: bool = True
    chunk: int = 10_000
    negatives: int = 30
    max_rounds: int = 1000
    early_stopping: int = 50
    bootstrap: int = 1000
    force: bool = False
    grid: dict[str, dict] = field(default_factory=lambda: dict(GRID))
    tower: TwoTowerConfig | None = None
    log: Callable[[str], None] = lambda text: print(text, flush=True)


# --------------------------------------------------------------------------- small helpers


def is_synthetic(settings: Settings) -> bool:
    return (settings.root / SYNTHETIC_MARKER).exists()


def _stamp(settings: Settings) -> dict:
    synthetic = is_synthetic(settings)
    out: dict = {"synthetic": synthetic, "created": datetime.now(UTC).isoformat(timespec="seconds")}
    if synthetic:
        out["note"] = SYNTHETIC_NOTE
    return out


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    """The saved object, or None when there is no file. A damaged file stops the step."""
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise PipelineError(f"{path} is damaged ({error}): restore or remake it") from error
    if not isinstance(value, dict):
        raise PipelineError(f"{path} is damaged: restore or remake it")
    return value


def _read_tuning(settings: Settings) -> dict | None:
    path = settings.reports_dir / "tuning.json"
    tuning = read_json(path)
    if tuning is not None and (missing := {"data", "selected", "methods"} - tuning.keys()):
        raise PipelineError(f"{path} has no {', '.join(sorted(missing))}: run `tune` again")
    needed = {"popularity_days", "buy_again_days", "rules", "variant", "rankers", "negatives"}
    if tuning is not None and (missing := {*needed, "n_candidates"} - {*tuning["selected"]}):
        names = ", ".join(sorted(missing))
        raise PipelineError(f"{path} has no selected {names}: run `tune` again")
    return tuning


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _source(module: ModuleType) -> str:
    """A module's code. It is part of cache keys, so results of older code are never reused."""
    return Path(module.__file__).read_text(encoding="utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


@contextmanager
def _open(settings: Settings) -> Iterator[duckdb.DuckDBPyConnection]:
    """A connection for one phase. It is closed before a ranker trains, to give its memory back."""
    if not settings.db_path.exists():
        raise PipelineError(f"no database at {settings.db_path}: run `build` first")
    con = data.connect(settings)
    try:
        yield con
    finally:
        con.close()


@contextmanager
def _timed(timings: dict, name: str, opts: Options) -> Iterator[None]:
    began = time.perf_counter()
    yield
    timings[name] = round(time.perf_counter() - began, 2)
    opts.log(f"[{name}] {timings[name]}s")


def data_fingerprint(con: duckdb.DuckDBPyConnection) -> str:
    rows = con.execute(
        "SELECT count(*), coalesce(bit_xor(hash(t_dat, cid, aid, price, channel)), 0)::VARCHAR, "
        "(SELECT count(*) FROM customers), (SELECT count(*) FROM articles) FROM tx"
    ).fetchall()
    return _digest(list(rows[0]))


def _n_articles(con: duckdb.DuckDBPyConnection) -> int:
    # fetchall, not fetchone: an open result blocks a later con.register() in DuckDB 2.
    return con.execute("SELECT count(*) FROM articles").fetchall()[0][0]


def buyers(con: duckdb.DuckDBPyConnection, settings: Settings, k: int) -> np.ndarray:
    """Who bought anything in week k. It decides only whom to score and is never a feature."""
    return con.execute(
        "SELECT DISTINCT cid FROM tx WHERE t_dat BETWEEN ? AND ? ORDER BY cid",
        list(settings.label_window(k)),
    ).df()["cid"].to_numpy(dtype=np.int32)  # fmt: skip


def _popular(con: duckdb.DuckDBPyConnection, settings: Settings, k: int) -> list[int]:
    return baselines.popularity(con, settings, k, [0]).sort_values("rank")["aid"].tolist()


def gpu_free_gb() -> float | None:
    """Free memory on the first GPU, or None when nvidia-smi cannot tell."""
    command = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
        return float(out.stdout.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def check_device(opts: Options) -> None:
    """The GPU is shared, so using it needs enough free memory right now."""
    if not opts.device.startswith("cuda"):
        return
    free = gpu_free_gb()
    if free is None:
        raise PipelineError("cannot read free GPU memory from nvidia-smi: use --device cpu")
    if free < opts.min_free_gb:
        raise PipelineError(
            f"the GPU has {free:.1f} GB free and this needs {opts.min_free_gb:.1f} GB. Another "
            "job is probably using it: wait for it, or use --device cpu"
        )


# --------------------------------------------------------------------------- candidate frames


def variant_features(variant: str) -> list[str]:
    return [f for f in FEATURES if variant == TT or f not in TWO_TOWER_FEATURES]


def week_frame(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    cids: Sequence[int] | np.ndarray,
    tower: TwoTower | None,
) -> pd.DataFrame:
    """Candidates with features for these customers, plus `cand_order` (1 = retrieval's best)."""
    retrieval = None
    if tower is not None:
        from recsys import twotower

        retrieval = twotower.retrieve(tower, con, settings, k, cids, topn=settings.n_candidates)
    cands = generate(con, settings, k, cids, retrieval)
    cands["cand_order"] = (cands.groupby("cid").cumcount() + 1).astype("int32")
    if tower is None:
        cands[TOWER_PAIR_FEATURES] = np.float32("nan")
    else:
        cands[TOWER_PAIR_FEATURES] = twotower.pair_scores(tower, con, settings, k, cands)
    return add_features(con, settings, k, cands)


def _tower_note(settings: Settings, k: int) -> Path:
    from recsys import twotower

    return twotower.checkpoint_path(settings, k).with_suffix(".json")


def _tower_identity(settings: Settings, opts: Options, data_key: str) -> dict:
    """What a checkpoint must have been made from to be used: data, configuration and code."""
    from recsys import twotower

    config = opts.tower or twotower.TwoTowerConfig()
    if config.seed is None:
        config = replace(config, seed=settings.seed)
    # Through JSON, so that it compares equal to what a note holds.
    made_from = {"data": data_key, "config": asdict(config), "code": _digest(_source(twotower))}
    return json.loads(json.dumps(made_from))


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tower_problem(settings: Settings, opts: Options, k: int, data_key: str) -> str | None:
    """Why week k's checkpoint cannot be used, or None. One without a note is not trusted."""
    from recsys import twotower

    path = twotower.checkpoint_path(settings, k)
    if not path.exists():
        return "missing"
    note = read_json(_tower_note(settings, k))
    if note is None:
        return "has no note saying how it was made"
    for name, value in _tower_identity(settings, opts, data_key).items():
        if note.get(name) != value:
            return f"was made from different {name}"
    return None if note.get("checkpoint") == _file_hash(path) else "is not the file in its note"


def check_towers(settings: Settings, opts: Options, weeks: Sequence[int], data_key: str) -> None:
    for k in weeks:
        if problem := _tower_problem(settings, opts, k, data_key):
            raise PipelineError(
                f"two-tower checkpoint for week {k}: {problem}. Run `retrieval` first, or use "
                "--no-twotower"
            )


def load_tower(settings: Settings, k: int, opts: Options, data_key: str) -> TwoTower:
    from recsys import twotower

    check_towers(settings, opts, [k], data_key)
    return twotower.load(settings, k, device=opts.device)


def _frame_key(settings: Settings, opts: Options, k: int, variant: str, data_key: str) -> str:
    """Changes whenever anything that shapes the frames changes, the code included.

    Frames do not use `baselines`: the co-purchase table they read is built in `candidates`.
    """
    model = None
    if variant == TT:
        from recsys import twotower

        path = twotower.checkpoint_path(settings, k)
        model = [_file_hash(path) if path.exists() else "missing", _source(twotower)]
    code = [_source(module) for module in (candidates, features, ranker)]
    code += [inspect.getsource(function) for function in (week_frame, build_frames)]
    sql = [p.read_text(encoding="utf-8") for p in sorted(settings.sql_dir.glob("feat_*.sql"))]
    window = [str(day) for day in settings.label_window(k)]
    return _digest(
        [data_key, k, window, variant, model, code, sql, FEATURES, asdict(CandidateParams())]
        + [opts.chunk, opts.negatives, settings.seed, settings.n_candidates]
    )


def _method_key(settings: Settings) -> str:
    """Changes when the candidates, features or models change, so tuned settings no longer fit."""
    from recsys import twotower

    code = [_source(module) for module in (candidates, features, ranker, twotower)]
    sql = [p.read_text(encoding="utf-8") for p in sorted(settings.sql_dir.glob("feat_*.sql"))]
    return _digest([code, sql, FEATURES, asdict(CandidateParams())])


def _frames_dir(settings: Settings, variant: str, k: int) -> Path:
    return settings.artifacts_dir / "frames" / variant / f"w{k}"


def frame_files(settings: Settings, variant: str, k: int, kind: str) -> list[Path]:
    return sorted(_frames_dir(settings, variant, k).glob(f"{kind}_*.parquet"))


def build_frames(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    opts: Options,
    k: int,
    variant: str,
    data_key: str,
) -> None:
    """Write week k's labelled frames as parquet, one file per chunk of customers.

    `train` holds sampled negatives. The validation week also gets `valid` (every candidate of
    customers with a positive, for early stopping) and `full` (every candidate of every customer).
    """
    if k == TEST_WEEK:
        raise PipelineError("week 0 is never used for training or tuning")
    folder = _frames_dir(settings, variant, k)
    key = _frame_key(settings, opts, k, variant, data_key)
    if (read_json(folder / "meta.json") or {}).get("key") != key:
        if folder.exists():
            shutil.rmtree(folder)
        write_json(folder / "meta.json", {"key": key, **_stamp(settings)})
    cids = buyers(con, settings, k)
    starts = range(0, len(cids), opts.chunk)
    # `train` is written last, so its presence means the chunk is complete.
    todo = [i for i in range(len(starts)) if not (folder / f"train_{i:04d}.parquet").exists()]
    if not todo:
        return
    truth = evaluate.truth(con, settings, k).assign(label=np.int8(1))
    tower = load_tower(settings, k, opts, data_key) if variant == TT else None
    for i in todo:
        part = cids[starts[i] : starts[i] + opts.chunk]
        frame = week_frame(con, settings, k, part, tower)
        frame = frame.merge(truth, on=["cid", "aid"], how="left")
        frame["label"] = frame["label"].fillna(0).astype("int8")
        frame["week"] = np.int8(k)
        if k == VALID_WEEK:
            hit = frame.groupby("cid")["label"].transform("max") > 0
            _write_parquet(frame, folder / f"full_{i:04d}.parquet")
            _write_parquet(frame[hit], folder / f"valid_{i:04d}.parquet")
        sampled = sample_negatives(frame, opts.negatives, settings.seed + 1000 * k + i)
        _write_parquet(sampled, folder / f"train_{i:04d}.parquet")
        opts.log(f"frames {variant} w{k}: chunk {i + 1}/{len(starts)}, {len(sampled):,} train rows")


def _train_files(settings: Settings, variant: str, weeks: Sequence[int]) -> list[Path]:
    return [path for k in weeks for path in frame_files(settings, variant, k, "train")]


# --------------------------------------------------------------------------- steps


def step_build(settings: Settings, opts: Options) -> dict:
    report = data.build(settings, force=opts.force)
    opts.log(f"build: {report['info']['rows']}")
    return report


def step_retrieval(
    settings: Settings, opts: Options, weeks: Sequence[int] = (*FINAL_TRAIN_WEEKS, TEST_WEEK)
) -> list[int]:
    """Train the missing two-tower checkpoints. Returns the weeks that were trained."""
    if not opts.twotower:
        opts.log("retrieval: skipped (--no-twotower)")
        return []
    from recsys import twotower

    with _open(settings) as con:
        data_key = data_fingerprint(con)

        problems = {k: _tower_problem(settings, opts, k, data_key) for k in weeks}
        todo = [k for k in weeks if opts.force or problems[k]]
        opts.log(f"retrieval: training {todo or 'nothing'}, reusing {sorted(set(weeks) - {*todo})}")
        for k in todo:
            if problems[k] not in (None, "missing"):
                opts.log(f"retrieval: the old checkpoint for w{k} {problems[k]}")
        if todo:
            check_device(opts)
        on_gpu = opts.device.startswith("cuda")
        for k in todo:
            _tower_note(settings, k).unlink(missing_ok=True)
            if on_gpu:
                twotower.torch.cuda.reset_peak_memory_stats(opts.device)
            began = time.perf_counter()
            twotower.train(con, settings, k, device=opts.device, config=opts.tower)
            seconds = round(time.perf_counter() - began, 2)
            peak = twotower.torch.cuda.max_memory_allocated(opts.device) if on_gpu else None
            peak_gb = None if peak is None else round(peak / 1024**3, 3)
            info = {
                **_tower_identity(settings, opts, data_key),
                "checkpoint": _file_hash(twotower.checkpoint_path(settings, k)),
                "seconds": seconds,
                "device": opts.device,
                "peak_gpu_gb": peak_gb,
            }
            write_json(_tower_note(settings, k), {**info, **_stamp(settings)})
            memory = "" if peak_gb is None else f", peak GPU memory {peak_gb} GB"
            opts.log(f"retrieval: w{k} trained in {seconds}s{memory}")
    return todo


def _windows(settings: Settings, chosen: dict) -> Settings:
    """Settings for the popularity and buy-again baselines and for filling short lists."""
    return replace(
        settings,
        popularity_days=chosen["popularity_days"],
        buy_again_days=chosen["buy_again_days"],
    )


def _order_pred(frame: pd.DataFrame, column: str, fallback: list[int], cids: np.ndarray):
    """Top 12 by a rank column alone, with no learned ranker."""
    rows = frame.loc[frame[column].notna(), ["cid", "aid", column]]
    return top_k(rows.assign(score=-rows[column]), fallback, cids)


def _candidate_recall(files: list[Path], truth: pd.DataFrame) -> dict:
    """Mean per-customer recall of the candidate set, in total and for each source."""
    columns = ["cid", "aid", *[f"{s}_rank" for s in SOURCES]]
    total = {name: 0.0 for name in ("all", *SOURCES)}
    for path in files:
        frame = pd.read_parquet(path, columns=columns)
        part = truth[truth["cid"].isin(frame["cid"].unique())]
        total["all"] += recall_per_customer(frame[["cid", "aid"]], part, None).sum()
        for s in SOURCES:
            found = frame.loc[frame[f"{s}_rank"].notna(), ["cid", "aid"]]
            total[s] += recall_per_customer(found, part, None).sum()
    return {name: float(value / truth["cid"].nunique()) for name, value in total.items()}


def _total_recall(files: list[Path], truth: pd.DataFrame) -> float:
    """Candidate recall from (cid, aid) files, one chunk of customers in memory at a time."""
    total = 0.0
    for path in files:
        frame = pd.read_parquet(path, columns=["cid", "aid"])
        part = truth[truth["cid"].isin(frame["cid"].unique())]
        total += recall_per_customer(frame, part, None).sum()
    return float(total / truth["cid"].nunique())


def step_tune(settings: Settings, opts: Options) -> dict:
    """Compare everything on week 1, trained on weeks 2 to 5, and pick the settings."""
    timings: dict[str, float] = {}
    variants = [NO_TT, TT] if opts.twotower else [NO_TT]
    if opts.twotower:
        check_device(opts)
    with _open(settings) as con:
        data_key = data_fingerprint(con)
        if opts.twotower:
            check_towers(settings, opts, (*TUNE_TRAIN_WEEKS, VALID_WEEK), data_key)
        with _timed(timings, "frames", opts):
            for variant in variants:
                for k in (*TUNE_TRAIN_WEEKS, VALID_WEEK):
                    build_frames(con, settings, opts, k, variant, data_key)
        cids = buyers(con, settings, VALID_WEEK)
        truth = evaluate.truth(con, settings, VALID_WEEK)
        warm = evaluate.warm_cids(con, settings, VALID_WEEK)
        n_articles = _n_articles(con)

        def score(pred: pd.DataFrame) -> dict:
            return evaluate.score(pred, truth, warm=warm, n_articles=n_articles)

        def best_window(method, name: str, windows: Sequence[int], base: Settings):
            results = {
                days: evaluate.summary(
                    score(method(con, replace(base, **{name: days}), VALID_WEEK, cids))
                )
                for days in windows
            }
            best = max(results, key=lambda days: results[days]["map"])
            return best, {str(days): result for days, result in results.items()}

        with _timed(timings, "baselines", opts):
            pop_days, by_pop = best_window(
                baselines.popularity, "popularity_days", POPULARITY_DAYS, settings
            )
            base = replace(settings, popularity_days=pop_days)
            own_days, by_own = best_window(
                baselines.buy_again, "buy_again_days", BUY_AGAIN_DAYS, base
            )
            chosen = {"popularity_days": pop_days, "buy_again_days": own_days}
            tuned = _windows(settings, chosen)
            rules = {name: getattr(tuned, name) for name in RULES_GRID}
            seen: dict[tuple, dict] = {}
            for name, values in RULES_GRID.items():
                for value in dict.fromkeys((rules[name], *values)):
                    tried = tuple({**rules, name: value}.items())
                    if tried not in seen:
                        with_values = replace(settings, **dict(tried))
                        pred = baselines.rules(con, with_values, VALID_WEEK, cids)
                        seen[tried] = evaluate.summary(score(pred))
                rules = dict(max(seen, key=lambda key: seen[key]["map"]))
            chosen["rules"] = rules
            methods = {
                "popularity": by_pop[str(pop_days)],
                "buy_again": by_own[str(own_days)],
                "rules": seen[tuple(rules.items())],
            }
            fallback = _popular(con, tuned, VALID_WEEK)

    recall, orders = {}, {"retrieval_order": (variants[-1], "cand_order")}
    if opts.twotower:
        orders["twotower_order"] = (TT, "twotower_rank")
    with _timed(timings, "retrieval_only", opts):
        for variant in variants:
            files = frame_files(settings, variant, VALID_WEEK, "full")
            recall[variant] = _candidate_recall(files, truth)
        for name, (variant, column) in orders.items():
            parts = []
            for path in frame_files(settings, variant, VALID_WEEK, "full"):
                frame = pd.read_parquet(path, columns=["cid", "aid", column])
                parts.append(_order_pred(frame, column, fallback, frame["cid"].unique()))
            methods[name] = evaluate.summary(score(pd.concat(parts)))

    trials, best = [], {}
    with _timed(timings, "rankers", opts):
        for variant in variants:
            for name, params in opts.grid.items():
                model, pred = _trial(settings, opts, variant, name, params, fallback)
                result = score(pred)
                trials.append(
                    {"variant": variant, "name": name, "params": params, "rounds": model.rounds}
                    | evaluate.summary(result)
                )
                opts.log(f"tune {variant}/{name}: MAP@12 {result['map']:.5f}, {model.rounds} trees")
                if variant not in best or result["map"] > best[variant][0]["map"]:
                    best[variant] = (result, trials[-1])
    for variant, (_, trial) in best.items():
        methods[f"ranker_{variant}"] = {k: trial[k] for k in methods["rules"]}
    winner = max(best, key=lambda v: best[v][0]["map"])
    chosen |= {
        "variant": winner,
        "rankers": {
            v: {"name": t["name"], "params": t["params"], "rounds": t["rounds"]}
            for v, (_, t) in best.items()
        },
        "negatives": opts.negatives,
        "n_candidates": settings.n_candidates,
    }
    out = {
        **_stamp(settings),
        "week": "w1",
        "label_window": [str(d) for d in settings.label_window(VALID_WEEK)],
        "train_weeks": [f"w{k}" for k in TUNE_TRAIN_WEEKS],
        "data": data_key,
        "method": _method_key(settings),
        "selected": chosen,
        "methods": methods,
        "popularity_windows": by_pop,
        "buy_again_windows": by_own,
        "rules_trials": [{**dict(key), "map": result["map"]} for key, result in seen.items()],
        "candidate_recall": recall,
        "trials": trials,
        "default_params": DEFAULT_PARAMS,
        "timings_seconds": timings,
    }
    if opts.twotower:
        out["twotower_minus_no_twotower"] = paired_bootstrap(
            best[TT][0]["ap"], best[NO_TT][0]["ap"], opts.bootstrap, settings.seed
        )
    write_json(settings.reports_dir / "tuning.json", out)
    opts.log(f"tune: picked {winner} / {chosen['rankers'][winner]}")
    return out


def _trial(
    settings: Settings, opts: Options, variant: str, name: str, params: dict, fallback: list[int]
) -> tuple[Ranker, pd.DataFrame]:
    """Train one configuration and predict week 1, or reuse the saved result."""
    folder = settings.artifacts_dir / "tune" / f"{variant}_{name}"
    weeks = (*TUNE_TRAIN_WEEKS, VALID_WEEK)
    frames = [read_json(_frames_dir(settings, variant, k) / "meta.json")["key"] for k in weeks]
    key = _digest(
        [frames, params, DEFAULT_PARAMS, opts.max_rounds, opts.early_stopping, fallback]
        + [_source(ranker), variant_features(variant)]
    )
    if (read_json(folder / "meta.json") or {}).get("key") == key:
        return Ranker.load(folder), pd.read_parquet(folder / "pred.parquet")
    model = train(
        _train_files(settings, variant, TUNE_TRAIN_WEEKS),
        settings,
        valid=frame_files(settings, variant, VALID_WEEK, "valid"),
        params=params,
        rounds=opts.max_rounds,
        early_stopping=opts.early_stopping,
        features=variant_features(variant),
        log=opts.log,
    )
    parts = []
    for path in frame_files(settings, variant, VALID_WEEK, "full"):
        frame = pd.read_parquet(path, columns=["cid", "aid", *model.features])
        parts.append(predict(model, frame, fallback, frame["cid"].unique()))
    pred = pd.concat(parts, ignore_index=True)
    model.save(folder)
    _write_parquet(pred, folder / "pred.parquet")
    write_json(folder / "meta.json", {"key": key, **_stamp(settings)})
    return model, pred


def _opened_path(settings: Settings) -> Path:
    return settings.reports_dir / "test_week_opened.json"


def times_opened(settings: Settings) -> int:
    """How often week 0's purchases were read, runs that crashed afterwards included."""
    notes = (read_json(_opened_path(settings)), read_json(settings.reports_dir / "final.json"))
    return max(0 if note is None else note.get("run", 1) for note in notes)


def step_final(settings: Settings, opts: Options) -> dict:
    """Refit on weeks 1 to 5 with the tuned settings and score week 0, once."""
    path = settings.reports_dir / "final.json"
    earlier_runs = times_opened(settings)
    if earlier_runs and not opts.force:
        scored = "and scored" if path.exists() else "by a run that did not finish"
        raise PipelineError(
            f"week 0 was already opened {scored} (see {settings.reports_dir}). It is the test "
            "week, so it is scored once. --force repeats it and records that it was repeated"
        )
    tuning = _read_tuning(settings)
    if tuning is None:
        raise PipelineError("no reports/tuning.json: run `tune` first")
    chosen = tuning["selected"]
    variants = [v for v in chosen["rankers"] if opts.twotower or v != TT]
    system = chosen["variant"] if chosen["variant"] in variants else NO_TT
    opts = replace(opts, negatives=chosen["negatives"])
    if chosen["n_candidates"] != settings.n_candidates:
        raise PipelineError("n_candidates changed after tuning: run `tune` again")
    if tuning.get("method") != _method_key(settings):
        raise PipelineError("the code changed after tuning: run `tune` again")
    tuned = _windows(settings, chosen)
    timings: dict[str, float] = {}
    if TT in variants:
        check_device(opts)

    with _open(settings) as con:
        data_key = data_fingerprint(con)
        if data_key != tuning["data"]:
            raise PipelineError("the data changed after tuning: run `tune` again")
        if TT in variants:
            check_towers(settings, opts, (*FINAL_TRAIN_WEEKS, TEST_WEEK), data_key)
        with _timed(timings, "frames", opts):
            for variant in variants:
                for k in FINAL_TRAIN_WEEKS:
                    build_frames(con, settings, opts, k, variant, data_key)

    models: dict[str, Ranker] = {}
    with _timed(timings, "train_rankers", opts):
        for variant in variants:
            config = chosen["rankers"][variant]
            models[variant] = train(
                _train_files(settings, variant, FINAL_TRAIN_WEEKS),
                settings,
                params=config["params"],
                rounds=config["rounds"],
                features=variant_features(variant),
                log=opts.log,
            )
            models[variant].save(settings.artifacts_dir / "ranker_final" / variant)

    # Every prediction is on disk before any week-0 purchase is read. Until then week 0 only says
    # whom to score.
    k = TEST_WEEK
    preds: dict[str, list[pd.DataFrame]] = {}
    cand_files: dict[str, list[Path]] = {v: [] for v in variants}
    folder = settings.artifacts_dir / "final"
    folder.mkdir(parents=True, exist_ok=True)
    with _open(settings) as con:
        cids = buyers(con, settings, k)
        fallback = _popular(con, tuned, k)
        with _timed(timings, "predict_baselines", opts):
            preds["popularity"] = [baselines.popularity(con, tuned, k, cids)]
            preds["buy_again"] = [baselines.buy_again(con, tuned, k, cids)]
            rules = replace(settings, **chosen["rules"])
            preds["rules"] = [baselines.rules(con, rules, k, cids)]
        for variant in variants:
            with _timed(timings, f"predict_{variant}", opts):
                tower = load_tower(settings, k, opts, data_key) if variant == TT else None
                for at in range(0, len(cids), opts.chunk):
                    part = cids[at : at + opts.chunk]
                    frame = week_frame(con, settings, k, part, tower)
                    file = folder / f"candidates_{variant}_{at // opts.chunk:04d}.parquet"
                    _write_parquet(frame[["cid", "aid"]], file)
                    cand_files[variant].append(file)
                    made = {f"ranker_{variant}": predict(models[variant], frame, fallback, part)}
                    if variant == variants[-1]:
                        made["retrieval_order"] = _order_pred(frame, "cand_order", fallback, part)
                    if variant == TT:
                        made["twotower_order"] = _order_pred(frame, "twotower_rank", fallback, part)
                    for name, pred in made.items():
                        preds.setdefault(name, []).append(pred)

        ready: dict[str, pd.DataFrame] = {}
        for name, parts in preds.items():
            ready[name] = pd.concat(parts, ignore_index=True)
            _write_parquet(ready[name], folder / f"pred_{name}.parquet")
        old = read_json(path)
        if old:
            shutil.copyfile(path, path.with_name(f"final_run{old.get('run', 1)}.json"))

        run_number = earlier_runs + 1
        with _timed(timings, "score", opts):
            # From here on the test week counts as used, whatever happens next.
            write_json(_opened_path(settings), {"run": run_number, **_stamp(settings)})
            truth = evaluate.truth(con, settings, k)
            warm = evaluate.warm_cids(con, settings, k)
            n_articles = _n_articles(con)
            results = {
                name: evaluate.score(pred, truth, warm=warm, n_articles=n_articles)
                for name, pred in ready.items()
            }
            full = f"ranker_{system}"
            differences = {
                name: paired_bootstrap(
                    results[full]["ap"], result["ap"], opts.bootstrap, settings.seed
                )
                for name, result in results.items()
                if name != full
            }
            recall = {v: _total_recall(files, truth) for v, files in cand_files.items()}
    out = {
        **_stamp(settings),
        "week": "w0",
        "label_window": [str(d) for d in settings.label_window(k)],
        "train_weeks": [f"w{w}" for w in FINAL_TRAIN_WEEKS],
        "run": run_number,
        "data": data_key,
        "selected": chosen,
        "full_system": full,
        "n_customers": len(cids),
        "methods": {name: evaluate.summary(result) for name, result in results.items()},
        "candidate_recall": recall,
        "full_system_minus": differences,
        "passed": all(differences[b]["ci_low"] > 0 for b in ("popularity", "buy_again")),
        "timings_seconds": timings,
    }
    write_json(
        settings.artifacts_dir / "serving.json",
        {
            **_stamp(settings),
            "week": k,
            "variant": system,
            "popularity_days": chosen["popularity_days"],
        },
    )
    write_json(path, out)
    opts.log(f"final: {full} MAP@12 {results[full]['map']:.5f} on {len(cids):,} customers")
    return out


# --------------------------------------------------------------------------- report

NAMES = {
    "popularity": "Popularity",
    "buy_again": "Buy again",
    "rules": "Hand-made rules",
    "retrieval_order": "Retrieval only (blend order)",
    "twotower_order": "Two-tower only",
    "ranker_no_twotower": "Ranker, no two-tower candidates",
    "ranker_twotower": "Ranker, with two-tower candidates",
}


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def _num(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _method_table(methods: dict) -> list[str]:
    rows = [
        [NAMES.get(name, name), _num(m["map"], 5), _num(m["recall"]), _num(m["coverage"], 3)]
        + [_num(m["warm"]["map"], 5), _num(m["cold"]["map"], 5)]
        for name, m in sorted(methods.items(), key=lambda item: item[1]["map"])
    ]
    head = ["Method", "MAP@12", "Recall@12", "Coverage", "MAP@12 warm", "MAP@12 cold"]
    return _table(head, rows)


def _timing_table(timings: dict) -> list[str]:
    return _table(["Step", "Seconds"], [[name, f"{s:.1f}"] for name, s in timings.items()])


def _tuning_section(t: dict) -> list[str]:
    s = t["selected"]
    config = s["rankers"][s["variant"]]
    lines = [
        "## Validation week (w1)",
        "",
        f"Purchases from {t['label_window'][0]} to {t['label_window'][1]}, rankers trained on "
        f"{', '.join(t['train_weeks'])}. Every choice was made here, so these scores are "
        "slightly optimistic.",
        "",
        *_method_table(t["methods"]),
        f"Picked: {NAMES['ranker_' + s['variant']]}, `{config['name']}` parameters, "
        f"{config['rounds']} trees, popularity over {s['popularity_days']} days, buy-again over "
        f"{s['buy_again_days']} days. Rules: "
        + ", ".join(f"{name.replace('_', ' ')} {value}" for name, value in s["rules"].items())
        + ".",
        "",
        "Candidate recall by source: the share of a customer's purchases found, at any rank, "
        "averaged over customers. It is measured after the cap on candidates per customer, so a "
        "source is not credited with items that the cap removed.",
        "",
    ]
    recall = t["candidate_recall"]
    rows = [
        [name, *("not used" if (v, name) == (NO_TT, TT) else _num(recall[v][name]) for v in recall)]
        for name in ("all", *SOURCES)
    ]
    lines += _table(["Source", *(v.replace("_", " ") for v in recall)], rows)
    trials = [
        [r["variant"].replace("_", " "), r["name"], str(r["rounds"]), _num(r["map"], 5)]
        for r in t["trials"]
    ]
    lines += ["Ranker trials:", "", *_table(["Candidates", "Name", "Trees", "MAP@12"], trials)]
    if gain := t.get("twotower_minus_no_twotower"):
        lines += [
            f"Two-tower minus no two-tower: {gain['diff']:+.5f} MAP@12, 95% interval "
            f"[{gain['ci_low']:+.5f}, {gain['ci_high']:+.5f}].",
            "",
        ]
    return [*lines, *_timing_table(t["timings_seconds"])]


def _final_section(f: dict, opened: int, earlier: Sequence[dict] = ()) -> list[str]:
    full = f["methods"][f["full_system"]]
    verdict = "met" if f["passed"] else "NOT met"
    lines = [
        "## Test week (w0)",
        "",
        f"Purchases from {f['label_window'][0]} to {f['label_window'][1]} by "
        f"{f['n_customers']:,} customers ({full['warm']['n_customers']:,} with earlier "
        f"purchases, {full['cold']['n_customers']:,} without). Rankers were refitted on "
        f"{', '.join(f['train_weeks'])}.",
        "",
    ]
    if opened > 1:
        lines += [
            f"**The test week was opened {opened} times. These scores are from run {f['run']}, so "
            "they are not a clean single test.**",
            "",
        ]
    if earlier:
        rows = []
        for old in (*earlier, f):
            methods = old["methods"]
            names = (old["full_system"], "rules", "buy_again")
            scores = [_num(methods[name]["map"], 5) for name in names]
            rows.append([str(old.get("run", 1)), old["created"][:10], *scores])
        head = ["Run", "Date", "Full system", "Hand-made rules", "Buy again"]
        lines += ["MAP@12 of every finished scoring:", "", *_table(head, rows)]
    lines += _method_table(f["methods"])
    rows = [
        [NAMES.get(name, name), f"{d['diff']:+.5f}", f"[{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]"]
        for name, d in f["full_system_minus"].items()
    ]
    lines += [
        f"Full system ({NAMES[f['full_system']]}) minus each other method, paired bootstrap over "
        "customers:",
        "",
        *_table(["Compared with", "MAP@12 difference", "95% interval"], rows),
        f"Pass mark (beats popularity and buy-again, both intervals above zero): **{verdict}**.",
        "",
        "Candidate recall: "
        + ", ".join(f"{v.replace('_', ' ')} {r:.4f}" for v, r in f["candidate_recall"].items())
        + ".",
        "",
    ]
    return [*lines, *_timing_table(f["timings_seconds"])]


def _improvement_section(improvement: dict) -> list[str]:
    """Version 2 against version 1 and the changes that were tried on top of it."""
    rows = []
    for name, weeks in {**improvement["accepted"], **improvement["not_adopted"]}.items():
        for week, r in weeks.items():
            interval = f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]"
            scores = [_num(r["reference_map"], 5), _num(r["map"], 5)]
            rows.append([name, week, *scores, f"{r['diff']:+.5f}", interval])
    head = ["Change", "Week", "Before", "After", "Difference", "95% interval"]
    return [
        "",
        "## Version 2 against version 1",
        "",
        improvement["design"],
        "",
        *_table(head, rows),
    ]


def step_report(settings: Settings, opts: Options) -> Path:
    """Render reports/results.md from the JSON files and nothing else."""
    tuning = _read_tuning(settings)
    final = read_json(settings.reports_dir / "final.json")
    if tuning is None and final is None:
        raise PipelineError("nothing to report: run `tune` or `final` first")
    lines = ["# Results", ""]
    if any(r and r["synthetic"] for r in (tuning, final)):
        lines += [f"> **{SYNTHETIC_NOTE}**", ""]
    opened = times_opened(settings)
    if final:
        copies = (read_json(p) for p in settings.reports_dir.glob("final_run*.json"))
        # `final` copies final.json before it opens the week, so a crash leaves both the same.
        earlier = sorted(
            (c for c in copies if c and c.get("run", 1) != final.get("run", 1)),
            key=lambda c: c.get("run", 1),
        )
        lines += _final_section(final, opened, earlier)
        if again := read_json(settings.reports_dir / "reproduction.json"):
            score = _num(again["methods"][again["full_system"]]["map"], 5)
            lines += [
                f"A rebuild in a separate copy also scored this week: {score} for the full system "
                "(`reproduction.json`). It is not counted in the runs above.",
                "",
            ]
    elif opened:
        lines += [
            f"**The test week was opened {opened} time(s), but no run finished scoring it.**",
            "",
        ]
    else:
        lines += ["The test week has not been scored yet.", ""]
    if tuning:
        lines += _tuning_section(tuning)
    if improvement := read_json(settings.reports_dir / "improvement.json"):
        lines += _improvement_section(improvement)
    path = settings.reports_dir / "results.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    opts.log(f"report: wrote {path}")
    return path


# --------------------------------------------------------------------------- command line


def sample_options(opts: Options) -> Options:
    """Smaller models, so that the made-up run takes about a minute on a CPU."""
    tower = None
    if opts.twotower:
        from recsys.twotower import TwoTowerConfig

        tower = TwoTowerConfig(epochs=3, batch_size=512, dim=32, hidden=64)
    grid = {"default": {"min_data_in_leaf": 20}, "small_trees": {"num_leaves": 15}}
    return replace(
        opts, chunk=min(opts.chunk, 1000), max_rounds=150, early_stopping=20, grid=grid, tower=tower
    )


def make_sample(settings: Settings, n_customers: int = 3000, n_articles: int = 600) -> None:
    """Fresh made-up CSVs in `settings.root`, which must be new or already marked synthetic."""
    from recsys.synth import write_synthetic

    root = settings.root
    if root.exists() and any(root.iterdir()):
        if not is_synthetic(settings):
            raise PipelineError(f"{root} is not marked as synthetic, so it will not be replaced")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / SYNTHETIC_MARKER).write_text(SYNTHETIC_NOTE + "\n", encoding="utf-8")
    write_synthetic(settings.raw_dir, n_customers, n_articles, n_weeks=30, seed=settings.seed)


def run(step: str, settings: Settings, opts: Options, weeks: Sequence[int] | None = None) -> None:
    if is_synthetic(settings):
        opts.log(SYNTHETIC_NOTE)
    steps: dict[str, Callable[[], object]] = {
        "build": lambda: step_build(settings, opts),
        "retrieval": lambda: step_retrieval(
            settings, opts, weeks if weeks is not None else (*FINAL_TRAIN_WEEKS, TEST_WEEK)
        ),
        "tune": lambda: step_tune(settings, opts),
        "final": lambda: step_final(settings, opts),
        "report": lambda: step_report(settings, opts),
    }
    for name in steps if step == "all" else [step]:
        began = time.perf_counter()
        steps[name]()
        opts.log(f"== {name} done in {time.perf_counter() - began:.1f}s")


def _device(text: str) -> str:
    if not re.fullmatch(r"cpu|cuda(:\d+)?", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not cpu or cuda")
    return text


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="recsys.pipeline", description="Two-stage recommender steps.")
    p.add_argument(
        "step",
        nargs="?",
        choices=["build", "retrieval", "tune", "final", "report", "all"],
        help="optional only with --sample, where it defaults to all",
    )
    p.add_argument("--sample", action="store_true", help="made-up data in its own root")
    p.add_argument("--no-twotower", action="store_true", help="leave the two-tower out everywhere")
    p.add_argument("--device", type=_device, default="cpu", help="cpu or cuda, two-tower only")
    p.add_argument("--min-free-gb", type=float, default=2.5, help="free GPU memory needed for cuda")
    p.add_argument(
        "--weeks",
        type=int,
        nargs="+",
        choices=range(data.N_LABEL_WEEKS),
        help="retrieval: only these weeks",
    )
    p.add_argument("--chunk", type=int, default=10_000, help="customers handled at a time")
    p.add_argument("--negatives", type=int, default=30, help="training negatives per customer")
    p.add_argument(
        "--force", action="store_true", help="repeat a finished build, retrieval or final"
    )
    return p


EXPECTED_ERRORS = (
    PipelineError,
    data.DataCheckError,
    data.MissingDataError,
    data.DatabaseOpenError,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.step is None and not args.sample:
        parser.error("name a step, or use --sample")
    if args.chunk < 1 or args.negatives < 1:
        parser.error("--chunk and --negatives must be at least 1")
    opts = Options(
        device=args.device,
        min_free_gb=args.min_free_gb,
        twotower=not args.no_twotower,
        chunk=args.chunk,
        negatives=args.negatives,
        force=args.force,
    )
    settings = Settings.sample() if args.sample else Settings.default()
    step = args.step or "all"
    try:
        if args.sample:
            opts = sample_options(opts)
            if step == "all" or not is_synthetic(settings):
                make_sample(settings)
        run(step, settings, opts, args.weeks)
    except EXPECTED_ERRORS as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (pa.ArrowException, duckdb.IOException, duckdb.InvalidInputException, OSError) as error:
        reason = (str(error).strip() or type(error).__name__).splitlines()[0]
        print(
            f"error: a file could not be used ({reason}). If a saved table is damaged, delete "
            f"frames, tune and copurchase_*.parquet in {settings.artifacts_dir} and run it again",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
