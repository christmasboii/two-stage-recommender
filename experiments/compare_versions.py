"""Compare two versions of the system on the two weeks before the test week.

Rankers train only on weeks before the one they are scored on. The number of trees is chosen on w1
by early stopping and reused unchanged for w2. The test week (w0) is never read.

Each version is scored by its own code, so run `score` once per checkout, with that checkout's `src`
on PYTHONPATH and its database and two-tower checkpoints (weeks 1 to 5) in place:

    python experiments/compare_versions.py score --root . --out ap_new --ranker sparse
    python experiments/compare_versions.py compare ap_new ap_old

The published comparison used `--ranker sparse` for version 2 and `--ranker slow` for version 1,
which are the settings each version picked on w1. Frames go to their own folder, not the pipeline's.

`score` writes one average-precision value per customer, `compare` a paired bootstrap of them.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from recsys import evaluate, pipeline, ranker
from recsys.config import Settings
from recsys.metrics import paired_bootstrap

RANKERS = {
    "sparse": {"learning_rate": 0.03, "feature_fraction": 0.3},
    "slow": {"learning_rate": 0.03, "feature_fraction": 0.6},
}
POPULARITY_DAYS = 14  # for filling short lists; both versions picked it on w1
# Scored week -> training weeks, in the order they run.
SPLITS = {1: (5, 4, 3, 2), 2: (5, 4, 3)}


def score(settings: Settings, out: Path, params: dict, opts: pipeline.Options) -> None:
    settings = replace(settings, popularity_days=POPULARITY_DAYS)
    pipeline._frames_dir = lambda s, variant, k: s.artifacts_dir / "compare" / variant / f"w{k}"
    variant = pipeline.TT if opts.twotower else pipeline.NO_TT
    names = pipeline.variant_features(variant)
    context = {}
    with pipeline._open(settings) as con:
        key = pipeline.data_fingerprint(con)
        # The frames of a scored week hold every candidate. w2 is built first, as a scored week.
        for scored, weeks in ((2, (2,)), (1, (1, 3, 4, 5))):
            pipeline.VALID_WEEK = scored
            for k in weeks:
                pipeline.build_frames(con, settings, opts, k, variant, key)
        for k in SPLITS:
            popular = pipeline._popular(con, settings, k)
            context[k] = (evaluate.truth(con, settings, k), evaluate.warm_cids(con, settings, k))
            context[k] += (popular, pipeline._n_articles(con))
    out.mkdir(parents=True, exist_ok=True)
    rounds = None
    for k, train_weeks in SPLITS.items():
        fixed = {"rounds": rounds}
        if rounds is None:
            valid = pipeline.frame_files(settings, variant, k, "valid")
            fixed = {"rounds": opts.max_rounds, "valid": valid}
        files = pipeline._train_files(settings, variant, train_weeks)
        model = ranker.train(files, settings, params=params, features=names, **fixed)
        rounds = rounds or model.rounds
        truth, warm, popular, n_articles = context[k]
        parts = []
        for path in pipeline.frame_files(settings, variant, k, "full"):
            frame = pd.read_parquet(path, columns=["cid", "aid", *names])
            parts.append(ranker.predict(model, frame, popular, frame["cid"].unique()))
        result = evaluate.score(pd.concat(parts), truth, warm=warm, n_articles=n_articles)
        result["ap"].rename("ap").to_frame().to_parquet(out / f"ap_w{k}.parquet")
        opts.log(f"w{k}: MAP@12 {result['map']:.5f}, {rounds} trees")


def compare(new: Path, old: Path) -> dict:
    out = {}
    for k in SPLITS:
        a, b = (pd.read_parquet(folder / f"ap_w{k}.parquet")["ap"] for folder in (new, old))
        out[f"w{k}"] = {
            "map": float(a.mean()),
            "reference_map": float(b.mean()),
            **paired_bootstrap(a, b, 1000, 42),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    one = steps.add_parser("score")
    one.add_argument("--root", type=Path, default=Path("."))
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--ranker", choices=RANKERS, required=True)
    two = steps.add_parser("compare")
    two.add_argument("new", type=Path)
    two.add_argument("old", type=Path)
    args = parser.parse_args()
    if args.step == "score":
        opts = pipeline.Options(max_rounds=1500)
        score(Settings(root=args.root.resolve()), args.out, RANKERS[args.ranker], opts)
    else:
        print(json.dumps(compare(args.new, args.old), indent=2))


if __name__ == "__main__":
    main()
