from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest

from recsys import data, evaluate, pipeline
from recsys.config import Settings
from recsys.pipeline import NO_TT, TT, Options, PipelineError
from recsys.twotower import TwoTowerConfig, checkpoint_path

GRID = {"a": {"num_leaves": 7, "min_data_in_leaf": 10}}


def options(log=None, **changes) -> Options:
    tower = TwoTowerConfig(epochs=1, batch_size=256, dim=16, attr_dim=4, hidden=16)
    return Options(
        chunk=150, negatives=10, max_rounds=30, early_stopping=5, bootstrap=100, grid=GRID,
        tower=tower, log=log or (lambda text: None), **changes,
    )  # fmt: skip


@pytest.fixture(scope="module")
def finished(settings, tmp_path_factory):
    """Every step run once on a private root, with the week-0 truth reads counted."""
    root = tmp_path_factory.mktemp("pipeline")
    own = replace(
        settings, root=root, db_path=root / "recsys.duckdb", artifacts_dir=root / "artifacts",
        reports_dir=root / "reports", tmp_dir=root / "tmp", n_candidates=40,
    )  # fmt: skip
    own.db_path.write_bytes((settings.root / "snapshot.duckdb").read_bytes())
    (root / pipeline.SYNTHETIC_MARKER).write_text("made up")
    asked: list[tuple[str, int]] = []
    real, step = evaluate.truth, ""

    def counted(con, settings, k):
        asked.append((step, k))
        return real(con, settings, k)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluate, "truth", counted)
        # Fewer training weeks, for speed. The patch lasts for the module, so reruns match.
        patch.setattr(pipeline, "TUNE_TRAIN_WEEKS", (3, 2))
        patch.setattr(pipeline, "FINAL_TRAIN_WEEKS", (3, 2, 1))
        for step in ("retrieval", "tune", "final", "report"):  # noqa: B007
            pipeline.run(step, own, options(), weeks=(3, 2, 1, 0))
        yield own, asked


def load(settings, name: str) -> dict:
    return json.loads((settings.reports_dir / name).read_text(encoding="utf-8"))


def test_week_0_is_read_once_and_only_by_final(finished):
    _, asked = finished
    assert [step for step, k in asked if k == 0] == ["final"]


def test_reports_are_complete_and_labelled(finished):
    settings, _ = finished
    tuning, final = load(settings, "tuning.json"), load(settings, "final.json")
    assert tuning["synthetic"] and final["synthetic"]
    assert tuning["methods"]["rules"]["map"] == max(t["map"] for t in tuning["rules_trials"])
    assert {t["variant"] for t in tuning["trials"]} == {NO_TT, TT}
    assert set(final["methods"]) == {
        "popularity", "buy_again", "rules", "retrieval_order", "twotower_order",
        "ranker_no_twotower", "ranker_twotower",
    }  # fmt: skip
    assert set(final["full_system_minus"]) == set(final["methods"]) - {final["full_system"]}
    full = final["methods"][final["full_system"]]
    assert full["map"] > final["methods"]["popularity"]["map"]
    assert full["warm"]["n_customers"] + full["cold"]["n_customers"] == final["n_customers"]
    assert 0 < full["recall"] <= final["candidate_recall"][final["selected"]["variant"]] <= 1
    text = (settings.reports_dir / "results.md").read_text(encoding="utf-8")
    assert "SYNTHETIC DATA" in text and "Test week (w0)" in text


def test_saved_predictions_are_full_lists_for_every_buyer(finished):
    settings, _ = finished
    final = load(settings, "final.json")
    for name in final["methods"]:
        pred = pd.read_parquet(settings.artifacts_dir / "final" / f"pred_{name}.parquet")
        assert pred["cid"].nunique() == final["n_customers"]
        assert (pred.groupby("cid").size() == 12).all()
        assert not pred.duplicated(["cid", "aid"]).any()


def test_final_refuses_a_second_run(finished):
    settings, _ = finished
    before = (settings.reports_dir / "final.json").read_bytes()
    with pytest.raises(PipelineError, match="already opened and scored"):
        pipeline.run("final", settings, options())
    assert (settings.reports_dir / "final.json").read_bytes() == before


def test_finished_work_is_reused(finished):
    settings, _ = finished
    lines: list[str] = []
    checkpoint = checkpoint_path(settings, 3).stat().st_mtime_ns
    before = load(settings, "tuning.json")
    pipeline.run("retrieval", settings, options(lines.append), weeks=(3, 2, 1, 0))
    pipeline.run("tune", settings, options(lines.append))
    assert checkpoint_path(settings, 3).stat().st_mtime_ns == checkpoint
    assert not [line for line in lines if line.startswith(("frames ", "ranker:"))]
    assert load(settings, "tuning.json")["methods"] == before["methods"]


def test_frames_follow_the_data(finished):
    """Changing week 1's purchases must rebuild its frames, not reuse the old labels."""
    settings, _ = finished
    with data.connect(settings) as con:
        old = pipeline.data_fingerprint(con)
        key = pipeline._frame_key(settings, options(), 1, NO_TT, old)
        con.execute("BEGIN")
        con.execute("DELETE FROM tx WHERE t_dat = ?", [settings.cutoff(1)])
        new = pipeline.data_fingerprint(con)
        con.execute("ROLLBACK")
    assert new != old
    assert pipeline._frame_key(settings, options(), 1, NO_TT, new) != key


def test_without_two_tower(fresh_db, monkeypatch):
    con, settings = fresh_db()
    con.close()
    settings = replace(settings, n_candidates=40)
    monkeypatch.setattr(pipeline, "TUNE_TRAIN_WEEKS", (2,))
    monkeypatch.setattr(pipeline, "FINAL_TRAIN_WEEKS", (2, 1))
    for step in ("retrieval", "tune", "final", "report"):
        pipeline.run(step, settings, options(twotower=False))
    final = load(settings, "final.json")
    assert final["full_system"] == "ranker_no_twotower"
    assert not [m for m in final["methods"] if m.endswith("_twotower") and "no_" not in m]
    assert not list(settings.artifacts_dir.glob("twotower*"))
    assert not final["synthetic"]


def test_training_frames_never_use_week_0(finished):
    settings, _ = finished
    with data.connect(settings) as con, pytest.raises(PipelineError, match="week 0"):
        pipeline.build_frames(con, settings, options(), 0, NO_TT, "x")


@pytest.mark.parametrize(("free", "message"), [(1.5, "1.5 GB free"), (None, "nvidia-smi")])
def test_cuda_needs_free_memory(finished, monkeypatch, free, message):
    monkeypatch.setattr(pipeline, "gpu_free_gb", lambda: free)
    with pytest.raises(PipelineError, match=message):
        pipeline.check_device(Options(device="cuda"))
    pipeline.check_device(Options(device="cpu"))


def test_sample_never_replaces_an_unmarked_folder(settings, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(PipelineError, match="not marked"):
        pipeline.make_sample(replace(settings, root=tmp_path))
    assert (tmp_path / "keep.txt").exists()


@pytest.fixture
def before_final(finished, tmp_path):
    """A copy of the finished root as it was before `final` ran."""
    settings, _ = finished
    root = tmp_path / "copy"
    shutil.copytree(settings.root, root)
    own = replace(
        settings, root=root, db_path=root / "recsys.duckdb", artifacts_dir=root / "artifacts",
        reports_dir=root / "reports", tmp_dir=root / "tmp",
    )  # fmt: skip
    (own.reports_dir / "final.json").unlink()
    (own.reports_dir / "test_week_opened.json").unlink()
    shutil.rmtree(own.artifacts_dir / "final")
    return own


def crash(*args, **kwargs):
    raise OSError("simulated crash")


def test_crash_after_opening_week_0_uses_it_up(before_final, monkeypatch):
    settings = before_final
    real = evaluate.truth
    saved = settings.artifacts_dir / "final" / "pred_popularity.parquet"

    def crash_on_week_0(con, settings, k):
        if k == 0:
            assert saved.exists()  # predictions come first
            assert load(settings, "test_week_opened.json")["run"] == 1
            crash()
        return real(con, settings, k)

    with monkeypatch.context() as patch:
        patch.setattr(evaluate, "truth", crash_on_week_0)
        with pytest.raises(OSError, match="simulated"):
            pipeline.step_final(settings, options())
    assert not (settings.reports_dir / "final.json").exists()
    with pytest.raises(PipelineError, match="did not finish"):
        pipeline.step_final(settings, options())
    text = pipeline.step_report(settings, options()).read_text(encoding="utf-8")
    assert "opened 1 time(s), but no run finished" in text

    assert pipeline.step_final(settings, options(force=True))["run"] == 2
    text = pipeline.step_report(settings, options()).read_text(encoding="utf-8")
    assert "opened 2 times" in text and "from run 2" in text
    assert "every finished scoring" not in text  # the first run never finished

    # A repeat that finishes keeps the earlier score in view.
    assert pipeline.step_final(settings, options(force=True))["run"] == 3
    text = pipeline.step_report(settings, options()).read_text(encoding="utf-8")
    table = text.split("MAP@12 of every finished scoring:")[1]
    assert "| 2 | 20" in table and "| 3 | 20" in table

    # A forced fourth run that crashes still counts, although final.json is from run 3.
    with monkeypatch.context() as patch:
        patch.setattr(evaluate, "truth", crash_on_week_0_again(real))
        with pytest.raises(OSError, match="simulated"):
            pipeline.step_final(settings, options(force=True))
    assert load(settings, "final.json")["run"] == 3
    assert load(settings, "final_run3.json")["run"] == 3
    text = pipeline.step_report(settings, options()).read_text(encoding="utf-8")
    assert "opened 4 times" in text and "from run 3" in text
    assert text.count("| 3 | 20") == 1  # final.json and its copy hold the same run


def test_final_refuses_settings_tuned_for_other_code(before_final, monkeypatch):
    settings = before_final
    monkeypatch.setattr(pipeline, "FEATURES", pipeline.FEATURES[:-1])
    with pytest.raises(PipelineError, match="code changed after tuning"):
        pipeline.step_final(settings, options())
    assert not (settings.reports_dir / "test_week_opened.json").exists()


def crash_on_week_0_again(real):
    return lambda con, settings, k: crash() if k == 0 else real(con, settings, k)


def test_crash_before_opening_week_0_does_not_use_it_up(before_final, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "predict", crash)
        with pytest.raises(OSError, match="simulated"):
            pipeline.step_final(before_final, options())
    assert not (before_final.reports_dir / "test_week_opened.json").exists()
    out = pipeline.step_final(before_final, options())
    assert out["run"] == 1
    text = pipeline.step_report(before_final, options()).read_text(encoding="utf-8")
    assert "opened" not in text


@pytest.mark.parametrize("module", ["candidates", "features", "ranker"])
def test_frames_follow_the_code(finished, monkeypatch, module):
    settings, _ = finished
    before = pipeline._frame_key(settings, options(), 1, NO_TT, "x")
    real = pipeline._source
    changed = getattr(pipeline, module)
    monkeypatch.setattr(
        pipeline, "_source", lambda m: real(m) + ("# edited" if m is changed else "")
    )
    assert pipeline._frame_key(settings, options(), 1, NO_TT, "x") != before


def test_checkpoints_must_match_their_note(before_final, monkeypatch):
    settings = before_final
    with data.connect(settings) as con:
        key = pipeline.data_fingerprint(con)
    weeks = (3, 2, 1, 0)
    pipeline.check_towers(settings, options(), weeks, key)

    def refused(reason: str, opts=None, data_key: str = key) -> None:
        with pytest.raises(PipelineError, match=reason):
            pipeline.check_towers(settings, opts or options(), weeks, data_key)

    refused("different data", data_key="other")
    other = replace(options(), tower=TwoTowerConfig(epochs=2, dim=16))
    refused("different config", other)
    real = pipeline._source
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "_source", lambda module: real(module) + "# edited")
        refused("different code")

    note = checkpoint_path(settings, 1).with_suffix(".json")
    kept = json.loads(note.read_text(encoding="utf-8"))
    assert kept["seconds"] > 0 and kept["peak_gpu_gb"] is None
    note.write_text(json.dumps(kept | {"checkpoint": "0"}), encoding="utf-8")
    refused("not the file in its note")
    note.unlink()
    refused("no note")
    for step in (pipeline.step_tune, pipeline.step_final):
        with pytest.raises(PipelineError, match="no note"):
            step(settings, options())
    assert pipeline.step_retrieval(settings, options(), weeks) == [1]
    pipeline.check_towers(settings, options(), weeks, key)


@pytest.mark.parametrize("problem", ["missing file", "failed check"])
def test_bad_raw_data_gives_one_line_and_exit_2(tmp_path, monkeypatch, capsys, problem):
    own = Settings(root=tmp_path)
    own.reports_dir.mkdir(parents=True)
    saved = own.reports_dir / "data_checks.json"
    saved.write_text('{"ok": false}')
    monkeypatch.setattr(Settings, "default", classmethod(lambda cls: own))
    if problem == "failed check":

        def fail(*args, **kwargs):
            raise data.DataCheckError("data checks failed: tx_null_ids_or_dates=1")

        monkeypatch.setattr(data, "build", fail)
    assert pipeline.main(["build"]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1
    assert ("customers.csv" if problem == "missing file" else "tx_null_ids") in error
    assert saved.read_text() == '{"ok": false}'


@pytest.mark.parametrize("name", ["tuning.json", "test_week_opened.json", "final.json"])
def test_damaged_report_gives_one_line_and_exit_2(before_final, monkeypatch, capsys, name):
    monkeypatch.setattr(Settings, "default", classmethod(lambda cls: before_final))
    (before_final.reports_dir / name).write_text("{broken", encoding="utf-8")
    assert pipeline.main(["final"]) == 2  # a damaged record must not allow another scoring
    error = capsys.readouterr().err
    assert name in error and "damaged" in error and error.count("\n") == 1


def test_tuning_without_settings_is_refused(before_final):
    pipeline.write_json(before_final.reports_dir / "tuning.json", {"data": "x"})
    with pytest.raises(PipelineError, match="no methods, selected"):
        pipeline.step_final(before_final, options())
    empty = {"data": "x", "methods": {}, "selected": {}}
    pipeline.write_json(before_final.reports_dir / "tuning.json", empty)
    for step in (pipeline.step_final, pipeline.step_report):
        with pytest.raises(PipelineError, match="no selected"):
            step(before_final, options())


def test_damaged_table_gives_one_line_and_exit_2(before_final, monkeypatch, capsys):
    monkeypatch.setattr(Settings, "default", classmethod(lambda cls: before_final))

    def damaged(*args):
        raise pa.ArrowInvalid("Parquet magic bytes not found")

    monkeypatch.setattr(pipeline, "step_tune", damaged)
    assert pipeline.main(["tune"]) == 2
    assert "saved table is damaged" in capsys.readouterr().err


def test_an_empty_record_still_counts_as_an_opened_week(before_final):
    pipeline.write_json(before_final.reports_dir / "final.json", {})
    with pytest.raises(PipelineError, match="already opened"):
        pipeline.step_final(before_final, options())


def test_build_notices_an_edit_of_the_same_size_and_a_bad_zip(finished, tmp_path):
    settings, _ = finished
    raw = tmp_path / "raw"
    shutil.copytree(settings.raw_dir, raw)
    own = replace(
        settings, raw_dir=raw, reports_dir=tmp_path / "reports", db_path=tmp_path / "db.duckdb"
    )
    first = data.build(own)
    assert data._finished_report(own) == first
    articles = raw / "articles.csv"
    text = articles.read_bytes()
    articles.write_bytes(text)
    os.utime(articles, ns=(1, 1))
    assert data._finished_report(own) is None
    articles.rename(raw / "articles.csv.zip")
    with pytest.raises(data.DataCheckError, match="download it again"):
        data.build(own, force=True)


@pytest.mark.parametrize("bad", [["--device", "cud"], ["--weeks", "9"], ["--weeks", "-1"]])
def test_bad_arguments_are_refused(bad, capsys):
    with pytest.raises(SystemExit) as stopped:
        pipeline.main(["retrieval", *bad])
    assert stopped.value.code == 2
    assert bad[0] in capsys.readouterr().err
