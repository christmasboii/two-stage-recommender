from __future__ import annotations

import json
import shutil

import pytest
from fastapi.testclient import TestClient

from app.api import app
from recsys import data, pipeline
from recsys.candidates import SOURCES
from recsys.pipeline import Options


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A finished made-up run on its own root, in the default folder layout the API expects."""
    settings = pipeline.Settings(
        root=tmp_path_factory.mktemp("api"), threads=2, memory_limit="1GB"
    )
    pipeline.make_sample(settings, n_customers=400, n_articles=200)
    options = Options(
        twotower=False, negatives=10, max_rounds=20, early_stopping=5, bootstrap=50,
        grid={"a": {"num_leaves": 7, "min_data_in_leaf": 10}}, log=lambda text: None,
    )  # fmt: skip
    pipeline.run("all", settings, options)
    return settings


@pytest.fixture(scope="module")
def client(served):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RECSYS_ROOT", str(served.root))
        with TestClient(app) as made:
            yield made


@pytest.fixture(scope="module")
def customers(served):
    """One customer with history and one without, read before the API opens the database."""
    with data.connect(served) as con:
        cutoff = served.cutoff(0)
        warm = con.execute(
            "SELECT customer_id FROM customers SEMI JOIN (SELECT cid FROM tx WHERE t_dat < ?) "
            "USING (cid) ORDER BY cid LIMIT 1", [cutoff]
        ).fetchone()[0]  # fmt: skip
        cold = con.execute(
            "SELECT customer_id FROM customers ANTI JOIN (SELECT cid FROM tx WHERE t_dat < ?) "
            "USING (cid) ORDER BY cid LIMIT 1", [cutoff]
        ).fetchone()[0]  # fmt: skip
    return warm, cold


def test_health(customers, client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["week_start"] == "2020-09-16"
    assert body["synthetic_data"] is True


@pytest.mark.parametrize("k", [1, 12, 50])
def test_known_customer(customers, client, k):
    body = client.get(f"/recommend/{customers[0]}", params={"k": k}).json()
    assert body["known_customer"] and body["has_history"]
    assert [item["rank"] for item in body["items"]] == list(range(1, k + 1))
    assert len({item["article_id"] for item in body["items"]}) == k
    for item in body["items"]:
        assert len(item["article_id"]) == 10
        assert item["name"] and not item["type"].startswith("type ")
        assert item["sources"] and set(item["sources"]) <= set(SOURCES)


def test_matches_the_measured_predictions(served, customers, client):
    import pandas as pd

    pred = pd.read_parquet(
        served.artifacts_dir / "final" / "pred_ranker_no_twotower.parquet"
    )
    ready = client.app.state.recommender
    cid = int(pred["cid"].iloc[0])
    customer_id = ready.con.execute(
        "SELECT customer_id FROM customers WHERE cid = ?", [cid]
    ).fetchone()[0]
    items = client.get(f"/recommend/{customer_id}").json()["items"]
    expected = ready.articles["article_id"].iloc[pred.loc[pred["cid"] == cid, "aid"]].tolist()
    assert [item["article_id"] for item in items] == expected


def test_customer_without_history(customers, client):
    body = client.get(f"/recommend/{customers[1]}").json()
    assert body["known_customer"] and not body["has_history"]
    assert len(body["items"]) == 12


def test_unknown_customer_gets_popularity(customers, client):
    body = client.get("/recommend/nobody").json()
    assert not body["known_customer"]
    assert len(body["items"]) == 12
    assert {tuple(item["sources"]) for item in body["items"]} == {("pop",)}


@pytest.mark.parametrize("k", ["0", "51", "many"])
def test_k_is_validated(customers, client, k):
    assert client.get("/recommend/nobody", params={"k": k}).status_code == 422


def test_starts_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_ROOT", str(tmp_path))
    with TestClient(app) as empty:
        assert empty.get("/health").json()["status"] == "not_ready"
        assert empty.get("/recommend/nobody").status_code == 503


@pytest.mark.parametrize("name", ["serving.json", "ranker_final/no_twotower/model.txt"])
def test_damaged_files_are_reported_not_fatal(served, tmp_path, monkeypatch, name):
    root = tmp_path / "copy"
    shutil.copytree(served.root / "artifacts", root / "artifacts")
    (root / "data").mkdir()
    (root / "data" / "recsys.duckdb").write_bytes(b"not a database")
    (root / "artifacts" / name).write_text("{broken", encoding="utf-8")
    monkeypatch.setenv("RECSYS_ROOT", str(root))
    with TestClient(app) as broken:
        health = broken.get("/health").json()
        assert health["status"] == "not_ready" and health["detail"]
        assert broken.get("/recommend/nobody").status_code == 503


def test_two_tower_file_must_match_its_note(served, tmp_path, monkeypatch):
    root = tmp_path / "copy"
    shutil.copytree(served.root / "artifacts", root / "artifacts")
    (root / "data").mkdir()
    (root / "data" / "recsys.duckdb").touch()
    folder = root / "artifacts"
    serving = json.loads((folder / "serving.json").read_text(encoding="utf-8"))
    pipeline.write_json(folder / "serving.json", {**serving, "variant": "twotower"})
    shutil.copytree(folder / "ranker_final" / "no_twotower", folder / "ranker_final" / "twotower")
    (folder / "twotower_w0.pt").write_bytes(b"swapped")
    pipeline.write_json(folder / "twotower_w0.json", {"checkpoint": "another"})
    monkeypatch.setenv("RECSYS_ROOT", str(root))
    with TestClient(app) as broken:
        assert "not the file in its note" in broken.get("/health").json()["detail"]
