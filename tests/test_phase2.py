from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import socket
import sys
from pathlib import Path

import pytest
import yaml

from forklab.evaluation import evaluate
from forklab.experiments import compare, create, inside, load_config, load_dataset, run
from forklab.retrieval import MODEL_REVISION, ExperimentError, fuse, model_identity, rank


def read(path):
    return json.loads(path.read_text())


def snapshot(path):
    return {
        str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in path.rglob("*")
        if f.is_file()
    }


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Network access attempted in offline/model tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def test_metrics_hand_calculation_and_zero_queries():
    scores = evaluate(
        {"q": [("b", 2.0), ("a", 1.0)], "zero": [("a", 1.0)]},
        {"q": {"a": 3, "b": 1}, "zero": {"a": 0}},
    )
    expected = (1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3)) / 2
    assert scores["ndcg@10"] == pytest.approx(expected)
    assert scores["recall@100"] == 0.5


def test_metrics_cutoffs():
    ranks = [(f"d{i}", float(200 - i)) for i in range(101)]
    scores = evaluate({"q": ranks}, {"q": {"d10": 1, "d100": 1}})
    assert scores == {"ndcg@10": 0.0, "recall@100": 0.5}


def test_metrics_invalid_and_empty_rankings():
    with pytest.raises(ValueError):
        evaluate({}, {})
    with pytest.raises(ValueError):
        evaluate({"q": [("d", 1), ("d", 0)]}, {"q": {"d": 1}})
    assert evaluate({"q": []}, {"q": {"d": 1}}) == {"ndcg@10": 0.0, "recall@100": 0.0}


def test_rrf_and_ties():
    left = {"q": [("a", 20), ("b", 1)]}
    right = {"q": [("b", 0.9), ("a", 0.1)]}
    result = fuse(left, right, 60)["q"]
    assert result == [("a", 1 / 61 + 1 / 62), ("b", 1 / 61 + 1 / 62)]
    assert rank(["z", "a"], [0.0, 0.0]) == [("a", 0.0), ("z", 0.0)]
    with pytest.raises(ExperimentError):
        fuse(left, {}, 60)
    with pytest.raises(ExperimentError):
        rank(["a"], [float("nan")])


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("seed", -1),
        ("seed", 2**32),
        ("schema_version", True),
        ("schema_version", 2),
        ("dataset", "../escape"),
        ("retriever", "ray"),
        ("metrics", ["recall@100"]),
        ("parameters", {"b": 1.1}),
        ("parameters", {"k1": float("nan")}),
        ("parameters", {"k1": True}),
        ("parameters", {"unknown": 2}),
        ("parameters", []),
        ("experiment_id", "../x"),
        ("model", {}),
        ("unknown", "x"),
    ],
)
def test_bad_config(tmp_path, field, value):
    path = create(tmp_path, "EXP-001", "bm25")
    config = yaml.safe_load(path.read_text())
    config[field] = value
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ExperimentError):
        load_config(path)


@pytest.mark.parametrize(
    "content",
    [
        "seed: 1\nseed: 2",
        "x: &a [1]\ny: *a",
        '!!python/object/apply:os.system ["false"]',
        "[]",
        "{broken",
    ],
)
def test_unsafe_or_malformed_yaml(tmp_path, content):
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises((ExperimentError, yaml.YAMLError)):
        load_config(path)


def test_bm25_replay_without_dense_imports(tmp_path, monkeypatch):
    from forklab import retrieval

    original_import = retrieval.importlib.import_module

    def no_model(name, *args, **kwargs):
        if name in {"torch", "sentence_transformers"}:
            raise AssertionError("Dense import must not occur for BM25")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(retrieval.importlib, "import_module", no_model)
    path = create(tmp_path, None, "bm25")
    assert path.name == "EXP-001.yaml"
    assert create(tmp_path, None, "bm25").name == "EXP-002.yaml"
    first = run(tmp_path, "EXP-001")
    before = snapshot(first)
    second = run(tmp_path, "EXP-001")
    assert first != second and snapshot(first) == before
    assert read(first / "rankings.json") == read(second / "rankings.json")
    for metric in ["ndcg@10", "recall@100"]:
        assert read(first / "metrics.json")[metric] == read(second / "metrics.json")[metric]
    meta = read(first / "metadata.json")
    assert meta["model"] is None and meta["seed"] == 42 and meta["device"] == "cpu"
    assert meta["versions"]["rank-bm25"] == "0.2.2"
    assert "git_commit" in meta["code"] and meta["code"]["source_sha256"]
    assert (
        meta["dataset_sha256"] == hashlib.sha256((first / "dataset.json").read_bytes()).hexdigest()
    )
    run(tmp_path, "EXP-002")
    table = compare(tmp_path, ["EXP-001", "EXP-002"])
    rows = list(csv.DictReader(table.open()))
    assert rows[0]["run_id"] == second.name and len(rows) == 2
    assert compare(tmp_path, ["EXP-001", "EXP-002"]) != table


def test_id_collision_and_path_escape(tmp_path):
    create(tmp_path, "EXP-001", "bm25")
    before = snapshot(tmp_path)
    with pytest.raises(ExperimentError):
        create(tmp_path, "EXP-001", "bm25")
    assert snapshot(tmp_path) == before
    with pytest.raises(ExperimentError):
        inside(tmp_path, "../escape")
    (tmp_path / "results").symlink_to(tmp_path.parent)
    with pytest.raises(ExperimentError):
        run(tmp_path, "EXP-001")


def test_forced_run_id_collision(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import forklab.experiments as module

    class FrozenDate:
        @staticmethod
        def now(tz):
            return datetime(2026, 10, 30, tzinfo=UTC)

    class FrozenUUID:
        hex = "a" * 32

    monkeypatch.setattr(module, "datetime", FrozenDate)
    monkeypatch.setattr(module, "uuid4", FrozenUUID)
    create(tmp_path, "EXP-001", "bm25")
    first = run(tmp_path, "EXP-001")
    before = snapshot(first)
    with pytest.raises(FileExistsError):
        run(tmp_path, "EXP-001")
    assert snapshot(first) == before


def test_missing_model_records_failure(tmp_path):
    create(tmp_path, "EXP-001", "dense")
    with pytest.raises(ExperimentError, match="no download"):
        run(tmp_path, "EXP-001")
    folder = next((tmp_path / "results/EXP-001").iterdir())
    meta = read(folder / "metadata.json")
    scores = read(folder / "metrics.json")
    assert meta["status"] == scores["status"] == "failed"
    assert meta["error_type"] == "ExperimentError"
    assert scores["ndcg@10"] is None and scores["recall@100"] is None
    assert not (folder / "rankings.json").exists()
    with pytest.raises(ExperimentError, match="No successful"):
        compare(tmp_path, ["EXP-001", "EXP-002"])


def test_failed_serialization_does_not_leave_success_metrics(tmp_path, monkeypatch):
    import forklab.experiments as module

    original = module.json_write

    def fail_rankings(path, value):
        if path.name == "rankings.json":
            raise OSError("simulated disk failure")
        original(path, value)

    monkeypatch.setattr(module, "json_write", fail_rankings)
    create(tmp_path, "EXP-001", "bm25")
    with pytest.raises(ExperimentError):
        run(tmp_path, "EXP-001")
    folder = next((tmp_path / "results/EXP-001").iterdir())
    assert read(folder / "metrics.json")["status"] == "failed"
    assert read(folder / "metadata.json")["error_type"] == "OSError"


def test_comparison_rejects_changed_dataset(tmp_path):
    create(tmp_path, "EXP-001", "bm25")
    create(tmp_path, "EXP-002", "bm25")
    run(tmp_path, "EXP-001")
    data = read(tmp_path / "datasets/sample_ir.json")
    data["qrels"][0]["relevance"] = 2
    (tmp_path / "datasets/sample_ir.json").write_text(json.dumps(data))
    run(tmp_path, "EXP-002")
    with pytest.raises(ExperimentError, match="differ"):
        compare(tmp_path, ["EXP-001", "EXP-002"])
    with pytest.raises(ExperimentError):
        compare(tmp_path, ["EXP-001", "EXP-001"])


@pytest.mark.parametrize(
    "mutation",
    ["duplicate_doc", "dangling", "no_qrels", "negative", "duplicate_qrel", "empty_text"],
)
def test_invalid_data(tmp_path, mutation):
    create(tmp_path, "EXP-001", "bm25")
    path = tmp_path / "datasets/sample_ir.json"
    data = read(path)
    if mutation == "duplicate_doc":
        data["documents"].append(data["documents"][0])
    elif mutation == "dangling":
        data["qrels"][0]["doc_id"] = "missing"
    elif mutation == "no_qrels":
        data["qrels"] = []
    elif mutation == "negative":
        data["qrels"][0]["relevance"] = -1
    elif mutation == "duplicate_qrel":
        data["qrels"].append(data["qrels"][0])
    else:
        data["documents"][0]["text"] = ""
    path.write_text(json.dumps(data))
    with pytest.raises(ExperimentError):
        load_dataset(path)


def test_cli_experiment_flow(tmp_path, monkeypatch, capsys):
    from forklab.cli import main

    def command(*args):
        monkeypatch.setattr(sys, "argv", ["forklab", *args, "--workspace", str(tmp_path)])
        return main()

    for eid in ["EXP-001", "EXP-002"]:
        assert command("experiment", "create", "--template", "ir-baseline", "--id", eid) == 0
        assert command("experiment", "run", eid) == 0
    assert command("compare", "EXP-001", "EXP-002") == 0
    assert ".csv" in capsys.readouterr().out
    assert command("experiment", "create", "--template", "ir-baseline", "--id", "EXP-001") == 1
    assert "already exists" in capsys.readouterr().err
    (tmp_path / "experiments/EXP-001.yaml").write_text("{bad")
    assert command("experiment", "run", "EXP-001") == 1


@pytest.mark.model
@pytest.mark.parametrize("retriever", ["dense", "hybrid"])
def test_real_cpu_model_and_replay(tmp_path, retriever):
    model = Path(os.environ["FORKLAB_MODEL_PATH"])
    identity = model_identity(model, MODEL_REVISION)
    assert identity["sha256"]["model.safetensors"]
    create(tmp_path, "EXP-001", retriever, str(model))
    first = run(tmp_path, "EXP-001")
    before = snapshot(first)
    second = run(tmp_path, "EXP-001")
    assert snapshot(first) == before
    a = read(first / "rankings.json")
    b = read(second / "rankings.json")
    assert a == b
    scores = read(first / "metrics.json")
    meta = read(first / "metadata.json")
    assert scores["status"] == "success"
    assert 0 <= scores["ndcg@10"] <= 1 and scores["recall@100"] == 1
    assert meta["device"] == "cpu" and meta["model"]["revision"] == MODEL_REVISION
    assert scores["elapsed_seconds"] > 0 and scores["peak_rss_bytes"] > 0


@pytest.mark.model
def test_model_tamper_detected(tmp_path):
    model = Path(os.environ["FORKLAB_MODEL_PATH"])
    manifest = read(model / "manifest.json")
    manifest["sha256"]["model.safetensors"] = "0" * 64
    # Hard links for large immutable files; only mutate the separate test manifest.
    for name in manifest["sha256"]:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(model / name, dest)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ExperimentError, match="hash mismatch"):
        model_identity(tmp_path, MODEL_REVISION)
