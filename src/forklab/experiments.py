from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from yaml.nodes import MappingNode

from .evaluation import VERSION, evaluate
from .retrieval import MODEL_ID, MODEL_REVISION, ExperimentError, bm25, dense, fuse, model_identity

METRICS = ["ndcg@10", "recall@100"]
DEFAULTS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25, "rrf_k": 60, "batch_size": 8, "threads": 1}


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen = set()
        for key, _ in node.value:
            name = self.construct_object(key, deep=deep)
            if not isinstance(name, str) or name in seen:
                raise ExperimentError("YAML keys must be unique strings.")
            seen.add(name)
        return super().construct_mapping(node, deep=deep)


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"EXP-[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ExperimentError(
            "Experiment ID must start EXP- and contain only letters, digits, _ or -."
        )
    return value


def json_write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def inside(workspace: Path, relative: str) -> Path:
    root = workspace.resolve()
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ExperimentError("Path escapes the experiment workspace.")
    return path


def load_config(path: Path) -> dict[str, Any]:
    if path.stat().st_size > 65536:
        raise ExperimentError("Configuration exceeds 64 KiB.")
    raw = path.read_text(encoding="utf-8")
    if any(
        isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
        for token in yaml.scan(raw)
    ):
        raise ExperimentError("YAML aliases/anchors are unsupported.")
    config = yaml.load(raw, Loader=UniqueLoader)
    required = {
        "schema_version",
        "experiment_id",
        "dataset",
        "retriever",
        "seed",
        "metrics",
        "parameters",
    }
    if (
        not isinstance(config, dict)
        or set(config) - required - {"model"}
        or not required.issubset(config)
    ):
        raise ExperimentError("Missing or unknown configuration fields.")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ExperimentError("Unsupported schema version.")
    identifier(config["experiment_id"])
    if config["dataset"] != "sample_ir" or config["retriever"] not in ("bm25", "dense", "hybrid"):
        raise ExperimentError("Unsupported dataset or retriever.")
    if type(config["seed"]) is not int or not 0 <= config["seed"] <= 2**32 - 1:
        raise ExperimentError("Seed must be an integer in [0, 2**32-1].")
    if config["metrics"] != METRICS:
        raise ExperimentError("Metrics must be [ndcg@10, recall@100].")
    p = config["parameters"]
    allowed = {
        "bm25": {"k1", "b", "epsilon"},
        "dense": {"batch_size", "threads"},
        "hybrid": set(DEFAULTS),
    }[config["retriever"]]
    if not isinstance(p, dict) or set(p) - allowed:
        raise ExperimentError("Unknown retriever parameters.")
    resolved = {key: DEFAULTS[key] for key in allowed} | p
    for key, value in resolved.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ExperimentError("Parameters must be finite numbers, not booleans.")
        if key in {"rrf_k", "threads", "batch_size"}:
            maximum = {"rrf_k": 10000, "threads": 8, "batch_size": 64}[key]
            if type(value) is not int or not 1 <= value <= maximum:
                raise ExperimentError("Integer parameter outside supported range.")
        elif not (0 <= value <= 1 if key == "b" else 0 < value <= 10):
            raise ExperimentError("BM25 parameter outside supported range.")
    config["parameters"] = resolved
    if config["retriever"] != "bm25":
        model = config.get("model")
        if not isinstance(model, dict) or set(model) != {"id", "revision", "path"}:
            raise ExperimentError("Dense configuration requires model id/revision/path.")
        if (
            model["id"] != MODEL_ID
            or model["revision"] != MODEL_REVISION
            or not isinstance(model["path"], str)
            or not model["path"]
        ):
            raise ExperimentError("Unsupported model identity or path.")
    elif "model" in config:
        raise ExperimentError("BM25 configuration must not specify a model.")
    return config


def create(
    workspace: Path, experiment_id: str | None, retriever: str, model_path: str | None = None
) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    folder = inside(workspace, "experiments")
    folder.mkdir(exist_ok=True)
    if experiment_id is None:
        i = 1
        while (folder / f"EXP-{i:03}.yaml").exists():
            i += 1
        experiment_id = f"EXP-{i:03}"
    identifier(experiment_id)
    if retriever not in ("bm25", "dense", "hybrid"):
        raise ExperimentError("Unsupported retriever.")
    path = folder / (experiment_id + ".yaml")
    if path.exists():
        raise ExperimentError("Experiment ID already exists; no file was overwritten.")
    data_dir = inside(workspace, "datasets")
    data_dir.mkdir(exist_ok=True)
    dataset = inside(workspace, "datasets/sample_ir.json")
    if not dataset.exists():
        with dataset.open("x", encoding="utf-8") as stream:
            stream.write(files("forklab").joinpath("data/sample_ir.json").read_text())
    config: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "dataset": "sample_ir",
        "retriever": retriever,
        "seed": 42,
        "metrics": METRICS,
        "parameters": {},
    }
    if retriever != "bm25":
        config["model"] = {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "path": model_path or "models/all-MiniLM-L6-v2",
        }
    with path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    return path


def load_dataset(
    path: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]], str]:
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ExperimentError("Fixture dataset exceeds 2 MiB.")
    raw = path.read_bytes()
    data = json.loads(raw)
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "description", "documents", "queries", "qrels"}
        or data["schema_version"] != 1
    ):
        raise ExperimentError("Invalid dataset schema.")
    tables = []
    for section, key in [("documents", "doc_id"), ("queries", "query_id")]:
        rows = data[section]
        if not isinstance(rows, list) or not rows or len(rows) > 1000:
            raise ExperimentError("Dataset must contain 1–1000 documents/queries.")
        table = {}
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) != {key, "text"}
                or not isinstance(row[key], str)
                or not re.fullmatch(r"[A-Za-z0-9_-]+", row[key])
                or row[key] in table
                or not isinstance(row["text"], str)
                or not row["text"].strip()
                or len(row["text"]) > 10000
            ):
                raise ExperimentError("Invalid or duplicate document/query.")
            table[row[key]] = row["text"]
        tables.append(table)
    documents, queries = tables
    qrels: dict[str, dict[str, int]] = {}
    if not isinstance(data["qrels"], list):
        raise ExperimentError("Judgments must be a list.")
    for row in data["qrels"]:
        if not isinstance(row, dict) or set(row) != {"query_id", "doc_id", "relevance"}:
            raise ExperimentError("Invalid relevance judgment.")
        q, d, grade = row["query_id"], row["doc_id"], row["relevance"]
        if (
            not isinstance(q, str)
            or not isinstance(d, str)
            or q not in queries
            or d not in documents
            or type(grade) is not int
            or not 0 <= grade <= 4
            or d in qrels.get(q, {})
        ):
            raise ExperimentError("Invalid, duplicate, or dangling relevance judgment.")
        qrels.setdefault(q, {})[d] = grade
    if set(qrels) != set(queries):
        raise ExperimentError("Every query needs relevance judgments (zero grades allowed).")
    return documents, queries, qrels, hashlib.sha256(raw).hexdigest()


def code_identity() -> dict[str, Any]:
    package = Path(__file__).resolve().parent
    project = package.parents[1]
    digest = hashlib.sha256()
    for file in sorted(package.rglob("*.py")):
        digest.update(file.relative_to(package).as_posix().encode())
        digest.update(file.read_bytes())
    result: dict[str, Any] = {
        "source_sha256": digest.hexdigest(),
        "git_commit": None,
        "git_dirty": None,
        "git_reason": "Project is not a Git repository.",
    }
    if not (project / ".git").exists():
        return result
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
    }
    try:

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(project), *args],
                env=env,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()

        result.update(
            git_commit=git("rev-parse", "HEAD"),
            git_dirty=bool(git("status", "--porcelain")),
            git_reason=None,
        )
    except (OSError, subprocess.SubprocessError):
        result["git_reason"] = "Git metadata unavailable."
    return result


def run(workspace: Path, experiment_id: str) -> Path:
    identifier(experiment_id)
    config = load_config(inside(workspace, f"experiments/{experiment_id}.yaml"))
    if config["experiment_id"] != experiment_id:
        raise ExperimentError("Filename and experiment ID mismatch.")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    output = inside(workspace, f"results/{experiment_id}/{run_id}")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=True)
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "seed": config["seed"],
        "retriever": config["retriever"],
        "parameters": config["parameters"],
        "evaluation_version": VERSION,
        "python": sys.version,
        "platform": platform.platform(),
        "device": "cpu",
        "versions": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "code": code_identity(),
        "status": "failed",
        "model": None,
        "artifacts": [
            "config.yaml",
            "metadata.json",
            "metrics.json",
            "rankings.json",
            "dataset.json",
        ],
        "memory_scope": "Process lifetime peak RSS; includes imports and any previous runs in same process.",
        "time_scope": "Dataset loading, model/hash validation, retrieval and evaluation; excludes final serialization.",
    }
    started = time.perf_counter()
    cpu_started = time.process_time()
    scores: dict[str, Any] = {
        "schema_version": 1,
        "status": "failed",
        "ndcg@10": None,
        "recall@100": None,
    }
    error = None
    try:
        dataset_path = inside(workspace, "datasets/sample_ir.json")
        if dataset_path.stat().st_size > 2 * 1024 * 1024:
            raise ExperimentError("Fixture dataset exceeds 2 MiB.")
        with (output / "dataset.json").open("xb") as stream:
            stream.write(dataset_path.read_bytes())
        documents, queries, qrels, data_hash = load_dataset(output / "dataset.json")
        metadata["dataset_sha256"] = data_hash
        metadata["evaluation_signature"] = hashlib.sha256(
            (data_hash + VERSION).encode()
        ).hexdigest()
        p = config["parameters"]
        if config["retriever"] == "bm25":
            rankings = bm25(documents, queries, p)
        else:
            model_path = Path(config["model"]["path"])
            if not model_path.is_absolute():
                model_path = inside(workspace, config["model"]["path"])
            metadata["model"] = model_identity(model_path, config["model"]["revision"])
            dense_ranks = dense(
                documents, queries, p, model_path, config["model"]["revision"], config["seed"]
            )
            rankings = (
                dense_ranks
                if config["retriever"] == "dense"
                else fuse(bm25(documents, queries, p), dense_ranks, p["rrf_k"])
            )
        scores.update(evaluate(rankings, qrels), status="success")
        json_write(output / "rankings.json", {"schema_version": 1, "queries": rankings})
        metadata["status"] = "success"
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as exc:
        # Record a failed run, but never mark a missing model or mock as a successful Dense run.
        error = exc
        scores.update(status="failed", **{"ndcg@10": None, "recall@100": None})
        metadata["error_type"] = type(exc).__name__
        metadata["error"] = (
            str(exc)
            if isinstance(exc, ExperimentError)
            else "Execution failed; inspect inputs and local environment."
        )
    scores["elapsed_seconds"] = time.perf_counter() - started
    scores["cpu_seconds"] = time.process_time() - cpu_started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scores["peak_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
    json_write(output / "metrics.json", scores)
    metadata["artifacts"] = sorted(p.name for p in output.iterdir()) + ["metadata.json"]
    json_write(output / "metadata.json", metadata)  # completion record written last
    if error is not None:
        raise ExperimentError(
            f"Experiment failed; result preserved at {output}. {metadata['error']}"
        ) from error
    return output


def compare(workspace: Path, experiment_ids: list[str]) -> Path:
    if len(experiment_ids) < 2 or len(experiment_ids) != len(set(experiment_ids)):
        raise ExperimentError("Compare requires at least two distinct experiment IDs.")
    selected = []
    for eid in experiment_ids:
        identifier(eid)
        root = inside(workspace, f"results/{eid}")
        successful = []
        for path in root.glob("*/metadata.json"):
            if not path.resolve().is_relative_to(workspace.resolve()):
                raise ExperimentError("Result path escapes workspace.")
            meta = json.loads(path.read_text())
            if meta.get("status") == "success":
                successful.append((meta["timestamp"], meta["run_id"], path.parent, meta))
        if not successful:
            raise ExperimentError(f"No successful run for {eid}.")
        _, _, folder, meta = max(successful)
        metrics = json.loads((folder / "metrics.json").read_text())
        if metrics.get("status") != "success":
            raise ExperimentError("Inconsistent run status.")
        selected.append((meta, metrics))
    if len({m["evaluation_signature"] for m, _ in selected}) != 1:
        raise ExperimentError("Dataset/qrels or evaluation settings differ; comparison rejected.")
    output = inside(workspace, f"results/comparison-{uuid4().hex}.csv")
    columns = [
        "experiment_id",
        "run_id",
        "retriever",
        *METRICS,
        "elapsed_seconds",
        "cpu_seconds",
        "peak_rss_bytes",
        "status",
    ]
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for meta, metrics in selected:
            writer.writerow({key: meta[key] if key in meta else metrics[key] for key in columns})
    return output
