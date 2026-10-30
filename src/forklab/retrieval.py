from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class ExperimentError(ValueError):
    pass


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def rank(ids: list[str], scores: Any) -> list[tuple[str, float]]:
    pairs = [(doc, float(score)) for doc, score in zip(ids, scores, strict=True)]
    if not all(np.isfinite(s) for _, s in pairs):
        raise ExperimentError("Nonfinite retrieval score.")
    return sorted(pairs, key=lambda p: (-p[1], p[0]))


def bm25(
    documents: dict[str, str], queries: dict[str, str], parameters: dict[str, Any]
) -> dict[str, list[tuple[str, float]]]:
    ids = sorted(documents)
    corpus = [tokenize(documents[d]) for d in ids]
    if not all(corpus):
        raise ExperimentError("Every document must contain at least one token.")
    model = BM25Okapi(corpus, k1=parameters["k1"], b=parameters["b"], epsilon=parameters["epsilon"])
    return {q: rank(ids, model.get_scores(tokenize(text))) for q, text in queries.items()}


def model_identity(path: Path, revision: str) -> dict[str, Any]:
    if not path.is_dir() or not (path / "manifest.json").is_file():
        raise ExperimentError(
            "Local Dense model missing. Provision approved model; no download was attempted."
        )
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != revision:
        raise ExperimentError("Model ID/revision differs from configuration.")
    files = manifest.get("sha256", {})
    required = {
        "model.safetensors",
        "modules.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "1_Pooling/config.json",
        "sentence_bert_config.json",
        "config_sentence_transformers.json",
        "special_tokens_map.json",
        "vocab.txt",
    }
    if not required.issubset(files):
        raise ExperimentError("Model manifest is incomplete.")
    for name, digest in files.items():
        target = path / name
        if not target.resolve().is_relative_to(path.resolve()) or target.is_symlink():
            raise ExperimentError("Invalid model manifest path.")
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ExperimentError("Model content hash mismatch.")
    modules = json.loads((path / "modules.json").read_text())
    allowed = {
        "sentence_transformers.models.Transformer",
        "sentence_transformers.models.Pooling",
        "sentence_transformers.models.Normalize",
    }
    if not isinstance(modules, list) or any(
        m.get("type") not in allowed or m.get("path") not in {"", "1_Pooling", "2_Normalize"}
        for m in modules
    ):
        raise ExperimentError("Unsupported model module configuration.")
    return {"model_id": MODEL_ID, "revision": revision, "sha256": files}


def dense(
    documents: dict[str, str],
    queries: dict[str, str],
    parameters: dict[str, Any],
    model_path: Path,
    revision: str,
    seed: int,
) -> dict[str, list[tuple[str, float]]]:
    model_identity(model_path, revision)
    # Environment changes are process-local. Constructor uses local files and no auth token.
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        try:
            torch = importlib.import_module("torch")
            st = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise ExperimentError(
                "Dense dependencies missing. Install the approved dense extra first."
            ) from exc
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(parameters["threads"])
        torch.use_deterministic_algorithms(True)
        model = st.SentenceTransformer(
            str(model_path.resolve()),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
            model_kwargs={"use_safetensors": True},
        )
        ids = sorted(documents)
        qids = sorted(queries)
        docs = model.encode(
            [documents[d] for d in ids],
            batch_size=parameters["batch_size"],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        vectors = model.encode(
            [queries[q] for q in qids],
            batch_size=parameters["batch_size"],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return {q: rank(ids, scores) for q, scores in zip(qids, vectors @ docs.T, strict=True)}
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def fuse(
    left: dict[str, list[tuple[str, float]]], right: dict[str, list[tuple[str, float]]], k: int
) -> dict[str, list[tuple[str, float]]]:
    if set(left) != set(right) or k <= 0:
        raise ExperimentError("Incompatible RRF inputs.")
    result = {}
    for query, left_ranking in left.items():
        scores: dict[str, float] = {}
        for ranking in (left_ranking, right[query]):
            for position, (doc, _) in enumerate(ranking, 1):
                scores[doc] = scores.get(doc, 0.0) + 1 / (k + position)
        result[query] = sorted(scores.items(), key=lambda p: (-p[1], p[0]))
    return result
