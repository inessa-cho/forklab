from __future__ import annotations

import ast
import hashlib
import json
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any
from uuid import uuid4

from .git_reader import AnalysisError, GitReader, Limits, validate_url


def tokens(text: str) -> set[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return set(re.findall(r"[^\W_]{2,}", text.lower())) - {"the", "and", "add", "with", "for"}


def inspect_python(text: str) -> dict[str, Any]:
    tree = ast.parse(text)
    symbols = []
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append({"name": node.name, "kind": type(node).__name__, "line": node.lineno})
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append("." * node.level + (node.module or ""))
    return {"symbols": symbols, "imports": sorted(set(imports))}


def analyze(
    source: str,
    request: str,
    workspace: Path,
    limits: Limits | None = None,
    *,
    fixture: bool = False,
) -> Path:
    limits = limits or Limits()
    if not request.strip() or len(request) > 8000:
        raise AnalysisError("Request must contain 1–8000 characters.")
    source = source if fixture else validate_url(source)
    workspace.mkdir(parents=True, exist_ok=True)
    analysis_id = uuid4().hex
    output = workspace / "analysis" / analysis_id
    output.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix="forklab-", dir=workspace) as tmp:
            reader = GitReader(Path(tmp), limits, fixture=fixture)
            reader.clone(source)
            commit = reader.git("rev-parse", "HEAD").decode().strip()
            listing = reader.git(
                "ls-tree",
                "-rz",
                "--long",
                "HEAD",
                max_output=min(limits.repository_bytes, limits.files * 8192),
            )
            entries = listing.split(b"\0")[:-1]
            if len(entries) > limits.files:
                raise AnalysisError("Repository file count limit exceeded.")
            files: list[dict[str, Any]] = []
            warnings = []
            dependencies: dict[str, Any] = {}
            licenses = []
            total_text = 0
            for entry in entries:
                header, raw_path = entry.split(b"\t", 1)
                mode, kind, oid, size = header.split()
                path = raw_path.decode("utf-8", errors="replace")
                info: dict[str, Any] = {
                    "path": path,
                    "language": "python" if path.endswith(".py") else "other",
                    "symbols": [],
                    "imports": [],
                    "size": int(size) if size != b"-" else None,
                }
                files.append(info)
                if mode not in {b"100644", b"100755"} or kind != b"blob":
                    info["skipped"] = "symlink/submodule/non-regular object"
                    continue
                name = Path(path).name.lower()
                wanted = (
                    path.endswith(".py")
                    or name in {"pyproject.toml", "requirements.txt", "setup.cfg"}
                    or name.startswith(("license", "copying"))
                )
                if not wanted:
                    continue
                if int(size) > limits.file_bytes or total_text + int(size) > limits.text_bytes:
                    info["skipped"] = "text size budget"
                    continue
                raw = reader.git("cat-file", "blob", oid.decode(), max_output=limits.file_bytes)
                total_text += len(raw)
                info["sha256"] = hashlib.sha256(raw).hexdigest()
                try:
                    text = raw.decode("utf-8")
                    if path.endswith(".py"):
                        info.update(inspect_python(text))
                    elif name == "pyproject.toml":
                        data = tomllib.loads(text)
                        project = data.get("project", {})
                        dependencies[path] = {
                            "dependencies": project.get("dependencies", []),
                            "optional": project.get("optional-dependencies", {}),
                            "scripts": project.get("scripts", {}),
                        }
                    elif name.startswith(("license", "copying")):
                        licenses.append({"path": path, "sha256": info["sha256"]})
                    else:
                        dependencies[path] = {"declaration": text[:16000], "unverified": True}
                except (UnicodeError, SyntaxError, ValueError, RecursionError) as exc:
                    info["parse_error"] = type(exc).__name__
            candidates = []
            terms = tokens(request)
            for item in files:
                names = [s["name"] for s in item["symbols"]]
                matched = sorted(
                    terms & tokens(item["path"] + " " + " ".join(names + item["imports"]))
                )
                if matched:
                    candidates.append(
                        {
                            "path": item["path"],
                            "score": len(matched),
                            "reason": "Keyword matches in path/symbols/imports: "
                            + ", ".join(matched),
                            "symbols": [s for s in item["symbols"] if tokens(s["name"]) & terms],
                        }
                    )
            candidates.sort(key=lambda item: (-item["score"], item["path"]))
            candidates = candidates[:20]
            selected_stems = {Path(c["path"]).stem for c in candidates}
            impact = [
                {"path": f["path"], "reason": "Import stem overlaps selected file (heuristic)"}
                for f in files
                if any(i.split(".")[-1] in selected_stems for i in f["imports"])
            ]
            tests = [
                f["path"]
                for f in files
                if Path(f["path"]).name.startswith("test_") or "tests" in Path(f["path"]).parts
            ]
            warnings.extend(
                [
                    "Static keyword ranking is a heuristic, not a semantic correctness claim.",
                    "Dynamic imports, runtime behavior and interface compatibility are unverified.",
                    "License filenames were found, but reuse permission requires human review.",
                    "No target code or tests were executed; non-Python internals are not analyzed.",
                ]
            )
            if not candidates:
                warnings.append(
                    "No keyword matches: select modification points manually; no invented fallback."
                )
            if any("skipped" in f or "parse_error" in f for f in files):
                warnings.append(
                    "Some files were omitted or could not be parsed; inspect repository_map.json."
                )
            repo_map = {
                "schema_version": 1,
                "analysis_id": analysis_id,
                "source": source,
                "fixture": fixture,
                "commit": commit,
                "files": files,
                "entrypoints": [
                    f["path"]
                    for f in files
                    if Path(f["path"]).name in {"__main__.py", "main.py", "cli.py"}
                ],
                "dependencies": dependencies,
                "licenses": licenses,
                "warnings": warnings,
            }
            relevant = {
                "schema_version": 1,
                "request": request,
                "candidates": candidates,
                "test_files": tests,
                "impact": impact,
                "uncertainties": warnings,
            }
            for name, data in [
                ("repository_map.json", repo_map),
                ("relevant_files.json", relevant),
            ]:
                (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n")
        from .specification import generate

        generate(output, output)
        (output / "status.json").write_text(json.dumps({"schema_version": 1, "status": "complete"}))
        return output
    except Exception:
        (output / "status.json").write_text(json.dumps({"schema_version": 1, "status": "failed"}))
        raise
