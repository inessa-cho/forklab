from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .analyzer import analyze
from .claude_adapter import fallback
from .experiments import compare, create, run
from .git_reader import AnalysisError, Limits
from .retrieval import ExperimentError
from .specification import generate


def main() -> int:
    parser = argparse.ArgumentParser(description="ForkLab: read-only public GitHub analyzer")
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser(
        "analyze", help="Analyze public GitHub repository without executing code"
    )
    a.add_argument("github_url")
    a.add_argument("--request", required=True)
    a.add_argument("--workspace", type=Path, default=Path("forklab-work"))
    a.add_argument("--timeout", type=float, default=60)
    a.add_argument("--max-repo-mib", type=int, default=100)
    a.add_argument("--max-files", type=int, default=5000)
    a.add_argument("--max-file-kib", type=int, default=512)
    s = commands.add_parser("spec", help="Create a new draft revision from existing analysis")
    s.add_argument("--analysis", required=True, type=Path)
    s.add_argument(
        "--use-claude", action="store_true", help="Report safe prompt fallback; CLI disabled"
    )
    e = commands.add_parser("experiment", help="Create and run local IR experiments")
    actions = e.add_subparsers(dest="action", required=True)
    c = actions.add_parser("create")
    c.add_argument("--template", choices=["ir-baseline"], required=True)
    c.add_argument("--id")
    c.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    c.add_argument("--model-path")
    c.add_argument("--workspace", type=Path, default=Path("forklab-work"))
    r = actions.add_parser("run")
    r.add_argument("experiment_id")
    r.add_argument("--workspace", type=Path, default=Path("forklab-work"))
    comp = commands.add_parser("compare")
    comp.add_argument("experiment_ids", nargs="+")
    comp.add_argument("--workspace", type=Path, default=Path("forklab-work"))
    args = parser.parse_args()
    try:
        if args.command == "analyze":
            result = analyze(
                args.github_url,
                args.request,
                args.workspace,
                Limits(
                    timeout=args.timeout,
                    repository_bytes=args.max_repo_mib * 1024**2,
                    files=args.max_files,
                    file_bytes=args.max_file_kib * 1024,
                ),
            )
        elif args.command == "experiment":
            result = (
                create(args.workspace, args.id, args.retriever, args.model_path)
                if args.action == "create"
                else run(args.workspace, args.experiment_id)
            )
        elif args.command == "compare":
            result = compare(args.workspace, args.experiment_ids)
        else:
            result = generate(args.analysis)
            if args.use_claude:
                print(fallback(result / "claude_prompt.md"), file=sys.stderr)
        print(result)
        return 0
    except (
        AnalysisError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        # Do not echo arbitrary URLs, Git stderr or untrusted input in errors.
        message = (
            str(exc)
            if isinstance(exc, (AnalysisError, ExperimentError))
            else "Invalid analysis input or filesystem operation failed."
        )
        print(f"forklab: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
