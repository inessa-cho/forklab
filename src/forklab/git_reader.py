"""Isolated Git object reader. No checkout, shell, hooks or repository imports."""

from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


class AnalysisError(Exception):
    """Safe, user-facing error. Never include raw Git stderr or supplied URLs."""


@dataclass(frozen=True)
class Limits:
    timeout: float = 60
    repository_bytes: int = 100 * 1024 * 1024
    files: int = 5000
    file_bytes: int = 512 * 1024
    text_bytes: int = 8 * 1024 * 1024

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout) or (
            min(self.timeout, self.repository_bytes, self.files, self.file_bytes, self.text_bytes)
            <= 0
        ):
            raise AnalysisError("Limits must be positive.")


def validate_url(value: str) -> str:
    # Deliberately restrict the grammar: no credentials, escapes, ports or ref paths.
    match = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9][A-Za-z0-9-]{0,38})/([A-Za-z0-9_.-]{1,100})", value
    )
    if not match:
        raise AnalysisError("Expected public HTTPS GitHub URL: https://github.com/owner/repo")
    owner, repo = match.groups()
    repo = repo.removesuffix(".git")
    if not repo or repo in {".", ".."} or repo.startswith("-"):
        raise AnalysisError("Invalid GitHub repository name.")
    return f"https://github.com/{owner}/{repo}.git"


def disk_usage(root: Path) -> int:
    total = 0
    for p in root.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            continue  # Git may rename temporary pack files during sampling.
    return total


class GitReader:
    def __init__(self, root: Path, limits: Limits, *, fixture: bool = False) -> None:
        root = root.resolve()
        self.root = root
        self.limits = limits
        self.fixture = fixture
        self.home = root / "isolated-home"
        self.home.mkdir()
        self.repo = root / "repository.git"
        self.deadline = time.monotonic() + limits.timeout
        # Whitelist environment: no ambient Git config, helpers, proxies or SSH agents.
        self.env = {
            "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
            "HOME": str(self.home),
            "XDG_CONFIG_HOME": str(self.home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/usr/bin/false",
            "GIT_ALLOW_PROTOCOL": "file" if fixture else "https",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "LC_ALL": "C",
        }

    def run(self, args: Sequence[str], *, max_output: int = 1024 * 1024) -> bytes:
        cmd = [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "credential.helper=",
            "-c",
            "http.followRedirects=false",
            "-c",
            "http.maxRequests=1",
            "-c",
            "core.askPass=/usr/bin/false",
            "-c",
            "protocol.ext.allow=never",
            *args,
        ]
        budget = self.limits.repository_bytes

        # Separate isolated interpreter avoids unsafe preexec_fn in threaded callers.
        limiter = (
            "import os,resource,sys; "
            "n=int(sys.argv[1]); resource.setrlimit(resource.RLIMIT_FSIZE,(n,n)); "
            "os.execvp(sys.argv[2],sys.argv[2:])"
        )
        cmd = [sys.executable, "-I", "-c", limiter, str(budget), *cmd]

        with (
            tempfile.TemporaryFile(dir=self.root) as out,
            tempfile.TemporaryFile(dir=self.root) as err,
        ):
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.root,
                    env=self.env,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
            except OSError as exc:
                raise AnalysisError("Git executable unavailable.") from exc
            try:
                while True:
                    if time.monotonic() > self.deadline:
                        raise AnalysisError("Git analysis time limit exceeded.")
                    if (
                        disk_usage(self.root)
                        + os.fstat(out.fileno()).st_size
                        + os.fstat(err.fileno()).st_size
                        > budget
                    ):
                        raise AnalysisError("Repository storage limit exceeded.")
                    if os.fstat(out.fileno()).st_size > max_output:
                        raise AnalysisError("Git output limit exceeded.")
                    if proc.poll() is not None:
                        break
                    time.sleep(0.02)
                if proc.returncode:
                    raise AnalysisError(
                        "Git operation failed: inaccessible/public-only repository or resource limit."
                    )
                out.seek(0)
                return out.read(max_output + 1)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    def clone(self, source: str) -> None:
        if not self.fixture:
            source = validate_url(source)
        self.run(
            [
                "clone",
                "--bare",
                "--depth=1",
                "--no-local",
                "--no-hardlinks",
                "--template=",
                "--",
                source,
                str(self.repo),
            ]
        )

    def git(self, *args: str, max_output: int = 1024 * 1024) -> bytes:
        return self.run(["--git-dir", str(self.repo), *args], max_output=max_output)
