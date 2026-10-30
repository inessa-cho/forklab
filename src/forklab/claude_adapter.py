"""Fail closed until an installed Claude CLI tool-isolation contract is verified."""

from pathlib import Path


def fallback(prompt: Path) -> str:
    return (
        "Claude CLI execution is disabled: tool/file isolation is not verified. "
        f"Draft retained. Review and manually provide this prompt: {prompt}"
    )
