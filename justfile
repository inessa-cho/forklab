setup:
    uv sync --locked
format:
    uv run --no-sync --offline ruff format src tests examples
check:
    uv run --no-sync --offline ruff check src tests examples
    uv run --no-sync --offline ruff format --check src tests examples
    uv run --no-sync --offline mypy src
    uv run --no-sync --offline pytest --cov=forklab --cov-report=term-missing
test:
    uv run --no-sync --offline pytest

model-check:
    uv run --no-sync --offline pytest -m model
