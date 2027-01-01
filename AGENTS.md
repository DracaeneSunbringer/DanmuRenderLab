# AGENTS.md

Guidelines and local verification commands for contributors and coding agents working on **DanmuRenderLab**.

## Project Constraints

- **Python version**: 3.10+ (CI tests 3.10, 3.11, and 3.12).
- **Zero third-party runtime dependencies**: Production code under `src/danmu_lab/` must use only the Python standard library. Keep `[project].dependencies` in `pyproject.toml` empty.
- **Offline tests**: All unit tests must pass without network access.
- **Typing hygiene**: Prefer `collections.abc` (`Iterable`, `Mapping`, `Sequence`) over deprecated `typing` aliases (PEP 585).

## Local Setup

Install the package in editable mode from the repository root:

```bash
python -m pip install -e .
```

To also install local lint, typecheck, build, and pre-commit tools:

```bash
python -m pip install -e ".[dev]"
```

## Verification Commands (CI Parity)

Run these commands locally before pushing commits so local checks match `.github/workflows/ci.yml`:

### 1. Lint & Format

```bash
ruff check .
ruff format --check .
```

### 2. Static Type Checking

```bash
mypy src tests
```

### 3. Pre-commit Hooks

```bash
pre-commit run --all-files
```

### 4. Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 5. CLI Smoke Check

Write outputs to a temporary directory so the working tree stays clean:

```bash
SMOKE_DIR="$(mktemp -d)"
danmu-render-lab \
  --comments samples/sample_comments.json \
  --frames samples/frame_saliency.json \
  --profile config/default_profile.json \
  --output "$SMOKE_DIR/preview.ass" \
  --report "$SMOKE_DIR/report.json"
rm -rf "$SMOKE_DIR"
```

### 6. Packaging Check

```bash
python -m build
```
