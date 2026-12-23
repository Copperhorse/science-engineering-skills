# Packaging, Configuration & Structured Logging Patterns

Use this reference when scaffolding a `src/`-layout Python data science package, authoring `pyproject.toml`, managing reproducible environments (`uv` or `venv`), choosing between `dataclasses` and Pydantic v2, or configuring structured logging.

---

## 1. Recommended `src/`-Layout Project Structure

Separating exploratory notebooks from importable library code prevents accidental imports from the working directory and forces tests to run against the installed package.

```text
revenue-pipeline/
├── pyproject.toml              # Single source of truth for metadata, deps, ruff, mypy, pytest
├── uv.lock                     # Pinned lockfile (or requirements.lock for pip-tools)
├── .env.example                # Documented env var keys with safe dummy defaults (NO real secrets)
├── .gitignore                  # Ignores .venv/, .env, data/raw/, __pycache__/, .mypy_cache/
├── notebooks/                  # Read-only exploration & diagnostics; imports from src package
│   └── 01_eda_transactions.ipynb
├── src/
│   └── revenue_pipeline/
│       ├── __init__.py         # Exports public API + __version__
│       ├── config.py           # Pydantic v2 BaseSettings + frozen dataclasses
│       ├── io.py               # Parquet/CSV/API readers & idempotent atomic writers
│       ├── transforms.py       # Pure, typed, vectorized DataFrame/array functions
│       ├── logging_config.py   # Structured JSON/KV logging formatter (configured by CLI only)
│       └── cli.py              # Entry point wiring config -> logging -> io -> transforms
└── tests/
    ├── test_transforms.py      # Unit, schema, empty-input, and numerical parity tests
    └── test_config.py          # Env/config validation and error-path tests
```

### Separation Rules
1. **No side effects on import:** Importing `revenue_pipeline.transforms` must never read files, connect to networks, mutate global state, or call `logging.basicConfig()`.
2. **Notebooks call the package, never vice versa:** Once logic stabilizes in a notebook, extract it to `src/revenue_pipeline/transforms.py` and import it back into the notebook.
3. **Atomic file writes:** Write outputs to a temporary sibling file (`output.parquet.tmp`) and rename with `Path.replace(output_path)` so interrupted jobs never leave corrupt partial files.

---

## 2. Production `pyproject.toml` Template (PEP 621)

Follow Ponytail minimalism: keep runtime `[project.dependencies]` lean; place linters, type checkers, and test runners under `[dependency-groups]` (PEP 735, supported by `uv` and modern `pip`) or `[project.optional-dependencies]`.

```toml
[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "revenue-pipeline"
version = "0.1.0"
description = "Vectorized revenue aggregation pipeline."
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "polars>=1.19,<2.0",
    "pydantic>=2.9,<3.0",
    "pydantic-settings>=2.6,<3.0",
]

[project.scripts]
revenue-pipeline = "revenue_pipeline.cli:main"

[project.optional-dependencies]
dev = [
    "mypy>=1.13",
    "pytest>=8.3",
    "ruff>=0.8",
]

[tool.hatch.build.targets.wheel]
packages = ["src/revenue_pipeline"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "NPY", "PD", "S", "RUF"]
ignore = ["S101"]  # Allow assert in tests; scope with per-file-ignores in larger repos

[tool.ruff.lint.per-file-ignores]
"src/**" = ["T201"]  # Flag stray print() in production code if T20 is enabled

[tool.mypy]
python_version = "3.11"
strict = true
warn_unreachable = true
disallow_any_generics = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"
```

*Note:* Ruff rule groups `NPY` (NumPy 2.0/modern RNG checks), `PD` (pandas anti-pattern checks), and `S` (Bandit security checks) catch common data-science bugs automatically. Enable `T20` (`flake8-print`) under `select` to forbid `print()` in `src/`.

---

## 3. Virtual Environment & Dependency Hygiene

### Option A: `uv` (Fastest, Deterministic Lockfile)

```bash
uv venv --python 3.11
uv sync --extra dev          # Creates/uses uv.lock and installs editable package
uv run ruff check src tests
uv run mypy src
uv run pytest
```

### Option B: Standard Library `venv` + `pip` (Zero Extra Tooling)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip freeze > requirements.lock
```

### Dependency Discipline
- Always pin upper major versions (`polars>=1.19,<2.0`, `pydantic>=2.9,<3.0`) in `pyproject.toml` and exact versions in `uv.lock` / `requirements.lock`.
- Separate notebook-only visualization libraries (`jupyterlab`, `matplotlib`, `seaborn`) into an optional `[project.optional-dependencies] notebooks = [...]` group so production images stay small and secure.
- Never install both heavy redundant stacks (e.g., Dask + Ray + Spark) when single-node Polars handles the workload.

---

## 4. `dataclasses` vs. Pydantic v2 Decision Matrix

| Criterion | `@dataclass(frozen=True, slots=True)` | Pydantic v2 (`BaseModel` / `BaseSettings`) |
|---|---|---|
| **Primary role** | Internal domain DTOs, pure algorithm configs, tight loops | External untrusted inputs (JSON, YAML, env vars, API/CLI payloads) |
| **Runtime validation** | None by default (add lightweight checks in `__post_init__`) | Rich schema validation, coercion control, custom `@field_validator` / `@model_validator` |
| **Dependencies** | Python standard library (`dataclasses`) | External (`pydantic>=2.0`, `pydantic-settings>=2.0`) |
| **Memory & speed** | Lowest overhead (`slots=True` removes per-instance `__dict__`) | Fast Rust core (`pydantic-core`), still slower than raw dataclasses for millions of rows |
| **Secret protection** | Manual (`repr=False`) | Built-in `SecretStr` masks values in logs and tracebacks |
| **Serialization** | `dataclasses.asdict()` | `model_dump()`, `model_dump_json()`, `model_validate()`, JSON Schema export |

### Pydantic v1 -> v2 Migration Traps to Avoid

| Deprecated Pydantic v1 (DO NOT USE) | Modern Pydantic v2 (USE THIS) |
|---|---|
| `class Config: extra = "forbid"` | `model_config = ConfigDict(extra="forbid", frozen=True)` |
| `@validator("col")` | `@field_validator("col")` + `@classmethod` |
| `@root_validator` | `@model_validator(mode="after")` (or `"before"`) |
| `obj.dict()` / `obj.json()` | `obj.model_dump()` / `obj.model_dump_json()` |
| `Model.parse_obj(data)` / `Model.parse_raw(s)` | `Model.model_validate(data)` / `Model.model_validate_json(s)` |
| `from pydantic import BaseSettings` | `from pydantic_settings import BaseSettings, SettingsConfigDict` |

### Immutable Runtime Config Pattern

```python
from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class RuntimeConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REV_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
    )

    input_dir: Path
    output_dir: Path
    min_amount: float = Field(default=0.0, ge=0.0)
    max_concurrency: int = Field(default=8, ge=1, le=64)
    warehouse_token: SecretStr | None = None
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
```

---

## 5. Structured Logging Without `print()` or PII Leakage

### Library vs. Entrypoint Rule
- **Inside library modules (`transforms.py`, `io.py`):** Only create a module logger (`logger = logging.getLogger(__name__)`). Never attach handlers or call `basicConfig()`.
- **Inside CLI / application entrypoint (`cli.py`):** Configure handlers, level, and structured JSON formatting once at startup.

```python
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    """Minimal stdlib JSON log formatter with zero third-party dependencies."""

    _RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
```

### Safe Structured Log Usage

```python
logger = logging.getLogger(__name__)

# Good: structured operational metrics, zero PII or secrets
logger.info(
    "Completed daily aggregation",
    extra={"rows_in": rows_in, "rows_out": rows_out, "elapsed_ms": round(elapsed_ms, 2)},
)

# Bad: never log raw user rows, emails, tokens, or unmasked URLs with query keys
# logger.info(f"Processing row {row.to_dict()} with token {token}")
```
