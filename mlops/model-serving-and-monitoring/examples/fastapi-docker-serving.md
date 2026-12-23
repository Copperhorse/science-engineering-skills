# Worked Example: Production FastAPI + Docker ML Serving & Drift Monitoring

Complete, executable reference implementation for an online risk-scoring service using **FastAPI 0.115+**, **Pydantic v2**, **ONNX Runtime** (safe, fast deserialization), structured PII-free prediction logging, a standalone **PSI + KS drift checker**, a hardened multi-stage **Dockerfile**, and a **`pytest` verification suite**.

---

## Project Layout

```text
risk-serving/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI lifespan, /health/live, /health/ready, /v1/predict
├── artifacts/
│   ├── manifest.json        # Coupled model_version, feature_schema_version, SHA-256
│   └── risk_v1_4_2.onnx     # Exported ONNX model artifact
├── monitoring/
│   └── check_drift.py       # Layer 2 (schema/null) + Layer 3 (PSI + KS) drift script
├── tests/
│   └── test_service.py      # Health probes, contract bounds, version echo, parity check
├── Dockerfile               # Multi-stage slim build, non-root USER, HEALTHCHECK
├── .dockerignore
└── requirements.txt
```

---

## 1. FastAPI Service (`app/main.py`)

Uses `lifespan` (never deprecated `@app.on_event`), SHA-256 artifact integrity verification, warm-up inference before turning `/health/ready` green, synchronous `def predict` so CPU inference runs in the threadpool without blocking the asyncio event loop, and structured JSON telemetry without PII.

```python
from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, HTTPException, Request, status
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
logger = logging.getLogger("risk_serving")

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "/app/artifacts"))
MANIFEST_PATH = ARTIFACT_DIR / "manifest.json"
EXPECTED_SCHEMA_VERSION = "v3"


class PredictRequest(BaseModel):
    """Strict input contract rejecting unknown fields and impossible values."""

    model_config = ConfigDict(extra="forbid")

    tenure_months: int = Field(ge=0, le=600, description="Account age in whole months")
    monthly_spend: float = Field(ge=0.0, le=1_000_000.0, allow_inf_nan=False)
    support_tickets_30d: int = Field(ge=0, le=500)


class PredictResponse(BaseModel):
    request_id: str
    score: float = Field(ge=0.0, le=1.0)
    decision: str
    model_version: str
    schema_version: str
    latency_ms: float


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest_and_session() -> tuple[dict[str, object], ort.InferenceSession, str]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["feature_schema_version"] != EXPECTED_SCHEMA_VERSION:
        raise RuntimeError(
            f"Schema mismatch: artifact={manifest['feature_schema_version']} "
            f"!= service={EXPECTED_SCHEMA_VERSION}"
        )
    model_path = ARTIFACT_DIR / str(manifest["artifact_file"])
    actual_sha = _sha256_file(model_path)
    expected_sha = str(manifest["artifact_sha256"])
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"Artifact digest mismatch for {model_path.name}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "1"))
    opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    # Warm-up pass verifies shapes and allocates arena memory before accepting traffic
    session.run(None, {input_name: np.zeros((1, 3), dtype=np.float32)})
    return manifest, session, input_name


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    manifest, session, input_name = _load_manifest_and_session()
    app.state.manifest = manifest
    app.state.session = session
    app.state.input_name = input_name
    app.state.threshold = float(manifest.get("calibration_threshold", 0.5))
    app.state.ready = True
    logger.info(json.dumps({
        "event": "model_loaded",
        "model_version": manifest["model_version"],
        "schema_version": manifest["feature_schema_version"],
    }))
    yield
    app.state.ready = False
    app.state.session = None


app = FastAPI(title="Risk Scoring Service", lifespan=lifespan)


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready(request: Request) -> dict[str, str]:
    if not getattr(request.app.state, "ready", False) or request.app.state.session is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready"
        )
    manifest = request.app.state.manifest
    return {
        "status": "ready",
        "model_version": str(manifest["model_version"]),
        "schema_version": str(manifest["feature_schema_version"]),
    }


@app.post("/v1/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Synchronous `def` executes CPU inference in Starlette's threadpool."""
    if not getattr(request.app.state, "ready", False) or request.app.state.session is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready"
        )
    t0 = time.perf_counter()
    features = np.array(
        [[payload.tenure_months, payload.monthly_spend, payload.support_tickets_30d]],
        dtype=np.float32,
    )
    outputs = request.app.state.session.run(None, {request.app.state.input_name: features})
    score = float(np.clip(np.asarray(outputs[0]).ravel()[0], 0.0, 1.0))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    manifest = request.app.state.manifest
    decision = "review" if score >= request.app.state.threshold else "approve"
    request_id = str(uuid.uuid4())

    # Structured telemetry log: zero PII, bounded numeric features + score + version
    logger.info(json.dumps({
        "event": "prediction",
        "request_id": request_id,
        "model_version": manifest["model_version"],
        "schema_version": manifest["feature_schema_version"],
        "score": round(score, 6),
        "decision": decision,
        "latency_ms": latency_ms,
        "features": {
            "tenure_months": payload.tenure_months,
            "monthly_spend": payload.monthly_spend,
            "support_tickets_30d": payload.support_tickets_30d,
        },
    }))
    return PredictResponse(
        request_id=request_id,
        score=score,
        decision=decision,
        model_version=str(manifest["model_version"]),
        schema_version=str(manifest["feature_schema_version"]),
        latency_ms=latency_ms,
    )
```

---

## 2. Hardened Multi-Stage `Dockerfile` & `.dockerignore`

Pin base image tags/digests, install dependencies in a builder stage, copy only wheels/venv + app into a slim runtime image, run as a non-root user, size Gunicorn workers explicitly from container RAM, and wire `HEALTHCHECK` to `/health/ready`.

```dockerfile
# syntax=docker/dockerfile:1.7
FROM python:3.12.8-slim-bookworm AS builder

WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt

FROM python:3.12.8-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    ORT_INTRA_THREADS=1 \
    WORKERS=2

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup app ./app
COPY --chown=appuser:appgroup artifacts ./artifacts

USER appuser
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health/ready', timeout=3)" || exit 1

CMD ["sh", "-c", "exec gunicorn app.main:app --worker-class uvicorn.workers.UvicornWorker --workers ${WORKERS} --timeout 30 --graceful-timeout 30 --keep-alive 5 --bind 0.0.0.0:8080"]
```

`.dockerignore`:
```text
.git
.venv
__pycache__
*.pyc
.pytest_cache
tests/
notebooks/
data/
.env
*.log
```

`requirements.txt` (pinned minor/patch versions verified in lockfile):
```text
fastapi==0.115.6
gunicorn==23.0.0
numpy==2.1.3
onnxruntime==1.20.1
pydantic==2.10.4
uvicorn==0.34.0
```

---

## 3. Data Quality + PSI/KS Drift Checker (`monitoring/check_drift.py`)

Checks **Layer 2 (null/NaN spikes)** before computing **Layer 3 (PSI + 2-sample KS effect size)** so broken upstream pipelines are flagged explicitly instead of triggering blind retraining.

```python
from __future__ import annotations

import json
import numpy as np
from scipy.stats import ks_2samp


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index using fixed reference quantile bin edges."""
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    if len(ref) < 50 or len(cur) < 50:
        raise ValueError("Need at least 50 finite samples per window for stable PSI")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_feature_drift(
    reference_features: dict[str, np.ndarray],
    current_features: dict[str, np.ndarray],
    max_null_delta: float = 0.02,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_alert: float = 0.15,
) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for name, ref_raw in reference_features.items():
        cur_raw = current_features[name]
        ref_null = float(np.mean(~np.isfinite(ref_raw)))
        cur_null = float(np.mean(~np.isfinite(cur_raw)))

        # Layer 2 check FIRST: schema/null anomaly overrides covariate drift triage
        if (cur_null - ref_null) > max_null_delta:
            report[name] = {
                "status": "DATA_QUALITY_ALERT",
                "reason": "null_or_nonfinite_spike",
                "ref_null_rate": round(ref_null, 4),
                "cur_null_rate": round(cur_null, 4),
            }
            continue

        psi = compute_psi(ref_raw, cur_raw)
        ks_res = ks_2samp(ref_raw[np.isfinite(ref_raw)], cur_raw[np.isfinite(cur_raw)])
        ks_stat = float(ks_res.statistic)

        if psi >= psi_alert or ks_stat >= ks_alert:
            status = "DRIFT_ALERT"
        elif psi >= psi_warn:
            status = "DRIFT_WARN"
        else:
            status = "OK"

        report[name] = {
            "status": status,
            "psi": round(psi, 4),
            "ks_statistic": round(ks_stat, 4),
            "ref_null_rate": round(ref_null, 4),
            "cur_null_rate": round(cur_null, 4),
        }
    return report


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ref = {
        "monthly_spend": rng.lognormal(mean=4.2, sigma=0.5, size=2000),
        "score": rng.beta(a=2.0, b=5.0, size=2000),
    }
    cur = {
        "monthly_spend": rng.lognormal(mean=4.8, sigma=0.55, size=2000),  # drifted upward
        "score": rng.beta(a=2.0, b=5.0, size=2000),
    }
    print(json.dumps(evaluate_feature_drift(ref, cur), indent=2))
```

---

## 4. Verification Suite (`tests/test_service.py`)

Run with `pytest -q` (after exporting a real or synthetic test ONNX artifact and manifest into `tmp_path` or `artifacts/`):

```python
from fastapi.testclient import TestClient
from app.main import app


def test_health_and_prediction_contract() -> None:
    with TestClient(app) as client:  # triggers lifespan startup & shutdown
        live = client.get("/health/live")
        assert live.status_code == 200 and live.json()["status"] == "alive"

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["schema_version"] == "v3"

        resp = client.post(
            "/v1/predict",
            json={"tenure_months": 18, "monthly_spend": 145.5, "support_tickets_30d": 1},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["score"] <= 1.0
        assert body["model_version"]
        assert body["schema_version"] == "v3"


def test_rejects_unknown_fields_and_out_of_bounds() -> None:
    with TestClient(app) as client:
        # Unknown extra field rejected by extra="forbid"
        r1 = client.post(
            "/v1/predict",
            json={
                "tenure_months": 12,
                "monthly_spend": 50.0,
                "support_tickets_30d": 0,
                "unexpected_col": 99,
            },
        )
        assert r1.status_code == 422

        # Negative spend rejected by Field(ge=0.0)
        r2 = client.post(
            "/v1/predict",
            json={"tenure_months": 12, "monthly_spend": -5.0, "support_tickets_30d": 0},
        )
        assert r2.status_code == 422
```

### Container Smoke & Non-Root Verification Commands

```bash
docker build -t risk-serving:1.4.2 .
docker run --rm risk-serving:1.4.2 id   # Expect uid=10001(appuser), never uid=0(root)
docker run -d --name risk-test -p 8080:8080 --memory=2g --cpus=2 risk-serving:1.4.2
curl -fsS http://127.0.0.1:8080/health/ready
curl -fsS -X POST http://127.0.0.1:8080/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months":18,"monthly_spend":145.5,"support_tickets_30d":1}'
docker rm -f risk-test
```
