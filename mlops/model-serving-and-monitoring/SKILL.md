---
name: model-serving-and-monitoring
description: Design, package, serve, and monitor production ML models across batch scoring, FastAPI 0.115+ REST APIs, async worker queues, and embedded ONNX/edge runtimes. Covers batch-first architecture selection, safe serialization (safetensors, ONNX, skops.io) with immutable model+schema versioning, Pydantic v2 validation, FastAPI lifespan loading, sync-vs-async concurrency rules, /health/live and /health/ready probes, hardened multi-stage Docker images with worker RAM sizing, four-layer monitoring (system, schema quality, PSI/KS/Wasserstein drift, delayed-label concept drift), and shadow/canary rollbacks. Hand off training lineage to experiment-tracking-and-reproducibility, upstream schema suites to data-quality-and-validation, GPU quantization to hardware-aware-ml-training-and-inference, GGUF/llama.cpp to local-llm-inference-optimization, and DAG scheduling to pipeline-orchestration-and-observability.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: mlops
---

# Model Serving and Monitoring

Ship the simplest serving architecture that meets latency and freshness SLAs, prevent training-serving skew and event-loop/OOM failures, monitor data quality before chasing drift, and keep instant rollback paths warm.

## Scope & Handoffs

- **In scope:** Serving pattern selection (batch, online REST, async queue, embedded/edge), safe model serialization (`safetensors`, ONNX, `skops.io`), coupled immutable model + feature-schema versioning, FastAPI 0.115+ + Pydantic v2 APIs, concurrency & worker RAM sizing, hardened Docker packaging, operational/schema/covariate/concept drift monitoring, and shadow/canary/rollback rollouts.
- **Hand off to adjacent skills:**
  - `experiment-tracking-and-reproducibility` for MLflow/W&B training runs, model registry promotion metadata, and seed/dataset lineage.
  - `data-quality-and-validation` for comprehensive Pandera/GX/dbt batch dataset contracts upstream of serving.
  - `hardware-aware-ml-training-and-inference` for deep PyTorch/ONNX quantization, distillation, and GPU memory profiling.
  - `local-llm-inference-optimization` for GGUF, `llama-server`, KV cache sizing, and token throughput tuning.
  - `pipeline-orchestration-and-observability` for Airflow/Prefect/Dagster scheduling of batch scoring jobs and DAG SLAs.
  - `model-evaluation-and-threshold-optimization` for offline metric selection, probability calibration, and threshold tuning.

## When to Activate

- Choosing between scheduled batch scoring, a FastAPI online endpoint, an async worker queue, or embedded ONNX inference.
- Wrapping a trained scikit-learn, XGBoost/LightGBM, PyTorch, or ONNX model in a production FastAPI service and Docker image.
- Sizing Gunicorn/Uvicorn workers against container RAM/VRAM limits or fixing FastAPI latency spikes and OOMKills.
- Implementing `/health/live` vs. `/health/ready`, structured prediction telemetry, PSI/KS/Wasserstein drift checks, or delayed-label tracking.
- Designing shadow deployments, canary traffic splits, automated rollback triggers, or auditing existing serving code for production traps.

## Prerequisites & Initial Inspection

Before proposing serving infrastructure or writing API code, inspect the model artifact, runtime, and SLAs:

```bash
python --version
python -c "import fastapi, pydantic; print('fastapi', fastapi.__version__, 'pydantic', pydantic.__version__)" 2>/dev/null || true
python -c "import onnxruntime as ort; print('ort', ort.__version__, ort.get_available_providers())" 2>/dev/null || true
nproc && free -h && df -h .
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "No GPU detected"
```

Verify five facts before designing the service:
1. **Freshness & latency requirement:** Does a live caller need predictions in <100–500 ms with request-time features, or can predictions be precomputed hourly/daily?
2. **Artifact footprint:** Serialized file size, deserialized RAM/VRAM peak (often 1.5–3x disk size), single-item CPU/GPU inference latency, and thread behavior.
3. **Feature provenance:** Where features come from at serving time vs. training time (to eliminate training-serving skew).
4. **Input/output contract:** Exact feature names, dtypes, numeric bounds, allowed categories, missing-value semantics, and label maturity lag.
5. **Container/host budget:** CPU quota, memory limit (`memory` cgroup limit, not host RAM), and concurrency target (RPS).

## Decision-Making Framework

Apply the **Ponytail Minimalism Gate** first: **default to scheduled batch inference** unless live request-time features or user-interactive latency strictly require an online API. Batch scoring eliminates 24/7 API uptime risk, autoscale lag, p99 tail-latency engineering, and online feature-store complexity.

Open [references/serving-architecture-and-drift.md](references/serving-architecture-and-drift.md) when you need detailed cost/latency math, serialization trade-offs, worker RAM calculations, drift formulas/thresholds, or the full canary/rollback runbook.

| Pattern | Best-Fit Conditions | Unsuitable When | Core Architecture | Key Trade-Off |
|---|---|---|---|---|
| **Batch Inference (Default)** | Daily/hourly churn, recommendations, risk scoring, lead ranking; predictions read from DB/Redis/warehouse | Real-time request context (fraud at checkout, live user text/image input) | Scheduled bulk job (`cron`/Airflow) writes versioned predictions keyed by entity ID | Simplest, highest throughput, lowest cost; bounded by staleness window |
| **Online Sync REST API** | Request-time features needed in <100–500 ms (fraud, dynamic pricing, live scoring); lightweight/medium models | Heavy inference >1 s per request, or offline bulk scoring | FastAPI + Pydantic v2 + Gunicorn/Uvicorn workers behind load balancer | Low latency & fresh context; requires HA, worker sizing, and p99 tail-latency defense |
| **Async Queue / Worker** | Compute >1 s per item (documents, audio/video, multi-step LLM/vision pipelines, large batch uploads) | Caller must block synchronously for <500 ms response | FastAPI accepts job -> returns `202` + `job_id` -> Redis/RabbitMQ/SQS -> worker pool + webhook/poll | Prevents HTTP timeouts and absorbs bursts; adds queue/idempotency/state management |
| **Embedded / Edge (ONNX)** | Sub-10 ms local latency, offline/air-gapped devices, strict privacy prohibiting network RPC | Large models needing centralized GPU batching or rapid silent model updates | ONNX Runtime / local shared library loaded directly in host process | Zero network hop & data stays local; model rollouts couple to app/device releases |

## Step-by-Step Workflow

1. **Select the Minimal Serving Pattern:** Challenge online API requests—if features are known ahead of time and staleness of minutes-to-hours is acceptable, serve precomputed batch predictions from a table or cache.
2. **Freeze Safe Artifacts & Coupled Schema Versions:** Export to a safe format (`safetensors` for PyTorch tensors, `ONNX` for cross-runtime/CPU speed, `skops.io` for scikit-learn). Never load untrusted `pickle`/`joblib` files. Couple immutable `model_version` (e.g., `churn-xgb-1.4.2`) with `feature_schema_version` (`v3`) and a SHA-256 artifact digest in a manifest.
3. **Build the Serving Contract & Lifecycle:** In FastAPI 0.115+, load and warm up the model **once** inside an async `lifespan` context manager (never deprecated `@app.on_event("startup")`, never inside the endpoint). Validate inputs/outputs with Pydantic v2 (`ConfigDict(extra="forbid")`, explicit bounds), echo `model_version` and `schema_version` in every response, and expose separate `/health/live` and `/health/ready` probes.
4. **Enforce Safe Concurrency & Worker Sizing:** Use synchronous `def predict(...)` (FastAPI threadpool) or multi-process Gunicorn workers for CPU-bound inference; **never** run blocking CPU/GPU compute directly inside `async def`. Size workers from container RAM:
   `max_workers = floor((container_ram_gb - os_headroom_gb) / (worker_ram_gb * safety_factor))`, typically capping threads per worker (`OMP_NUM_THREADS=1` or `2`, `intra_op_num_threads`) to avoid CPU oversubscription.
5. **Containerize & Harden:** Build a multi-stage slim Docker image with pinned base tags/digests, `.dockerignore`, a non-root `USER`, explicit `HEALTHCHECK` targeting `/health/ready`, and immutable model artifacts mounted or baked by versioned digest.
6. **Instrument Four-Layer Monitoring:** Log anonymized prediction records (request ID, timestamp, `model_version`, latency, bounded feature summaries, prediction score). Monitor in strict triage order: **(1) System/Operational** (p50/p95/p99 latency, RPS, 4xx/5xx, CPU/RAM/VRAM), **(2) Data Quality & Schema Drift** (null spikes, out-of-range, unseen categories), **(3) Covariate & Score Drift** (PSI, KS, Wasserstein, JS divergence), and **(4) Concept Drift** ($P(Y \mid X)$ performance once ground-truth labels mature).
7. **Roll Out Safely with Automated Rollback:** Keep the `N-1` model artifact warm/deployable. Promote `shadow -> canary (1% -> 5% -> 25% -> 100%)` with automatic rollback on 5xx spikes, p99 SLA breach, schema error surge, or score-distribution collapse.

## Technical Implementation

Open [examples/fastapi-docker-serving.md](examples/fastapi-docker-serving.md) for the complete, executable FastAPI `lifespan` + Pydantic v2 service, structured prediction logger, PSI/KS drift script, hardened multi-stage `Dockerfile`, `.dockerignore`, and `pytest` verification suite.

### Modern FastAPI 0.115+ Lifecycle, Probes & Sync Inference Handler

```python
from contextlib import asynccontextmanager
import os, time, uuid
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field
import numpy as np
import onnxruntime as ort

MODEL_VERSION = os.getenv("MODEL_VERSION", "risk-v1.4.2")
SCHEMA_VERSION = "v3"
MODEL_PATH = os.getenv("MODEL_PATH", "/app/artifacts/risk_v1_4_2.onnx")

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenure_months: int = Field(ge=0, le=600)
    monthly_spend: float = Field(ge=0.0, le=1_000_000.0)
    support_tickets_30d: int = Field(ge=0, le=500)

class PredictResponse(BaseModel):
    request_id: str
    score: float = Field(ge=0.0, le=1.0)
    model_version: str
    schema_version: str
    latency_ms: float

@asynccontextmanager
async def lifespan(app: FastAPI):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "2"))
    session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    # Warm-up pass catches shape/provider errors before /health/ready turns green
    dummy = np.zeros((1, 3), dtype=np.float32)
    session.run(None, {session.get_inputs()[0].name: dummy})
    app.state.session = session
    app.state.input_name = session.get_inputs()[0].name
    app.state.ready = True
    yield
    app.state.ready = False
    app.state.session = None

app = FastAPI(title="Risk Scoring API", version=MODEL_VERSION, lifespan=lifespan)

@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}

@app.get("/health/ready")
def health_ready(request: Request) -> dict[str, str]:
    if not getattr(request.app.state, "ready", False) or request.app.state.session is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
    return {"status": "ready", "model_version": MODEL_VERSION, "schema_version": SCHEMA_VERSION}

# Synchronous `def` runs in FastAPI's threadpool instead of blocking the asyncio event loop
@app.post("/v1/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
    t0 = time.perf_counter()
    features = np.array([[payload.tenure_months, payload.monthly_spend, payload.support_tickets_30d]], dtype=np.float32)
    raw = request.app.state.session.run(None, {request.app.state.input_name: features})[0]
    score = float(np.clip(raw.ravel()[0], 0.0, 1.0))
    return PredictResponse(
        request_id=str(uuid.uuid4()),
        score=score,
        model_version=MODEL_VERSION,
        schema_version=SCHEMA_VERSION,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
```

### Worker Sizing & Hardened Launch Command

```bash
# Example: 8 GiB container, 1.5 GiB deserialized model per worker, 1.5 GiB OS/runtime headroom
# Safe workers = floor((8.0 - 1.5) / (1.5 * 1.35)) = floor(6.5 / 2.025) = 3 workers (never blindly 2*CPU+1!)
# Never use --preload if model/runtime allocates CUDA contexts or unsafe fork locks before fork().
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ORT_INTRA_THREADS=2 \
gunicorn app.main:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers 3 --timeout 30 --graceful-timeout 30 --keep-alive 5 --bind 0.0.0.0:8080
```

## Validation & Quality Assurance

Run these five verification gates before promoting any model service:

1. **Training-Serving Parity Test:** Score a fixed golden dataset (`N >= 100` rows) through the training pipeline and the serialized serving artifact/endpoint; assert `max(|p_train - p_serve|) <= 1e-5` (or documented tolerance for INT8 quantization).
2. **Contract & Negative Tests (`pytest` + `TestClient`):** Verify `/health/live` (`200`), `/health/ready` (`503` before load, `200` after `lifespan`), valid predictions with `model_version` echo, and `422` rejection on extra fields, NaNs, out-of-range values, and missing required fields.
3. **Container Security & Probe Verification:** Confirm `docker run --rm <image> id` prints a non-root UID, image size is slim (no build toolchain), and `HEALTHCHECK` reaches `healthy`.
4. **Load & Memory Soak Test:** Replay realistic concurrency (`locust`, `wrk`, or `hey`) inside the target cgroup RAM/CPU limit; verify p95/p99 latency stays within SLA and RSS memory plateaus without leaks or OOMKills (exit 137).
5. **Rollback Drill:** Verify that switching traffic or redeploying the pinned `N-1` image tag/model digest restores service in under the recovery objective without schema breakage.

## Failure Modes & Troubleshooting

- **Event-Loop Starvation (p99 spikes under concurrency):** Caused by running CPU/GPU inference synchronously inside `async def`. Fix by declaring synchronous `def predict(...)` (runs in threadpool), offloading to `run_in_threadpool`, or using dedicated multi-process workers.
- **Container OOMKill (Exit 137):** Caused by using web-server defaults (`2*CPU + 1` workers) without multiplying by per-worker model RAM (e.g., 8 workers × 1.5 GB = 12 GB in an 8 GB container). Fix by sizing workers from measured RSS per worker + 30–40% headroom, or using ONNX/quantization/shared model server.
- **Training-Serving Skew:** Caused by re-implementing preprocessing differently in serving code or changing category mappings/imputers independently. Fix by bundling preprocessing inside the serialized pipeline/ONNX graph and enforcing coupled `model_version` + `feature_schema_version`.
- **False "Concept Drift" Alerts:** Caused by an upstream ETL bug injecting nulls, unit flips (dollars vs. cents), or timezone shifts. Always inspect **data quality & schema drift first** before retraining.
- **Premature Concept-Drift Alarms (Label Maturity Lag):** Evaluating 30-day default or churn accuracy on predictions made 3 days ago artificially biases positives downward. Filter evaluation cohorts to predictions older than the full label maturity window.
- **Cold-Start 500s During Rollout:** Traffic routed before model weights finish loading. Separate `/health/live` (process alive) from `/health/ready` (model loaded + warm-up passed) and configure Kubernetes/orchestrator readiness probes accordingly.

## Performance & Resource Optimization

- **Eliminate Thread Contention:** Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `ORT_INTRA_THREADS` so `workers × threads_per_worker <= container_vcpus`; default multi-threading across multiple Gunicorn workers causes severe context-switch thrashing.
- **Optimize Runtime Before Scaling Out:** Export PyTorch/tree models to ONNX Runtime (`GraphOptimizationLevel.ORT_ENABLE_ALL`), wrap PyTorch inference in `with torch.inference_mode():`, and cast inputs to `float32` once outside loops.
- **Right-Size Batching:** For batch scoring, vectorize in chunks (10k–100k rows) with Parquet I/O; for high-RPS GPU online inference, prefer micro-batching (Triton/TorchServe/queue batcher) rather than naive single-item requests.
- **Keep Startup Fast:** Bake small-to-medium versioned artifacts into immutable layers or local NVMe cache rather than downloading gigabytes from object storage on every autoscaled pod start.

## Security, Privacy & Responsible Engineering

- **Safe Deserialization Only:** Never load untrusted `pickle`, `joblib`, or `torch.load(..., weights_only=False)` artifacts—unpickling executes arbitrary code. Prefer `safetensors`, `ONNX`, or `skops.io` with explicit `get_untrusted_types` review, and verify SHA-256 checksums before load.
- **Least-Privilege Containers & Strict Inputs:** Run as a non-root UID, pin base image tags/digests, cap request body sizes, enforce `extra="forbid"` and numeric bounds in Pydantic v2, and never return stack traces or internal file paths in HTTP 500 responses.
- **Privacy-Safe Telemetry:** Never log raw PII (names, emails, SSNs, tokens, raw free-text containing sensitive data) in prediction logs or drift stores; log pseudonymous request IDs, hashed entity keys, binned/aggregated feature summaries, and prediction scores.
- **Subgroup Degradation & Safe Fallback:** Track drift and calibration across critical user/geographic subgroups where permitted, and define a deterministic fallback (e.g., cached rule/heuristic baseline or `N-1` champion) if the model fails readiness or triggers a circuit breaker.

## Output Expectations

When delivering a serving or monitoring solution, include:
1. **Architecture Justification:** Explicit pass through the batch-vs-online-vs-async-vs-edge gate with latency, staleness, and cost rationale.
2. **Versioned Serving & Container Artifacts:** Runnable FastAPI `lifespan` + Pydantic v2 code (or batch job), safe serialization format, coupled model+schema versioning, worker RAM math, and hardened Dockerfile.
3. **Monitoring & Rollout Plan:** Four-layer alert thresholds (system, schema quality, PSI/KS/Wasserstein drift, matured-label concept drift), shadow/canary promotion gates, and concrete `N-1` rollback procedure.
4. **Verification Evidence:** Exact test commands (`pytest`, parity check, container non-root/health check, load test) and observed results—or explicit statement of what was not executed in the current environment.

## References

- **Local Deep Reference:** Open [references/serving-architecture-and-drift.md](references/serving-architecture-and-drift.md) when selecting serving patterns, comparing serialization formats, calculating Gunicorn/Uvicorn worker RAM budgets, choosing PSI/KS/Wasserstein drift thresholds, or drafting a canary/rollback runbook.
- **Local Worked Example:** Open [examples/fastapi-docker-serving.md](examples/fastapi-docker-serving.md) when implementing or reviewing an end-to-end FastAPI 0.115+ + Pydantic v2 + ONNX/skops Docker serving stack with health checks, structured logging, PSI drift checking, and `pytest` tests.
- **Official Documentation:**
  - FastAPI Lifespan & Concurrency: https://fastapi.tiangolo.com/advanced/events/
  - Pydantic v2 Validation: https://docs.pydantic.dev/latest/
  - ONNX Runtime Execution & Threading: https://onnxruntime.ai/docs/
  - Safe Serialization (`safetensors` / `skops`): https://huggingface.co/docs/safetensors/ and https://skops.readthedocs.io/en/stable/persistence.html
  - Docker Multi-Stage & Security Best Practices: https://docs.docker.com/build/building/best-practices/
