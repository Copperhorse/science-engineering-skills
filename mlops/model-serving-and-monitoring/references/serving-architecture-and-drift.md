# Model Serving Architecture, Worker Sizing, Drift Metrics & Rollout Runbook

Deep technical reference for `model-serving-and-monitoring`. Open this file when deciding between serving patterns, choosing serialization formats, sizing Gunicorn/Uvicorn workers, tuning drift thresholds under delayed labels, or writing canary/rollback procedures.

---

## 1. Serving Architecture Decision Matrix (Ponytail + Latency/Cost)

Default to the **simplest architecture that satisfies the business staleness and feature-freshness constraint**:

| Criterion | Batch Inference (Default) | Online Sync REST API | Async Queue / Worker | Embedded / Edge Runtime |
|---|---|---|---|---|
| **Latency SLA** | Minutes to 24 h freshness (lookup <10 ms from DB/cache) | 20–500 ms end-to-end | Seconds to minutes (non-blocking `202 Accepted`) | <1–15 ms local in-process |
| **Feature Availability** | All features known in warehouse/lake prior to scoring | Request-time features (live payload, real-time session) | Request-time heavy inputs (PDFs, images, audio, long prompts) | Local device/app state; network may be absent |
| **Cost Profile** | Lowest (ephemeral burst compute; zero idle cost) | Moderate–High (24/7 redundant pods, LB, monitoring) | Moderate (autoscale workers to queue depth; scale-to-zero possible) | Zero central inference compute; client pays CPU/RAM |
| **Failure Mode** | Stale table if scheduled run fails (graceful degradation using yesterday's scores) | Outage impacts live user path immediately unless fallback exists | Queue backlog grows; callers poll or wait for webhook | Harder to patch bad models across distributed clients |
| **Throughput Strategy** | Vectorized chunk scoring (10k–100k rows/chunk) | Horizontal replicas + thread-tuned workers | Competing consumers + DLQ + idempotent job keys | Quantized INT8/FP16 ONNX / TFLite / CoreML |
| **Typical Use Cases** | Churn scoring, LTV, nightly recommendations, marketing propensity | Checkout fraud, search ranking, dynamic pricing, real-time risk | Document OCR/extraction, video analysis, multi-step LLM jobs | On-device wake-word, mobile OCR, ultra-low-latency ad/telemetry filtering |

### Fast Batch-vs-Online Heuristic
Choose **Batch** if all three hold:
1. Entity universe is enumerable ahead of time (e.g., active customers, SKUs, accounts).
2. Predictions remain actionable if refreshed every $T$ minutes/hours.
3. No strictly live payload feature (unseen prior to the HTTP request) drives a meaningful business gain.

If an online endpoint is still requested for a batch-eligible problem, verify whether serving **precomputed batch scores behind a thin read-only cache/API** meets the SLA at a fraction of the cost and operational risk.

---

## 2. Safe Model Serialization & Artifact Versioning

Never deserialize untrusted `pickle`, `cloudpickle`, `dill`, or `torch.load(..., weights_only=False)` files—Python's pickle VM executes arbitrary `__reduce__` callables on load.

| Format | Primary Ecosystem | Arbitrary Code Risk | Cross-Language / Runtime | Notes & Production Guidance |
|---|---|---|---|---|
| **ONNX (`.onnx`)** | PyTorch, scikit-learn (`skl2onnx`), XGBoost/LightGBM (`onnxmltools`) | Very Low (static operator graph) | Excellent (Python, C++, Rust, JS, mobile) | Strong default for CPU online/edge serving; graph fusion often yields 2–5x CPU speedup over raw Python. Verify numeric parity after export. |
| **`safetensors`** | PyTorch / Hugging Face / JAX weights | None (pure tensor bytes + JSON header) | Good (Python, Rust, C++) | Zero-copy mmap loading, fast startup, no code execution. Pair with pinned architecture code and config JSON. |
| **`skops.io`** | scikit-learn estimators & `Pipeline` | Controlled (explicit type allowlist) | Python / scikit-learn | Drop-in safer replacement for `joblib`/`pickle` when ONNX conversion is unsupported; always audit `get_untrusted_types(file=...)` before `load(..., trusted=...)`. |
| **Native Booster JSON / UBJSON** | XGBoost (`.ubj`/`.json`), LightGBM (`.txt`), CatBoost (`.cbm`) | Very Low (declarative tree representation) | Good | Prefer `.ubj` (Universal Binary JSON) for XGBoost over pickled wrappers; fast, compact, version-portable. |
| **`torch.save` / `torch.load`** | PyTorch checkpoints | Safe **only** with `weights_only=True` (default in PyTorch 2.6+) | PyTorch only | Save `state_dict()` rather than full pickled model objects; pin PyTorch version. |
| **`pickle` / `joblib`** | Legacy Python | **High (arbitrary code execution)** | Python + exact package versions | Avoid in production serving. If legacy migration is unavoidable, restrict to signed internal artifacts verified by SHA-256 in isolated build pipelines. |

### Coupled Artifact Manifest (Anti-Skew Contract)
Store an immutable `manifest.json` alongside every model artifact and verify it at startup:

```json
{
  "model_name": "churn-propensity",
  "model_version": "1.4.2",
  "feature_schema_version": "v3",
  "artifact_file": "churn_v1_4_2.onnx",
  "artifact_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "training_git_sha": "a1b2c3d",
  "features": [
    {"name": "tenure_months", "dtype": "int32", "min": 0, "max": 600},
    {"name": "monthly_spend", "dtype": "float32", "min": 0.0, "max": 1000000.0},
    {"name": "support_tickets_30d", "dtype": "int32", "min": 0, "max": 500}
  ],
  "calibration_threshold": 0.62
}
```

Bump `model_version` on every retrain and `feature_schema_version` on any feature rename, unit change, encoding change, or semantic shift. Echo both in every prediction response and telemetry log.

---

## 3. FastAPI Concurrency Rules & Worker RAM Sizing

### FastAPI Sync (`def`) vs. Async (`async def`) Decision Rules

| Endpoint Workload | Route Declaration | Runtime Behavior | Verdict |
|---|---|---|---|
| CPU-bound ML inference (`onnxruntime`, `sklearn`, `xgboost`, NumPy) | `def predict(...)` | Runs in AnyIO/Starlette worker threadpool (default 40 threads); event loop stays responsive for `/health/*` and I/O | **Correct** (assuming native C/C++/Rust libs release the GIL; pair with multi-process Gunicorn workers for full CPU parallelism) |
| CPU-bound ML inference | `async def predict(...)` (calling model directly) | **Blocks the single asyncio event loop**; freezes health probes, keepalives, and all concurrent requests | **BUG — Never do this** |
| Async network I/O (feature store fetch via `httpx.AsyncClient` / `redis.asyncio`) + CPU inference | `async def predict(...)` calling `await fetch_features()` then `await run_in_threadpool(run_model, x)` | Non-blocking I/O followed by threadpool offload for compute | **Correct** |
| Pure async proxy to external GPU model server (Triton / vLLM / llama-server) | `async def predict(...)` with shared `httpx.AsyncClient` in `lifespan` | High concurrency, low memory per worker | **Correct** |

### Worker Count & Container Memory Math

Never apply generic web-app formulas like `workers = 2 * vCPU + 1` to ML services. Each Gunicorn/Uvicorn worker process loads its **own** copy of the Python runtime, C++ libraries, and model weights into RAM (copy-on-write via `--preload` degrades rapidly under Python refcounting and breaks CUDA/OpenMP/ONNX thread pools across `fork()`).

**Formula:**
$$
W_{\text{ram}} = \left\lfloor \frac{M_{\text{container}} - M_{\text{os\_headroom}}}{M_{\text{worker\_rss}} \times F_{\text{safety}}} \right\rfloor
$$

Where:
- $M_{\text{container}}$: cgroup memory limit (e.g., `8.0 GiB`).
- $M_{\text{os\_headroom}}$: Gunicorn master + OS page cache / sidecar margin (`0.8–1.5 GiB`, or ~15–20% of container RAM).
- $M_{\text{worker\_rss}}$: **Measured** steady-state RSS of one warmed-up worker under peak batch payload (Python + libs + deserialized model + per-request buffers). Note: a 1.0 GB disk model frequently occupies 1.5–2.2 GB RSS.
- $F_{\text{safety}}$: Peak spike/fragmentation multiplier (`1.25–1.40`).

**Worked Sizing Example (1.5 GB model RSS on an 8 GB container, 4 vCPU):**
- Available RAM after 1.5 GB master/OS headroom: `8.0 - 1.5 = 6.5 GB`.
- Safe budget per worker (`F_safety = 1.35`): `1.5 * 1.35 = 2.025 GB`.
- $W_{\text{ram}} = \lfloor 6.5 / 2.025 \rfloor = 3$ workers (or `2` workers if peak batch allocations spike >2.5 GB/worker).
- CPU thread cap per worker: $\text{threads\_per\_worker} = \max(1, \lfloor \text{vCPU} / W \rfloor) = \lfloor 4 / 3 \rfloor = 1$ (set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `ORT_INTRA_THREADS=1`).
- Contrast with naive `2 * 4 + 1 = 9` workers: `9 × 1.5 GB = 13.5 GB` -> immediate Linux OOMKill (exit code `137`) at startup or first burst!

---

## 4. Four-Layer Production Monitoring & Drift Taxonomy

Always triage alerts **from Layer 1 -> Layer 4** so engineering bugs are never misdiagnosed as statistical model decay.

| Layer | What It Measures | Key Signals / Metrics | First Action on Alert |
|---|---|---|---|
| **1. System / Operational** | Service availability & resource health | p50/p95/p99 latency, RPS, 4xx/5xx error rate, CPU throttling, RSS/VRAM %, restart/OOMKill count | Roll back / scale / fix infra or event-loop blocking |
| **2. Data Quality & Schema Drift** | Structural integrity of incoming features | Null/NaN rate spike, out-of-range values, unseen categorical levels, payload parse failures (`422`), feature staleness | Fix upstream pipeline/feature store; **do NOT retrain on broken inputs** |
| **3. Covariate & Prediction Drift** | Shift in $P(X)$ or $P(\hat{Y})$ vs. reference window | PSI, KS statistic, Wasserstein distance, Jensen-Shannon divergence (per key feature + output score) | Inspect top shifted features & segments; evaluate if retraining or recalibration is needed |
| **4. Concept Drift** | Shift in $P(Y \mid X)$ once ground truth arrives | Online AUC/PR-AUC, Brier score/ECE, MAE/RMSE, precision@k, business KPI, subgroup error gaps | Retrain/re-engineer features/re-optimize thresholds on fresh matured labels |

### Statistical Drift Metrics & Practical Thresholds

| Metric | Feature Type | Formula / Definition | Reference Thresholds | Caveats |
|---|---|---|---|---|
| **PSI** (Population Stability Index) | Continuous (binned on reference quantiles) or Categorical | $\text{PSI} = \sum_{i=1}^{B} (q_i - p_i)\ln\left(\frac{q_i}{p_i}\right)$ with smoothing $\epsilon = 10^{-6}$ | `< 0.10` stable; `0.10–0.25` moderate shift (investigate); `> 0.25` significant drift (alert) | Sensitive to binning choice (fix reference quantile edges, typically 10 bins); requires $N \ge 500$ per window to avoid sampling noise |
| **KS Statistic** (2-sample Kolmogorov-Smirnov) | Continuous 1D | $D = \sup_x \|F_{\text{ref}}(x) - F_{\text{cur}}(x)\|$ | Effect-size threshold `D > 0.10–0.15` (never rely on $p < 0.05$ alone!) | At $N = 100{,}000$, trivial shifts produce $p < 10^{-10}$; always gate alerts on **effect size $D$**, not p-value alone |
| **Wasserstein (Earth Mover's) Distance** | Continuous 1D | $W_1(P, Q) = \int_{-\infty}^{\infty} \|F_P(x) - F_Q(x)\|\,dx$ | Normalize by reference IQR or std: `W1 / std_ref > 0.20` (warn), `> 0.35` (alert) | Unbounded and unit-dependent; normalize before comparing across features |
| **Jensen-Shannon Divergence** | Categorical or binned discrete | $\text{JSD}(P \| Q) = \frac{1}{2}D_{KL}(P\|M) + \frac{1}{2}D_{KL}(Q\|M)$, $M=\frac{P+Q}{2}$ (base 2) | Bounded `[0, 1]`; `> 0.05` watch, `> 0.10` alert | Symmetric and finite even when a category drops to 0; pair with explicit "unseen category rate" check |

### Delayed Labels & Maturity Lag Pitfalls
In fraud (chargeback lag: 30–90 days), credit default (30–180 days), churn (30 days), and long-cycle conversions:
- **Never compute accuracy/AUC on immature predictions**—unmatured rows look like negatives (`y = 0`), causing fake precision collapse and false concept-drift alerts.
- **Right-censor evaluation windows:** Only score predictions made before `now() - maturity_horizon`, or track fixed cohort horizons (e.g., 7-day early-proxy chargeback rate + 60-day mature label rate).
- **Bridge the lag with Layer 2 + Layer 3 + proxy KPIs:** Monitor input quality, score distribution PSI, calibration on matured cohorts, and short-horizon business proxies (e.g., manual review escalation rate, click/cancel rate).

---

## 5. Safe Rollout & Automated Rollback Runbook

### Staged Promotion Gates

| Stage | Traffic Allocation | Duration / Sample Gate | Exit / Promotion Criteria |
|---|---|---|---|
| **1. Shadow (Dark Launch)** | 100% mirrored async (live responses still served by `N-1`) | 24–72 h or $\ge 10{,}000$ requests | Zero 5xx/OOMs; p99 latency within SLA; output score distribution matches offline expectations; parity on schema handling |
| **2. Canary (Small Slice)** | 1% -> 5% -> 25% of live traffic (sticky by entity/user ID if stateful) | 2–24 h per step | Error rate $\le$ baseline + 0.1%; p99 latency $\le$ SLA; no `422`/null surge; proxy KPI non-inferior |
| **3. Full Promotion** | 100% live traffic | Continuous | Keep `N-1` image tag, artifact digest, and config warm/pinned for instant rollback |

### Automated Rollback Triggers (Circuit Breakers)
Trigger immediate automated rollback to `N-1` if **any** sustained (e.g., 3–5 consecutive 1-minute windows) condition fires:
1. HTTP 5xx error rate exceeds threshold (e.g., `> 0.5%` or `> 2x` baseline).
2. p99 inference latency exceeds SLA budget (e.g., `> 250 ms` for a `100 ms` target) or readiness probe flaps.
3. Container restarts / OOMKills (`exit 137`) occur on canary pods.
4. Prediction score distribution collapses (e.g., `> 95%` constant outputs, NaN scores, or score PSI `> 0.30` relative to shadow baseline without corresponding input shift).
5. Downstream guardrail metric breaches safety floor (e.g., approval rate drops `> 20%` unexpectedly).

### Rollback Hygiene Checklist
- Never overwrite mutable tags like `:latest` or `s3://models/prod/model.onnx` in place.
- Keep `N-1` container image digest and model artifact pinned in deployment config so rollback is a single config/traffic switch (`kubectl rollout undo` / load-balancer weight shift `canary=0%`) completing in <60 seconds.
- Verify backward compatibility of downstream consumers whenever `feature_schema_version` or response payloads evolve (additive fields first, deprecate old fields only after consumers migrate).
