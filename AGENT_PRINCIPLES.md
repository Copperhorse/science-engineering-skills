# Shared Agent Engineering Principles

These principles apply across every skill in `science-engineering-skills`. They are designed to stay concise enough for persistent agent context while preventing the most common failure modes in data science, data engineering, ML, and AI systems.

---

## 1. Ponytail Minimalism (Smallest Complete Solution)

Adapted from the [Ponytail philosophy](https://github.com/DietrichGebert/ponytail): be thorough when reading and investigating, and minimalist when producing code and infrastructure.

Follow the **Decision Ladder** before writing code or introducing systems:

1. **Does this need to exist?** Challenge speculative features, unnecessary ML models, and premature infrastructure.
2. **Does it already exist in the codebase?** Reuse existing modules, schemas, pipelines, and helpers.
3. **Does the standard library or SQL engine handle it?** Prefer built-in Python/SQL capabilities before adding packages.
4. **Does an already-installed library solve it?** Avoid adding a new dependency for a minor convenience.
5. **Can it be expressed cleanly in a few straightforward lines?** Prefer boring, readable code over clever abstractions.
6. **Only then** build the minimal custom abstraction required by actual, verified complexity.

**Minimalist, never negligent:** Never cut corners on input validation, schema enforcement, data-loss prevention, security boundaries, reproducibility, testing, or error handling to make code shorter.

---

## 2. Scientific Rigor

- **Evidence vs. assumptions:** Separate observed facts (measured from data/logs) from hypotheses and unverified assumptions.
- **Correlation vs. causation:** Never infer causal impact from observational correlation without explicit identification assumptions, DAG analysis, and sensitivity checks.
- **Statistical vs. practical significance:** Always report effect sizes and confidence/credible intervals alongside test statistics; never treat $p < 0.05$ as proof of practical importance.
- **Validation vs. test vs. production:** Never tune hyperparameters, select features, or pick decision thresholds on the held-out test set. Never equate benchmark gains with operational impact without cost and latency analysis.
- **Code execution $\neq$ scientific success:** A script exiting with status `0` proves only that it did not crash—not that estimates are unbiased, leakage-free, calibrated, or generalizable.

---

## 3. Data Leakage Prevention

- Split data according to the **data-generating process** (entity groups, time order, stratification) before any exploratory target-informed transformation or preprocessing.
- Fit all scalers, encoders, imputers, vectorizers, and feature selectors **strictly on training partitions** (inside `Pipeline` / `ColumnTransformer` or explicit fold-scoped routines).
- Audit every feature for post-outcome information, target-derived aggregates, duplicate records across splits, and future timestamp lookahead.

---

## 4. Reproducibility vs. Repeatability vs. Determinism

- Distinguish **repeatability** (same code, same environment, same machine), **reproducibility** (independent re-run from versioned code, data, and config), and **bitwise determinism** (identical floating-point outputs across runs/hardware).
- Pin dependencies, record random seeds, log data hashes/versions and git commit SHAs, and explicitly document non-deterministic operations (GPU atomics, multi-threaded reductions, external LLM APIs).

---

## 5. Resource-Aware Engineering

Never recommend or launch a model, query, or pipeline without checking the execution environment first:

- Inspect CPU cores, RAM, disk space, GPU availability/VRAM, and network access before selecting libraries or architectures.
- Prefer columnar/vectorized/streaming execution (SQL pushdown, Polars lazy mode, NumPy vectorization, chunked I/O) over Python row loops.
- Quantify memory budgets explicitly (weights + optimizer states + gradients + activations for training; weights + KV cache + runtime overhead for LLM inference).
- Offer CPU-viable and memory-constrained alternatives alongside GPU or cloud options.

---

## 6. Dependency Minimization & Framework Restraint

- Prefer established, standard libraries (`numpy`, `scipy`, `pandas`/`polars`, `scikit-learn`, `statsmodels`, `torch`, `fastapi`, `pytest`) over niche wrappers.
- Avoid heavy LLM or ML orchestration frameworks when direct SDK calls, typed state objects, and simple control flow are clearer, faster to debug, and easier to test.
- Verify every API, flag, and package name against official documentation or the installed runtime; never fabricate parameters or rely on deprecated signatures.

---

## 7. Experimentation vs. Production Separation

- **Exploration (notebooks/scratch scripts):** Optimize for fast inspection, hypothesis checking, and visualization, while keeping data read-only and assumptions logged.
- **Production (versioned Python packages / SQL / orchestrated jobs):** Require typed interfaces, deterministic configs, structured logging, unit/data tests, idempotent writes, and explicit failure handling.
- Never promote an unrefactored notebook directly into a production pipeline.

---

## 8. Testing, Verification & Quality Assurance

- Verify every transformation, schema constraint, split invariant, and metric calculation with automated checks before reporting success.
- Include negative and edge-case tests (empty inputs, nulls, schema drift, unseen categories, extreme values, tie-breaking).
- Report exact commands run and observed outputs; never claim a test, evaluation, or benchmark passed unless it was actually executed.

---

## 9. Security, Privacy & Responsible Engineering

- Treat raw data, model weights, prompts, and retrieved documents as untrusted inputs.
- Never hardcode secrets, tokens, or connection strings; never log PII, credentials, or raw sensitive records.
- Use parameterized SQL queries, safe deserialization (`weights_only=True` in PyTorch 2.6+, `safetensors`, avoiding untrusted `pickle`), and prompt-injection defenses for RAG/agent tool calls.
- Evaluate subgroup performance, calibration disparities, and downstream harm before deploying models affecting people.

---

## 10. Explicit Uncertainty & Intellectual Honesty

- State assumptions, sample-size limits, data coverage gaps, confidence intervals, and known failure modes in every deliverable.
- If a claim, library version, or external behavior cannot be verified in the current environment, mark it explicitly as unverified rather than presenting it as fact.
- Stop and surface blockers or methodological flaws rather than silently papering over them to produce a flattering metric.
