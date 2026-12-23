# Worked Example: Controlled Retrieval Ablation (BM25 vs. Dense vs. RRF vs. Cross-Encoder)

This executable walkthrough demonstrates how to evaluate retrieval strictly independently from LLM generation across four configurations—**BM25-only**, **Dense bi-encoder**, **Hybrid+RRF ($k=60$)**, and **Hybrid+RRF+CrossEncoder**—on the exact same frozen 36-query benchmark (30 graded multi-evidence answerable queries + 6 unanswerable queries) using [../scripts/eval_retrieval.py](../scripts/eval_retrieval.py).

---

## 1. Reproducible Benchmark Setup (30 Graded Answerable + 6 Unanswerable Queries)

Each answerable query requires **two** pieces of evidence (`rel=2` exact primary runbook procedure + `rel=1` supporting configuration snippet), while 6 out-of-scope queries have no relevant passages (`doc_id: null, relevance: 0`). Two hard queries (`q29`, `q30`) intentionally represent a **Stage-1 corpus/terminology miss** to illustrate that rerankers cannot recover candidates absent from Stage 1.

Run this self-contained script from the skill root directory to generate the fixture JSONL files in `/tmp/ret_ablation`:

```python
# save as /tmp/make_ablation_fixture.py and run: python3 /tmp/make_ablation_fixture.py
from __future__ import annotations

import json
import random
from pathlib import Path

out_dir = Path("/tmp/ret_ablation")
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(2026)

qrels_rows, bm25_rows, dense_rows, ce_rows = [], [], [], []
lex_noise = [f"doc_lex_noise_{i:03d}" for i in range(1, 60)]
sem_noise = [f"doc_sem_noise_{i:03d}" for i in range(1, 60)]

for q_idx in range(1, 31):
    qid = f"q{q_idx:02d}"
    primary = f"doc_{q_idx:02d}_exact"      # rel=2 (direct answer)
    support = f"doc_{q_idx:02d}_support"    # rel=1 (supporting context)
    qrels_rows.append({"query_id": qid, "doc_id": primary, "relevance": 2})
    qrels_rows.append({"query_id": qid, "doc_id": support, "relevance": 1})

    ln = rng.sample(lex_noise, 12)
    sn = rng.sample(sem_noise, 12)

    if q_idx <= 10:      # Exact error-code queries: BM25 strong, Dense misses exact code
        bm25_order = [primary, ln[0], support] + ln[1:9]
        dense_order = [sn[0], sn[1], support, sn[2], sn[3]] + sn[4:10]
    elif q_idx <= 20:    # Conceptual paraphrases: Dense strong, BM25 misses primary
        bm25_order = [ln[0], ln[1], ln[2], support] + ln[3:10]
        dense_order = [sn[0], support, sn[1], primary] + sn[2:9]
    elif q_idx <= 28:    # Shared queries: both find evidence, buried behind distractors
        bm25_order = [ln[0], ln[1], support, ln[2], ln[3], primary] + ln[4:9]
        dense_order = [sn[0], sn[1], primary, sn[2], support] + sn[3:9]
    else:                # Stage-1 recall ceiling (q29, q30 miss primary in both indices)
        bm25_order = [ln[0], support] + ln[1:10]
        dense_order = [sn[0], sn[1], support] + sn[2:10]

    b_lat = round(rng.uniform(7.5, 14.5), 2)
    for r, d in enumerate(bm25_order, start=1):
        row = {"query_id": qid, "doc_id": d, "rank": r, "score": round(24.0 - 1.3 * r + rng.uniform(-0.2, 0.2), 4)}
        if r == 1:
            row["latency_ms"] = b_lat
        bm25_rows.append(row)

    d_lat = round(rng.uniform(16.0, 29.0), 2)
    for r, d in enumerate(dense_order, start=1):
        row = {"query_id": qid, "doc_id": d, "rank": r, "score": round(0.89 - 0.021 * r + rng.uniform(-0.004, 0.004), 4)}
        if r == 1:
            row["latency_ms"] = d_lat
        dense_rows.append(row)

    # Stage-2 Cross-Encoder reranks Stage-1 union only (cannot recover Stage-1 misses)
    stage1_union = list(dict.fromkeys(bm25_order + dense_order))
    scored_ce = []
    for d in stage1_union:
        if d == primary:
            logit = rng.uniform(3.0, 6.2) if q_idx not in (14, 23) else rng.uniform(0.3, 1.1)
        elif d == support:
            logit = rng.uniform(1.0, 2.5)
        else:
            logit = rng.uniform(-4.5, -0.3)
        scored_ce.append((d, round(logit, 4)))
    scored_ce.sort(key=lambda x: -x[1])
    ce_lat = round(max(b_lat, d_lat) + rng.uniform(38.0, 68.0), 2)
    for r, (d, sc) in enumerate(scored_ce[:10], start=1):
        row = {"query_id": qid, "doc_id": d, "rank": r, "score": sc}
        if r == 1:
            row["latency_ms"] = ce_lat
        ce_rows.append(row)

for u_idx in range(1, 7):
    qid = f"q_unans_{u_idx:02d}"
    qrels_rows.append({"query_id": qid, "doc_id": None, "relevance": 0})
    ln = rng.sample(lex_noise, 10)
    sn = rng.sample(sem_noise, 10)
    b_lat = round(rng.uniform(7.5, 14.5), 2)
    d_lat = round(rng.uniform(16.0, 29.0), 2)
    ce_lat = round(max(b_lat, d_lat) + rng.uniform(38.0, 68.0), 2)
    for r in range(1, 11):
        br = {"query_id": qid, "doc_id": ln[r - 1], "rank": r, "score": round(11.0 - 0.8 * r, 4)}
        dr = {"query_id": qid, "doc_id": sn[r - 1], "rank": r, "score": round(0.70 - 0.015 * r, 4)}
        cr = {"query_id": qid, "doc_id": ln[r - 1], "rank": r, "score": round(rng.uniform(-5.2, -0.8) - 0.1 * r, 4)}
        if r == 1:
            br["latency_ms"], dr["latency_ms"], cr["latency_ms"] = b_lat, d_lat, ce_lat
        bm25_rows.append(br)
        dense_rows.append(dr)
        ce_rows.append(cr)

for fname, rows in [
    ("qrels.jsonl", qrels_rows),
    ("bm25.jsonl", bm25_rows),
    ("dense.jsonl", dense_rows),
    ("rrf_ce.jsonl", ce_rows),
]:
    (out_dir / fname).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
```

---

## 2. Production Cross-Encoder Reranking Step (`sentence-transformers` 3.x)

In a real pipeline, replace the simulated `rrf_ce.jsonl` step with batched `CrossEncoder` scoring over the top-$N$ RRF candidates (typically $N=50$):

```python
import time
import torch
from sentence_transformers import CrossEncoder

# Verify installed version first: python3 -c "import sentence_transformers; print(sentence_transformers.__version__)"
device = "cuda" if torch.cuda.is_available() else "cpu"
reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",  # Supports up to 8192 tokens; use ms-marco-MiniLM-L-6-v2 for fast <=512-tok CPU
    device=device,
    max_length=512,
)

def rerank_candidates(
    query: str,
    candidates: list[tuple[str, str]],  # [(doc_id, chunk_text), ...] from RRF top-50
    top_k: int = 5,
    batch_size: int = 32,
    score_threshold: float | None = None,
) -> tuple[list[dict[str, object]], float]:
    t0 = time.perf_counter()
    pairs = [(query, text) for _, text in candidates]
    with torch.inference_mode():
        scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ranked = sorted(
        zip((doc_id for doc_id, _ in candidates), (float(s) for s in scores)),
        key=lambda x: (-x[1], x[0]),
    )
    if score_threshold is not None:
        ranked = [(did, sc) for did, sc in ranked if sc >= score_threshold]
    out = [{"doc_id": did, "rank": i, "score": round(sc, 6)} for i, (did, sc) in enumerate(ranked[:top_k], start=1)]
    return out, elapsed_ms
```

---

## 3. Running RRF Fusion, Evaluation & Paired Bootstrap via CLI

Execute the ablation commands directly from the skill directory:

```bash
# 1. Rank-based fusion (no score normalization needed between BM25 and cosine)
python3 scripts/eval_retrieval.py fuse \
  --runs /tmp/ret_ablation/bm25.jsonl /tmp/ret_ablation/dense.jsonl \
  --k 60 --top-n 50 \
  --output /tmp/ret_ablation/rrf.jsonl

# 2. Evaluate all 4 retrieval systems on the exact same frozen benchmark
python3 scripts/eval_retrieval.py evaluate \
  --qrels /tmp/ret_ablation/qrels.jsonl \
  --runs /tmp/ret_ablation/bm25.jsonl /tmp/ret_ablation/dense.jsonl \
         /tmp/ret_ablation/rrf.jsonl /tmp/ret_ablation/rrf_ce.jsonl \
  --ks 1,5,10

# 3. Verify calibrated abstention on the 6 unanswerable queries (logit threshold >= 0.0)
python3 scripts/eval_retrieval.py evaluate \
  --qrels /tmp/ret_ablation/qrels.jsonl \
  --runs /tmp/ret_ablation/rrf_ce.jsonl \
  --ks 1,5,10 --score-threshold 0.0

# 4. Paired bootstrap significance: Hybrid+RRF vs Dense, and CrossEncoder vs Hybrid+RRF
python3 scripts/eval_retrieval.py compare \
  --qrels /tmp/ret_ablation/qrels.jsonl \
  --baseline /tmp/ret_ablation/dense.jsonl \
  --candidate /tmp/ret_ablation/rrf.jsonl \
  --metrics recall@10,ndcg@5,mrr@10,hit@5 --resamples 5000 --seed 42

python3 scripts/eval_retrieval.py compare \
  --qrels /tmp/ret_ablation/qrels.jsonl \
  --baseline /tmp/ret_ablation/rrf.jsonl \
  --candidate /tmp/ret_ablation/rrf_ce.jsonl \
  --metrics recall@10,ndcg@5,mrr@10,hit@5 --resamples 5000 --seed 42
```

---

## 4. Observed Ablation Results & Interpretation

### Summary Table (Verified Run Output)
| System | Recall@5 | Recall@10 | Hit@5 | MRR@10 | NDCG@5 | Unans. False Return | p50 Latency | p95 Latency |
|---|---|---|---|---|---|---|---|---|
| `bm25.jsonl` | 0.6667 | 0.8000 | 1.0000 | 0.5389 | 0.4092 | 1.0000 (6/6) | 10.52 ms | 13.95 ms |
| `dense.jsonl` | 0.8000 | 0.8000 | 1.0000 | 0.3889 | 0.3702 | 1.0000 (6/6) | 23.78 ms | 28.59 ms |
| `rrf.jsonl` ($k=60$) | 0.8000 | **0.9667** | 1.0000 | 1.0000 | 0.5882 | 1.0000 (6/6) | 23.78 ms | 28.59 ms |
| `rrf_ce.jsonl` (unfiltered) | **0.9667** | **0.9667** | 1.0000 | 1.0000 | **0.9381** | 1.0000 (6/6) | 79.91 ms | 92.13 ms |
| `rrf_ce.jsonl` (`score >= 0.0`) | **0.9667** | **0.9667** | 1.0000 | 1.0000 | **0.9381** | **0.0000 (0/6)** | 79.91 ms | 92.13 ms |

### Paired Bootstrap Comparisons ($B=5000$, `seed=42`, $n=30$ answerable queries)
- **Hybrid+RRF vs. Dense:**
  - `recall@10`: `+0.1667`, 95% CI `[+0.0833, +0.2500]`, `p = 0.0006` (`10W / 20T / 0L`).
  - `ndcg@5`: `+0.2180`, 95% CI `[+0.0828, +0.3522]`, `p = 0.0030` (`20W / 0T / 10L`).
  - `p95 latency delta`: `+0.00 ms` (when BM25 and dense queries execute in parallel).
- **Hybrid+RRF+CrossEncoder vs. Hybrid+RRF:**
  - `recall@10`: `+0.0000`, 95% CI `[+0.0000, +0.0000]`, `p = 1.0000` (`0W / 30T / 0L`).
  - `ndcg@5`: `+0.3500`, 95% CI `[+0.2592, +0.4474]`, `p = 0.0002` (`27W / 3T / 0L`).
  - `p95 latency delta`: `+63.54 ms` (`28.59 ms -> 92.13 ms`).

### Key Diagnostic Takeaways & Decision
1. **Why `Hit@5` would have misled you:** All four variants scored `Hit@5 = 1.0000` because at least the supporting chunk (`rel=1`) entered top-5, completely hiding missing primary procedures and poor rank ordering.
2. **Stage-1 RRF solves evidence coverage:** Combining BM25 and Dense via rank-based RRF lifted `Recall@10` from `0.8000` to `0.9667` with zero score-normalization hacks and zero parallel latency penalty.
3. **Stage-2 Cross-Encoder solves precision & rank ordering:** Reranking could not raise `Recall@10` above Stage-1's `0.9667` ceiling (the 2 remaining misses on `q29` and `q30` must be handed back to `rag-and-retrieval-engineering` for chunking or query-expansion fixes), **but** it lifted `Recall@5` (`0.8000 -> 0.9667`) and `NDCG@5` (`0.5882 -> 0.9381`), allowing the LLM context window to shrink from 10 chunks to 5 chunks—saving prompt tokens and mitigating "lost in the middle" degradation.
4. **Calibrated abstention eliminates noise on unanswerable queries:** Because unanswerable top-1 Cross-Encoder logits peaked at `-1.87` (`p95`) while relevant chunks scored `> 0.3`, setting a validation-calibrated cutoff at `0.0` achieved `100%` abstention on unanswerable queries without losing answerable recall.
5. **Promotion & Handoff:** Promote `Hybrid+RRF+CrossEncoder` (top-50 -> top-5, threshold `0.0`) because `92.13 ms` p95 is well inside a `200 ms` retrieval SLA. Next, hand off to `llm-evaluation-and-benchmarking` to measure end-to-end grounded faithfulness, citation accuracy, and hallucination rate.
