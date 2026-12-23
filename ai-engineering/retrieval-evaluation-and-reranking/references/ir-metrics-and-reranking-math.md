# IR Metrics, Rank Fusion, and Reranking Architecture Math

Use this reference when designing retrieval benchmarks (qrels), selecting cutoff metrics ($K$), fusing heterogeneous rankers, choosing between bi-encoders, cross-encoders, late-interaction models, and LLM rerankers, or verifying statistical significance in controlled ablations.

---

## 1. Ground-Truth Benchmark (Qrels) Design

A retrieval benchmark consists of a query set $\mathcal{Q}$, a frozen corpus/chunk snapshot $\mathcal{C}$ (identified by immutable `doc_id` or `chunk_id` + content hash), and relevance judgments (**qrels**) $r(q, d) \in \{0, 1, 2, \dots\}$.

### Graded Relevance Scale
| Grade | Label | Meaning for RAG & Search | Counted in Binary Metrics ($\tau=1$) |
|---|---|---|---|
| `0` | Irrelevant | Off-topic, wrong entity/version, or misleading near-duplicate | No |
| `1` | Partially Relevant | Background context, partial evidence, or answers one sub-part of a multi-hop query | Yes (when $\tau=1$) |
| `2` | Highly Relevant | Directly answers the query or provides indispensable primary evidence | Yes (also primary for $\tau=2$) |
| `3` *(optional)* | Canonical / Exact | Authoritative source of truth (e.g., exact policy clause or API spec) | Yes |

### Benchmark Hygiene & Anti-Leakage Rules
- **Source realistic queries:** Sample from anonymized production search logs, support tickets, or domain-expert question banks—covering exact identifiers (error codes, SKUs), conceptual questions, multi-evidence synthesis queries, and temporal/versioned lookups.
- **Include unanswerable / negative queries (10–20%):** Queries with zero relevant documents in $\mathcal{C}$ test whether your retriever and reranker score threshold abstain cleanly instead of injecting misleading noise into the LLM prompt. Keep unanswerable queries **separate** from Recall@K/NDCG@K averages (since $\text{IDCG}=0$ and $|R_q|=0$); evaluate them via **empty retrieval rate**, **false-return rate**, and **top-1 score separation** against answerable queries.
- **Prevent circular synthetic-query leakage:** Generating a question verbatim from chunk $c_i$ using an LLM and evaluating retrieval back to $c_i$ artificially inflates both BM25 (exact lexical overlap) and dense embeddings (same phrasing style). If synthetic bootstrapping is unavoidable on a cold-start corpus:
  1. Generate questions from **multi-paragraph documents** (not individual chunk text) using a distinct prompt/persona.
  2. Paraphrase lexical terminology and inject domain synonyms/acronyms.
  3. Pool top-$K$ candidates from **multiple diverse retrievers** (BM25 + 2 dense models) and have humans adjudicate graded relevance across the pooled candidates (TREC pooling) so unjudged relevant chunks are not falsely treated as `0`.
- **Measure inter-annotator agreement (IAA):** Double-annotate at least 15–20% of query-document pairs. Target Cohen's weighted $\kappa \ge 0.70$ (or Krippendorff's $\alpha \ge 0.70$ for ordinal grades); resolve disagreements by tightening annotation guidelines before scaling.
- **Match evaluation grain to retrieval grain:** If chunks are retrieved (`chunk_id`), map judgments consistently—either judge at chunk grain (re-map when chunking changes!) or judge at document/section grain and deduplicate retrieved chunks to unique `doc_id`s before scoring so changing chunk size remains a fair comparison.

---

## 2. Exact Information Retrieval Metric Formulas

Let $q \in \mathcal{Q}_{\text{ans}}$ be an answerable query with relevance function $r_q(d) \ge 0$, binary threshold $\tau$ (typically $\tau = 1$), relevant set $R_q = \{d \in \mathcal{C} : r_q(d) \ge \tau\}$ with $|R_q| > 0$, and deduplicated top-$K$ retrieved list $(d_1, d_2, \dots, d_K)$. Define binary indicator $y_i = \mathbb{I}[r_q(d_i) \ge \tau]$.

### 2.1 Recall@K
$$\text{Recall@}K(q) = \frac{1}{|R_q|} \sum_{i=1}^{K} y_i$$
- **What it measures:** Fraction of all required evidence recovered within the top-$K$ context budget.
- **When primary:** First-stage candidate generation ($K \in \{20, 50, 100\}$) and multi-evidence RAG context assembly ($K \in \{5, 10\}$). If Recall@K is low, no reranker or stronger LLM can recover missing passages.
- **Blind spot:** Ignores rank order inside top-$K$ and penalizes nothing for noisy distractors.

### 2.2 Hit Rate@K (Success@K)
$$\text{Hit@}K(q) = \mathbb{I}\!\left[\sum_{i=1}^{K} y_i \ge 1\right]$$
- **What it measures:** Whether *at least one* relevant passage reached top-$K$.
- **When primary:** Single-answer FAQ or known-item lookup where one passage suffices.
- **Blind spot:** Masks incomplete evidence on multi-fact/multi-hop queries (a query needing 3 clauses scores `1.0` if only 1 arrives).

### 2.3 Precision@K
$$\text{Precision@}K(q) = \frac{1}{K} \sum_{i=1}^{K} y_i$$
- **What it measures:** Signal-to-noise ratio of the retrieved context window (directly governs prompt token cost and distractor distraction).
- **Blind spot:** Bounded above by $\min(1, |R_q|/K)$; if a query has only 1 relevant doc, maximum Precision@10 is `0.10`. Never compare Precision@10 across datasets with different $|R_q|$ distributions.

### 2.4 Mean Reciprocal Rank (MRR@K)
$$\text{RR@}K(q) = \begin{cases} \dfrac{1}{\min\{i \in \{1,\dots,K\} : y_i = 1\}} & \text{if } \sum_{i=1}^{K} y_i \ge 1 \\ 0 & \text{otherwise} \end{cases}, \qquad \text{MRR@}K = \frac{1}{|\mathcal{Q}_{\text{ans}}|} \sum_{q \in \mathcal{Q}_{\text{ans}}} \text{RR@}K(q)$$
- **What it measures:** How near rank 1 the *first* relevant passage appears.
- **When primary:** Known-item search, API/error-code lookup, single-snippet UI cards.
- **Blind spot:** Completely ignores the 2nd, 3rd, ... relevant documents and ignores graded relevance (`rel=1` at rank 1 scores the same `1.0` as `rel=2` at rank 1).

### 2.5 Mean Average Precision (MAP@K)
$$\text{AP@}K(q) = \frac{1}{\min(|R_q|, K)} \sum_{i=1}^{K} y_i \cdot \text{Precision@}i(q), \qquad \text{MAP@}K = \frac{1}{|\mathcal{Q}_{\text{ans}}|} \sum_{q \in \mathcal{Q}_{\text{ans}}} \text{AP@}K(q)$$
- **What it measures:** Binary ranking quality across *all* relevant documents in top-$K$, rewarding placing every relevant doc ahead of irrelevant ones.
- **When primary:** Multi-relevant binary search tasks where graded labels are unavailable.
- **Blind spot:** Treats partially relevant (`1`) and exact-answer (`2`) passages identically.

### 2.6 Normalized Discounted Cumulative Gain (NDCG@K)
With standard exponential gain (Burges et al. / TREC / BEIR convention):
$$\text{DCG@}K(q) = \sum_{i=1}^{K} \frac{2^{r_q(d_i)} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@}K(q) = \frac{\text{DCG@}K(q)}{\text{IDCG@}K(q)}$$
where $\text{IDCG@}K(q)$ is the DCG@K of sorting all positive-relevance judgments in $q$ in descending order and taking the top $K$. (Linear gain replaces $2^{r}-1$ with $r$; always declare which gain convention you used—`scripts/eval_retrieval.py` defaults to exponential gain and supports `--linear-gain`.)
- **What it measures:** Position-sensitive ranking quality for **graded relevance**, heavily rewarding placing `rel=2` passages at ranks 1–3 rather than buried at ranks 8–10 (critical for mitigating LLM "lost in the middle" attention decay).
- **When primary:** Gold-standard metric for Stage-2 reranking evaluation ($K \in \{3, 5, 10\}$) whenever both rank order and partial vs. exact relevance matter.

### Metric Selection Quick Matrix
| Stage / Objective | Primary Metric(s) | Secondary Metric(s) | Unsuitable Metric (Why) |
|---|---|---|---|
| Stage-1 candidate generation (BM25 / Dense / RRF) | `Recall@50`, `Recall@20` | `Recall@10`, `p95 latency` | `Precision@50` (artificially tiny when $\|R_q\| \ll 50$) |
| RAG multi-evidence context window (top-5 to top-10) | `Recall@10` + `NDCG@5` | `Precision@5`, `MAP@10` | `Hit@10` alone (hides missing 2nd/3rd evidence) |
| Single-answer known-item / FAQ lookup | `MRR@10`, `Hit@1` | `NDCG@5` | `Recall@50` alone (misses rank-1 precision) |
| Unanswerable / OOD abstention audit | `empty_retrieval_rate`, `false_return_rate` | `top1_score_p95` vs answerable `p05` | `NDCG@K` / `Recall@K` (undefined when $\|R_q\|=0$) |

---

## 3. Rank Fusion & Why Linear Score Mixing Fails

### 3.1 Reciprocal Rank Fusion (RRF)
Given $M$ ranked candidate lists where $r_i(d) \in \{1, 2, \dots\}$ is the 1-based rank of document $d$ in retriever $i$ (omitting terms where $d$ is not retrieved by retriever $i$):
$$\text{RRF}(d) = \sum_{i=1}^{M} \frac{w_i}{k + r_i(d)}$$
- **Default parameters:** Equal weights $w_i = 1$ and smoothing constant $k = 60$ (Cormack, Clarke, & Buettcher, SIGIR 2009).
- **Why RRF works without calibration:** It depends solely on ordinal rank, making it invariant to scale, curvature, and monotonic score transforms across BM25, cosine similarity, dot-product MIPS, and SPLADE.
- **Effect of $k$:**
  - $k = 60$: Robust general default; prevents a single retriever's rank-1 outlier from overpowering consensus docs ranked 3–8 in both retrievers.
  - Lower $k \in [10, 20]$: Increases weight on top-3 hits (useful when one retriever has very high top-1 precision on exact codes).
  - Higher $k \in [80, 100]$: Flattens rank curve toward pure set intersection (consensus voting).
- **Weighted RRF:** Tune $w_{\text{bm25}} : w_{\text{dense}}$ (e.g., `0.4 : 0.6` or `1.0 : 1.5`) **only on a validation split**, never on the held-out evaluation benchmark.

### 3.2 Why Naive Linear Score Combination Fails
Computing $s(d) = \alpha \cdot s_{\text{BM25}}(q, d) + (1-\alpha) \cdot s_{\text{cos}}(q, d)$ directly is mathematically broken:
1. **Incommensurable scales:** BM25 scores are unbounded $[0, \infty)$ (often $5\text{–}40$ depending on query length and IDF), whereas cosine similarity lies in $[-1, 1]$ (typically clustered tightly in $[0.65, 0.88]$ for dense bi-encoders). A $50/50$ linear sum is effectively 95%+ BM25.
2. **Per-query min-max normalization trap:** Scaling each query's retrieved scores to $[0, 1]$ fixes scale superficially but **destroys score calibration on unanswerable queries** (the least-bad irrelevant noise doc is forced to `1.0`) and amplifies tiny cosine noise differences in narrow score ranges.
3. **When convex score combination IS valid:** Only if you fit monotone probability calibration (e.g., logistic/Platt scaling or corpus-level z-score clipping) per retriever on a labeled validation set and verify it beats RRF with paired bootstrap CI on held-out queries.

---

## 4. Reranking Architectures & Latency-Quality Tradeoffs

| Architecture | Scoring Interaction | Complexity per Query ($N$ candidates, length $L$) | Typical p95 Latency ($N=50$, ~256 tok) | Quality Gain over Hybrid RRF | Unsuitable When... |
|---|---|---|---|---|---|
| **Bi-Encoder (Stage 1)** | Independent $f(q)^\top g(d)$ | $O(L^2)$ once for query + $O(\log C)$ ANN | 5–25 ms (CPU/GPU) | Baseline (high recall, weaker fine-grained precision) | Exact token matching or subtle negation/qualification is critical |
| **Late Interaction (ColBERT)** | Token-level MaxSim $\sum_i \max_j q_i^\top d_j$ | $O(N \cdot |q| \cdot |d|)$ dot products | 15–50 ms (CPU/GPU) | Moderate–High (+4–8% NDCG@5) | Storage/RAM is tight (stores per-token vectors, 5–15× index size) |
| **Cross-Encoder (Stage 2)** | Full joint self-attention `[CLS] q [SEP] d [SEP]` | $O(N \cdot L^2)$ forward passes | 20–60 ms (T4/L4 GPU); 180–650 ms (CPU FP32); 60–220 ms (CPU ONNX INT8) | High (+6–15% NDCG@5, huge rank-1–3 lift) | $N > 200$ under strict $<100\text{ ms}$ CPU SLA without ONNX/INT8 or GPU |
| **Pairwise LLM Reranker (PRP)** | Compare $(q, d_a, d_b)$ via LLM logits/prompts | $O(N^2)$ all-pairs or $O(N \log N)$ heapsort | 1,000–8,000+ ms (API/local LLM) | Very high on complex reasoning queries | Interactive search SLAs ($<500\text{ ms}$) or high QPS |
| **Listwise LLM Reranker (RankGPT / Sliding Window)** | Order window of $w$ docs in one prompt (stride $s$) | $O(\lceil (N-w)/s \rceil)$ LLM calls | 800–4,000+ ms | Very high on nuanced multi-doc synthesis | Tight latency/cost budget, prompt-injection risk, or unmitigated position bias |

### Practical Reranker Sizing & Caveats
- **Candidate pool depth $N$:** Plot Stage-1 `Recall@N` for $N \in \{10, 20, 50, 100, 200\}$. Choose the smallest $N$ where Recall@N plateaus (typically $N=30\text{–}50$ for cross-encoders; $N=20\text{–}30$ for listwise LLM rerankers). Remember: **a reranker can only reorder candidates it receives; it can never raise Recall@N above Stage-1 Recall@N**.
- **Token truncation (512-token ceiling):** Many BERT/MiniLM/DeBERTa cross-encoders silently truncate `query + passage` at 512 tokens. If chunks exceed ~380 tokens, either keep chunks $\le 350$ tokens (`rag-and-retrieval-engineering`), choose a long-context reranker (e.g., BGE-Reranker-v2-m3 up to 8192 tokens, Jina Reranker v2), or score overlapping passage windows with max-passage pooling.
- **Position bias in LLM rerankers:** Listwise/pairwise LLM rerankers systematically favor passages placed first or last in the prompt. Mitigate by shuffling candidate order across two passes (or reversing order in pairwise comparisons `A vs B` and `B vs A`) and averaging ranks/scores—or prefer deterministic cross-encoders unless evaluation proves listwise LLM reranking clears the extra latency/cost bar.

---

## 5. Statistical Significance & Ablation Rigor

Always evaluate every ablation variant (`BM25`, `Dense`, `Hybrid+RRF`, `Hybrid+RRF+CrossEncoder`) on the **exact same frozen query set $\mathcal{Q}_{\text{ans}}$** and **frozen corpus snapshot**.

### Paired Bootstrap Resampling (Query-Level)
Let $\Delta_q = m_{\text{cand}}(q) - m_{\text{base}}(q)$ for each query $q \in \{1, \dots, n\}$.
1. Compute observed mean improvement $\bar{\Delta} = \frac{1}{n}\sum_{q=1}^{n} \Delta_q$.
2. For $b = 1, \dots, B$ (with $B \ge 5000$, fixed seed), sample $n$ query indices with replacement and compute $\bar{\Delta}^{(b)}$.
3. Report the $(1-\alpha)$ percentile interval $[\bar{\Delta}_{(\alpha/2)}, \bar{\Delta}_{(1-\alpha/2)}]$, the two-sided centered bootstrap $p$-value, and per-query **Win / Tie / Loss** counts.

### Sample Size & Multiple-Testing Guardrails
- **Minimum query count:** Aim for $n \ge 50$ answerable queries for directional engineering decisions and $n \ge 150\text{–}300$ queries to reliably detect $+0.02\text{–}0.04$ NDCG/Recall gains. On tiny sets ($n < 30$), CIs are wide and asymptotic tests mislead—pair quantitative scores with manual per-query error inspection.
- **Multiple comparisons:** When sweeping many hyperparameters ($k$, weights, 6 reranker models), hold out a separate test split or apply **Holm-Bonferroni** adjustment across candidate comparisons so noise fluctuations are not promoted as real gains.
- **Practical vs. statistical significance:** Require a candidate to clear **both** (a) statistically credible quality gain (95% CI excluding 0 on the primary metric) **and** (b) operational budget (p95 latency, memory, and per-1k-query compute cost).
