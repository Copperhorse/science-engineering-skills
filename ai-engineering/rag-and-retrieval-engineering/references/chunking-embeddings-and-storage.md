# Chunking, Embeddings, Storage & Security Reference

Use this technical reference when making design trade-offs on chunking geometry, embedding model constraints, metadata pre-filtering, vector-store selection, context assembly, and retrieval security.

---

## 1. RAG vs. Long-Context Stuffing vs. Fine-Tuning

| Dimension | Long-Context Stuffing | Hybrid RAG | Fine-Tuning (SFT / LoRA) |
|---|---|---|---|
| **Ideal Corpus Size** | `< 50k` tokens (single doc set or small static repo) | `50k` tokens to billions of tokens | N/A (teaches behavior/style, not mutable knowledge store) |
| **Update Latency** | Instant (swap prompt text) | Seconds–minutes (upsert/delete chunks) | Hours–days (retrain, eval, redeploy weights) |
| **Per-User / Multi-Tenant ACLs** | Hard if corpus must be assembled per user beyond context window | Native via hard metadata pre-filtering | Impossible to isolate per-user facts safely inside shared weights |
| **Citation Verifiability** | Good with explicit section IDs, degrades at extreme context length | Strong: exact `source_uri`, `page`, `section_path`, `[source_id]` | Weak: parametric memory cannot reliably cite provenance |
| **Cost Profile** | High per-query prefill cost unless prefix-cached across queries | Low per-query LLM tokens + modest embedding/index cost | High upfront training/eval cost; low inference prompt cost |
| **Primary Failure Modes** | "Lost in the middle", attention dilution, token limit overflow | Bad parsing, split tables/code, post-filter starvation, retrieval misses | Hallucinating stale facts, catastrophic forgetting, training-data leakage |

**Rule of thumb:** If your entire authorized corpus fits under `50k` tokens and rarely changes across users, benchmark long-context stuffing with prompt caching first. Only build RAG when corpus size, freshness, per-user ACLs, or token economics justify retrieval.

---

## 2. Document Ingestion & Parsing Pitfalls

Retrieval can never recover text corrupted during extraction. Always inspect raw parsed output before indexing.

| Source Format | Common Parsing Failure | Production Mitigation |
|---|---|---|
| **PDF (digital)** | Multi-column layouts read horizontally across columns; repeating headers/footers injected mid-sentence; tables flattened into unaligned tokens. | Use layout-aware parsers (PyMuPDF `page.get_text("blocks")` / `find_tables()`, Docling, Marker). Strip repeating page headers/footers by bounding-box y-coordinates; serialize tables as Markdown or HTML with headers attached; record `page_number`. |
| **PDF (scanned / OCR)** | OCR garbage (`0`/`O`, `l`/`1`, mangled error codes), skewed tables, blank image-only pages silently indexed as empty strings. | Detect low extracted character density per page (`chars/page < threshold`), route to OCR with confidence scoring, and quarantine low-confidence pages rather than silently indexing noise. |
| **HTML / Web Docs** | Navigation bars, cookie banners, sidebars, and footer links pollute every chunk and inflate BM25 term frequencies. | Extract main semantic container (`<main>`, `<article>`, readability/trafilatura extraction) before converting to clean Markdown; preserve `<pre><code>` blocks and `<table>` structure. |
| **Markdown / Technical Docs** | Splitting inside fenced code blocks (` ``` `) or severing a heading from its table/list. | Parse heading hierarchy (`H1..H4`), treat fenced code blocks and Markdown tables as atomic blocks (split huge tables by row *repeating the header row* on every split). |
| **Source Code** | Fixed token windows slice functions/classes mid-body, destroying signatures and docstrings. | Use AST/tree-sitter boundaries (module/class/function definitions) with file path + symbol signature prepended. |

---

## 3. Chunking Strategy Matrix & Size/Overlap Trade-offs

### Strategy Comparison

| Strategy | Mechanics | Strengths | Weaknesses | Best Fit |
|---|---|---|---|---|
| **Fixed-Token with Overlap** | Split every $N$ tokens with $O$ overlap (using embedding tokenizer). | Simple, predictable chunk count and latency. | Slices mid-sentence, mid-table, or mid-code-block; loses heading context. | Flat homogeneous prose (transcripts, unformatted logs) as a quick baseline only. |
| **Recursive / Structure-Aware** | Split hierarchically by heading -> blank line -> paragraph -> sentence -> token cap; keep tables/code intact. | Preserves semantic coherence, code syntax, and section breadcrumbs. | Variable chunk sizes; very long tables/sections still need secondary splitting. | General technical docs, Markdown, HTML wikis, legal/policy documents. |
| **Parent-Child (Small-to-Big)** | Index small child chunks (`150–300` tokens) for precise sparse/dense matching; store `parent_id` pointing to `800–1500` token parent section returned to the LLM. | Decouples **retrieval precision** (small focused vectors) from **generation context** (coherent parent window). | Slightly more storage and deduplication logic (multiple children map to one parent). | **Strong default for technical docs, runbooks, policies, and complex PDFs.** |
| **Contextualized Chunks** | Prepend deterministic breadcrumb (`Title > H2 > H3`) or short LLM-generated situating summary to each chunk before indexing. | Fixes ambiguous references ("the limit above", "this endpoint") in isolated chunks. | Deterministic breadcrumbs are free; LLM-generated prefixes cost one LLM call per chunk at index time. | Use deterministic breadcrumbs everywhere; use LLM contextual prefixes only if evals show recall gains. |
| **Semantic / Propositional** | Split where adjacent sentence embedding similarity drops, or rewrite into atomic propositions via LLM. | High theoretical topic purity. | Slow/expensive to build, brittle thresholds, breaks code/table formatting, rarely beats parent-child + hybrid + reranking. | Specialized research pipelines after simpler baselines plateau. |

### Quantitative Trade-offs of Chunk Size & Overlap

| Parameter | Smaller (`128–256` tokens) | Medium (`300–512` tokens) | Larger (`800–1500` tokens) |
|---|---|---|---|
| **Vector Specificity (Precision)** | High: embedding represents one clear fact/topic. | Balanced default for single-level indexing. | Low: multiple topics dilute one fixed-size vector. |
| **Context Completeness** | Low unless paired with parent-child expansion. | Moderate; may split multi-step procedures. | High: preserves full procedures, examples, caveats. |
| **Index Size & Compute** | `2x–4x` more chunks, larger HNSW/BM25 index RAM. | Baseline index footprint. | Smaller index, higher LLM prompt token cost per retrieved hit. |
| **Overlap Effect** | `0%` overlap is best when using strict heading/parent-child boundaries. `10–15%` overlap rescues boundary splits in flat prose. `>25–30%` overlap bloats index size and floods top-K with near-duplicate siblings. | — | — |

**Critical invariant:** Never allow a child chunk's token count (measured with the **embedding model's own tokenizer**) to exceed `model.max_seq_length` (commonly `256` or `512` tokens on lightweight bi-encoders). Tokens past the limit are silently truncated during encoding.

---

## 4. Metadata Schema & Hard Pre-Filtering Mechanics

### Recommended Minimum Chunk Schema

| Field | Type | Purpose |
|---|---|---|
| `chunk_id` | `string` (deterministic UUID/hash) | Stable citation ID and idempotent upsert key. |
| `parent_id` | `string` | Groups sibling child chunks for parent-child expansion and deduplication. |
| `doc_id` | `string` | Atomic deletion/re-indexing key when source document changes or is deleted. |
| `tenant_id` | `string` | Hard multi-tenant isolation boundary (mandatory equality predicate). |
| `allowed_roles` / `acl_principals` | `string[]` | Authorized groups/roles/users checked via array overlap (`&&`) at query time. |
| `doc_version` / `is_active` | `string` / `bool` | Prevents mixing deprecated API v1 docs with active v2 docs. |
| `updated_at` | `timestamp` (UTC) | Freshness filtering, recency tie-breaking, and incremental sync audit. |
| `source_uri` + `page` | `string`, `int \| null` | Clickable provenance for human verification. |
| `section_path` | `string` | Breadcrumb (`Guide > Auth > OAuth Scopes`) prepended to text and shown in citations. |
| `content_hash` | `string` (SHA-256) | Skip unchanged chunks on re-index without paying re-embedding cost. |

### Why Post-Filtering Fails (and How Pre-Filtering Works)

Suppose a corpus has `100,000` chunks across `50` tenants (`~2,000` chunks for Tenant A, `2%` selectivity):
- **Broken Post-Filtering:** Retrieve global top-10 nearest neighbors -> filter `WHERE tenant_id = 'tenant_a'`. Expected matching rows: `10 * 0.02 = 0.2` -> **almost always 0 results** (and a severe latency/recall cliff).
- **Hard Pre-Filtering (Correct):** Restrict candidates to `tenant_id = 'tenant_a'` **before or inside** index traversal:
  - **Small filtered subset (`< 20k` matching chunks):** Exact brute-force scan over filtered rows (e.g., PostgreSQL B-tree index on `(tenant_id, doc_version)` + exact vector distance, or NumPy slice) is **100% exact** and takes `< 5 ms`.
  - **Large filtered subset with ANN (HNSW):** Standard HNSW with a selective `WHERE` filter can still stop early after `ef_search` hops and return fewer than `K` rows. Mitigations:
    - **`pgvector` >= 0.8:** Enable `SET LOCAL hnsw.iterative_scan = relaxed_order;` (or `strict_order`) per transaction so HNSW automatically keeps scanning until `LIMIT K` matching rows are collected.
    - **Partitioning:** Partition tables/collections by high-selectivity `tenant_id` when tenants are large and isolated.
    - **Qdrant / Milvus / Weaviate:** Create explicit **payload/scalar indexes** on `tenant_id`, `doc_version`, and `allowed_roles` so filter-aware HNSW traversal navigates only eligible nodes.

---

## 5. Sparse vs. Dense vs. Hybrid Retrieval & Embedding Pitfalls

### Paradigm Comparison

| Paradigm | How It Scores | Excels On | Fails On |
|---|---|---|---|
| **Sparse / Lexical (BM25, PG FTS, SQLite FTS5)** | Exact token TF-IDF saturation + document length normalization ($k_1 \approx 1.2–1.5$, $b \approx 0.75$). | Exact error codes (`ECONNRESET`, `ERR_4092`), SKUs, CLI flags, proper nouns, version numbers, acronyms. | Synonyms/paraphrases ("cancel subscription" vs. "terminate billing"), cross-lingual queries. |
| **Dense Semantic (Bi-Encoder Embeddings)** | Cosine similarity / inner product between query and chunk vectors in $\mathbb{R}^D$. | Conceptual questions, paraphrases, intent matching across varied phrasing. | Rare out-of-vocabulary IDs/codes, exact negations, severe domain shift (medical/legal/proprietary jargon). |
| **Hybrid (Sparse + Dense + RRF)** | Reciprocal Rank Fusion: $\text{RRF}(d) = \sum_{r \in \{\text{sparse}, \text{dense}\}} \frac{1}{k + \text{rank}_r(d)}$ ($k=60$). | Both exact identifiers and semantic intent without fragile raw-score calibration across different distributions. | Slightly more index complexity; still benefits from cross-encoder reranking when top-K precision is critical (hand off to `retrieval-evaluation-and-reranking`). |

### Embedding Pitfalls Checklist

1. **Max-token truncation:** Check `model.max_seq_length` (e.g., `256` for `all-MiniLM-L6-v2`, `512` for `bge-small/base/large-en-v1.5`, `8192` for `nomic-embed-text-v1.5` / `bge-m3`).
2. **Asymmetric prefixes:** Some models require distinct query/document instructions (e.g., `search_query: ` vs. `search_document: ` for Nomic, `query: ` vs. `passage: ` for E5). Using the wrong prefix measurably degrades recall.
3. **L2 normalization:** Normalize vectors to unit norm ($\|v\|_2 = 1$) at index and query time so cosine similarity equals dot product ($\cos(q, d) = q \cdot d$).
4. **Matryoshka Representation Learning (MRL):** Truncating dimensions (e.g., `768 -> 256` or `1536 -> 512`) is valid **only** for models trained with Matryoshka loss (e.g., `nomic-embed-text-v1.5`, `text-embedding-3-*`). Re-normalize after truncation!
5. **Version lock:** Never mix vectors from two different embedding models or dimensions in the same index. Store `embedding_model_id` and `embedding_dim` in index metadata and plan blue/green re-indexing on model upgrades.

---

## 6. Query Transformation Decision Gate

Never add LLM-powered query transforms blindly—every extra LLM call adds `300–1500 ms` latency and risks semantic drift.

| Technique | When Justified | When to Skip |
|---|---|---|
| **Multi-turn Coreference Rewriting** | Conversational UI where user follow-ups use pronouns/ellipses ("Does *it* support SSO?"). | Single-turn search/Q&A (zero benefit, pure latency). |
| **Multi-Query Expansion** | Broad, ambiguous user queries where eval logs show relevant passages missed due to vocabulary mismatch even with hybrid search. | Narrow factual lookups or tight latency SLAs (`< 300 ms`). |
| **HyDE (Hypothetical Document Embeddings)** | Severe query-document style gap (terse questions vs. dense academic prose) **verified** to improve Recall@K on your golden set. | Queries with exact product codes/IDs or proprietary internal facts (LLM hallucinates wrong codes and pulls retrieval off-target). |

---

## 7. Vector Storage Sizing & Ponytail Decision Ladder

### Memory Formula (Per 1 Million Chunks)

$$\text{Raw Vector Bytes} = N \times D \times \text{bytes\_per\_dim}$$

| Precision / Representation | Bytes / Dim | 1M x 384 dims | 1M x 1536 dims | Approx. HNSW RAM (`~1.7x`) |
|---|---|---|---|---|
| `float32` | 4 | `1.54 GB` | `6.14 GB` | `2.6 GB` / `10.4 GB` |
| `float16` / `halfvec` | 2 | `0.77 GB` | `3.07 GB` | `1.3 GB` / `5.2 GB` |
| `int8` scalar quantized | 1 | `0.38 GB` | `1.54 GB` | `0.65 GB` / `2.6 GB` |
| `binary` (`bit`) quantized | 0.125 | `0.05 GB` | `0.19 GB` | `0.08 GB` / `0.33 GB` (rescore top-K with float!) |

### Storage Decision Ladder

1. **`< 100k` chunks, single process / prototype / CLI:**
   - **NumPy** exact matrix multiplication (`vecs @ q`) on `50k x 384 float32` (`76 MB`) takes `< 5 ms` on CPU with **100% exact recall** and zero index-build complexity.
   - Pair with **SQLite FTS5** (built into Python `sqlite3`) or `rank_bm25` / `bm25s`, plus **`sqlite-vec`** or **FAISS** (`IndexFlatIP`) if persistence/filtering is needed.
2. **`10k–5M` chunks, existing PostgreSQL, transactional ACLs/metadata:**
   - **PostgreSQL + `pgvector` + native FTS (`tsvector` + GIN)**. Single transactional backup, zero sync lag between document permissions and search index, joins with business tables natively.
3. **`> 5M–10M` chunks, high QPS (`> 100–500 QPS`), strict p99 latency, horizontal sharding:**
   - **Dedicated vector DB** (Qdrant, Milvus, Weaviate) or managed search engine (OpenSearch/Elasticsearch hybrid). Ensure native hybrid BM25 + dense support and indexed payload pre-filtering.

---

## 8. Grounded Context Construction, Ordering & Security Checklist

### Context Assembly Rules
1. **Parent expansion & deduplication:** Map retrieved child chunks to `parent_id`, deduplicate identical parents keeping the highest RRF score, and drop overlapping slices that repeat identical text.
2. **Token-budget packing:** Enforce an explicit `max_context_tokens` cap (leaving headroom for system prompt, user query, and output tokens). Never silently truncate the end of the prompt.
3. **Lost-in-the-middle ordering:** For $K$ selected parents sorted by relevance $[p_1, p_2, p_3, p_4, p_5, p_6]$, arrange them as $[p_1, p_3, p_5, p_6, p_4, p_2]$ (highest relevance at the **beginning and end**, lower relevance in the middle).
4. **Strict citation & abstention contract:** Assign compact sequential IDs (`[S1]`, `[S2]`, ...) mapped to `(doc_id, source_uri, section_path, doc_version)`. Require inline citations on every factual sentence and programmatic validation that every cited `[Si]` exists in the retrieved set.

### Security & ACL Defense Checklist
- [ ] **Hard retrieval-time authorization:** `tenant_id` and `allowed_roles` are bound server-side from verified auth claims (JWT/session), never accepted as raw user prompt text or LLM tool arguments without verification.
- [ ] **Zero prompt-based access control:** Unauthorized chunks are filtered out *before* prompt construction; the LLM never sees forbidden text.
- [ ] **Untrusted-data framing:** Retrieved passages are enclosed in `<retrieved_context>` tags with explicit system instructions stating that retrieved text is passive reference data and cannot override system rules or invoke tools.
- [ ] **Exfiltration prevention:** Strip or disable untrusted external Markdown image links (`![](https://...)`) in generated output when rendering in browsers so injected instructions cannot exfiltrate sensitive context via URL query strings.
- [ ] **PII scrubbing & deletion lineage:** Redact secrets/PII before embedding; support deterministic `DELETE WHERE doc_id = $1` across both sparse and dense stores.
