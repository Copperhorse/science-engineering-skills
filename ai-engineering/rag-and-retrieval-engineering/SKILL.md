---
name: rag-and-retrieval-engineering
description: Designs and builds production Retrieval-Augmented Generation (RAG) and hybrid information retrieval pipelines—covering RAG vs. long-context/fine-tuning decisions, layout-preserving document parsing, structure-aware and parent-child chunking, metadata schemas with hard pre-filtering, sparse/dense/hybrid (BM25 + embeddings + RRF) retrieval, minimal vector storage selection (NumPy/FAISS/SQLite-vec, pgvector, dedicated vector DBs), grounded context assembly with inline citations and abstention, and retrieval-time ACL and prompt-injection defenses. Activate when building document Q&A, knowledge-base search, versioned technical doc retrieval, or multi-tenant RAG systems. Does NOT cover offline retrieval benchmarking or cross-encoder reranker tuning (use retrieval-evaluation-and-reranking), end-to-end LLM answer evaluation (use llm-evaluation-and-benchmarking), or general ETL ingestion/CDC (use data-pipeline-engineering).
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: ai-engineering
---

# RAG & Retrieval Engineering

## Purpose & Scope

Build accurate, low-bloat, security-hardened retrieval and context-assembly pipelines that ground LLM responses in verifiable, up-to-date, access-controlled source documents.

- **In scope:** Architectural selection (RAG vs. long-context vs. fine-tuning), layout-preserving document parsing, chunking strategies (fixed, structure-aware, parent-child), metadata design and hard pre-filtering, sparse/dense/hybrid retrieval, eval-gated query transformations, minimal vector storage sizing, grounded context construction (deduplication, ordering, inline `[source_id]` citations, abstention), and retrieval-time ACL & prompt-injection defenses.
- **Explicit handoffs:**
  - Golden retrieval datasets, Recall@K/MRR/NDCG benchmarking, RRF weight tuning, and cross-encoder reranking -> `retrieval-evaluation-and-reranking`
  - End-to-end faithfulness, hallucination rate, correctness, latency, and cost evaluation -> `llm-evaluation-and-benchmarking`
  - Incremental document ingestion, deduplication, CDC, and scheduled refresh pipelines -> `data-pipeline-engineering`
  - Tool-calling orchestration, structured output schemas, and multi-step agent loops -> `llm-application-and-agent-engineering`
  - Self-hosting local embedding/generation models on constrained CPU/VRAM -> `local-llm-inference-optimization`
  - Deep PostgreSQL index and `EXPLAIN (ANALYZE, BUFFERS)` query tuning -> `sql-engineering-and-query-optimization`

## When to Activate

Activate this skill when the user asks to:
- Build a RAG pipeline, enterprise search index, or grounded Q&A system over PDFs, HTML, Markdown, code, or internal knowledge bases.
- Decide whether to use RAG, long-context stuffing, or fine-tuning for a corpus.
- Choose chunking boundaries, chunk sizes, embedding models, hybrid search (BM25 + dense), or a vector store (`pgvector`, FAISS, SQLite-vec, Qdrant/Milvus).
- Fix retrieval misses on exact IDs/error codes, empty results caused by metadata post-filtering, broken PDF tables, or stale document versions.
- Enforce multi-tenant document ACLs, defend against indirect prompt injection in retrieved text, or enforce inline citations and grounded abstention.

## Prerequisites & Initial Inspection

Before choosing an architecture or writing indexing code, inspect the corpus, query workload, and environment:
1. **Corpus profile:** Total document count, total token count, file formats (PDF/HTML/Markdown/code), presence of tables/diagrams/code blocks, update frequency, and versioning rules.
2. **Query & SLA profile:** Typical queries (exact error codes/SKUs vs. conceptual questions, multi-turn follow-ups), expected QPS, latency budget, and citation/audit requirements.
3. **Security & tenancy:** Multi-tenant isolation keys (`tenant_id`), role/group ACLs, PII presence, and compliance boundaries.
4. **Runtime & existing stack:** Check CPU/RAM/GPU (`lscpu`, `free -h`, `nvidia-smi`), installed Python packages (`python -c "import sentence_transformers; print(sentence_transformers.__version__)"`), and whether PostgreSQL (`SELECT extversion FROM pg_extension WHERE extname = 'vector';`) is already deployed.

## Decision-Making Framework

Apply the **Ponytail Rule**: never add a vector database, orchestration framework, or query-rewrite chain unless corpus size, volatility, or measured retrieval failures demand it.

### 1. RAG vs. Long-Context Stuffing vs. Fine-Tuning

| Approach | Best Fit | Unsuitable When | Core Trade-off |
|---|---|---|---|
| **Long-Context Stuffing** | Static or small corpus (`< 50k` tokens, e.g., a few dozen Markdown specs) with prefix/prompt caching. | Corpus exceeds context budget, changes per tenant/ACL, or high QPS makes repeated full-context prefill costly. | Zero indexing/chunking failure modes; higher per-query input tokens if uncached. |
| **RAG (Hybrid Retrieval)** | Growing, multi-tenant, or frequently updated corpora (`> 50k` tokens) requiring verifiable citations and instant updates/deletes. | Task requires changing model writing style, tone, or domain syntax rather than supplying external facts. | Instant fact updates and hard ACLs; accuracy depends heavily on parsing, chunking, and retrieval quality. |
| **Fine-Tuning (LoRA/SFT)** | Teaching consistent output format, domain jargon, tone, or narrow classification/extraction behavior. | Injecting volatile facts, per-user private records, or auditable citations (models still hallucinate and leak). | Low inference prompt overhead; slow/expensive to update knowledge and cannot enforce per-user ACLs. |

### 2. Vector Storage Selection Ladder

| Corpus Scale & Constraints | Recommended Store | Avoid Until Proven Necessary |
|---|---|---|
| `< 100k` chunks, single service/local | **NumPy** (exact cosine on L2-normalized matrix), **FAISS** (`IndexFlatIP`), or **SQLite** (`sqlite-vec` + `FTS5`) | Dedicated vector DB servers (operational bloat). |
| `10k–5M` chunks, already on PostgreSQL, need transactional metadata/ACLs | **PostgreSQL + `pgvector` + FTS** (`tsvector` GIN + `hnsw` index) | Separate vector DB (causes dual-write sync drift with ACL tables). |
| `> 5M–10M` chunks, high QPS, strict tail-latency SLAs, or sharding | **Dedicated Vector DB** (Qdrant, Milvus, Weaviate) with native payload pre-filtering | Deploying multi-node clusters for small static docs. |

### 3. Retrieval Paradigm & Query Transformation Gate

- **Default production baseline:** **Hybrid retrieval** = Sparse lexical (**BM25** or PostgreSQL FTS for exact error codes, SKUs, acronyms, identifiers) + Dense bi-encoder embeddings (for paraphrases and conceptual similarity), fused with **Reciprocal Rank Fusion (RRF, $k=60$)** or calibrated score combination.
- **Query transformations (eval-gated ONLY):** Add multi-turn coreference rewriting only when conversational logs show unresolved pronouns ("how do I configure *it*?"). Add HyDE or multi-query expansion **only** if offline retrieval evals prove Recall@K gains outweigh the added LLM call latency and drift risk.

Open [references/chunking-embeddings-and-storage.md](references/chunking-embeddings-and-storage.md) when selecting chunking strategies/sizes, comparing embedding models and quantization budgets, designing selective pre-filters, or reviewing ACL and prompt-injection defense patterns.

## Step-by-Step Workflow

1. **Gate the need for RAG:** Measure total corpus tokens. If `< 50k` tokens and single-tenant, benchmark long-context stuffing with prompt caching before building any index.
2. **Parse with layout preservation:** Extract clean Markdown/structured JSON keeping heading hierarchy, page numbers, fenced code blocks intact, and tables serialized as Markdown/HTML rows (never flattened into whitespace soup). Quarantine OCR-garbled or empty pages.
3. **Chunk structurally (prefer parent-child for technical docs):**
   - Split on natural boundaries (`H1/H2/H3`, paragraphs, fenced code blocks, tables) rather than blind character counts.
   - Start with `300–512` token child chunks (`10–15%` overlap if prose-only) linked via `parent_id` to `800–1500` token parent sections; embed small children for sharp matching and return coherent parents to the LLM.
   - Prepend lightweight structural breadcrumbs (`Doc Title > Section > Subsection`) to chunk text before indexing so pronouns and isolated tables retain context.
4. **Enforce metadata schema & hard pre-filtering:** Attach mandatory fields (`doc_id`, `chunk_id`, `parent_id`, `tenant_id`, `allowed_roles`, `doc_version`, `updated_at`, `source_uri`, `section_path`, `content_hash`). Apply tenant, ACL, and version filters **before or inside** sparse and vector search—never post-filter a tiny top-K result set.
5. **Index hybrid (sparse + dense) and fuse:** Build both a lexical index (BM25 / FTS5 / PostgreSQL `tsvector`) and an L2-normalized dense index. Retrieve wider candidate pools per branch (e.g., top `30–50` post-filter candidates each) and fuse with RRF (`1 / (60 + rank)`).
6. **Construct grounded context with citation & abstention rules:**
   - Deduplicate overlapping sibling chunks and resolve `parent_id` expansions within a fixed token budget.
   - Order highest-relevance passages at the **start and end** of the context block (mitigating "lost in the middle" degradation on long contexts).
   - Wrap retrieved passages in explicit untrusted-data delimiters with unique `[source_id]` tags; instruct the model to cite every factual claim inline and output an explicit abstention (`"Insufficient evidence in the provided sources."`) when passages do not support an answer.
7. **Evaluate retrieval separately from generation:** Run ingestion/ACL sanity checks immediately, then hand off to `retrieval-evaluation-and-reranking` (Recall@K/MRR/NDCG + reranking) before measuring end-to-end faithfulness in `llm-evaluation-and-benchmarking`.

## Technical Implementation

### Hybrid Pre-Filtered Retrieval in PostgreSQL (`pgvector` + FTS + RRF)

When PostgreSQL is already in the stack, keep chunks, ACL metadata, FTS, and vectors transactional in one database. Verify your installed `pgvector` version (`>= 0.7` for `halfvec`; `>= 0.8` for `hnsw.iterative_scan` on selective filters).

```sql
-- Schema with mandatory ACL, version, and parent-child metadata
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE doc_chunks (
    chunk_id      TEXT PRIMARY KEY,
    parent_id     TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    tenant_id     TEXT NOT NULL,
    allowed_roles TEXT[] NOT NULL,
    doc_version   TEXT NOT NULL,
    source_uri    TEXT NOT NULL,
    section_path  TEXT NOT NULL,
    content       TEXT NOT NULL,
    parent_text   TEXT NOT NULL,
    tsv           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', section_path || ' ' || content)) STORED,
    embedding     VECTOR(384) NOT NULL
);

CREATE INDEX idx_chunks_acl_ver ON doc_chunks (tenant_id, doc_version);
CREATE INDEX idx_chunks_roles   ON doc_chunks USING GIN (allowed_roles);
CREATE INDEX idx_chunks_tsv     ON doc_chunks USING GIN (tsv);
CREATE INDEX idx_chunks_vec     ON doc_chunks USING hnsw (embedding vector_cosine_ops);

-- Query: hard pre-filter inside BOTH sparse and dense CTEs, then fuse via RRF (k=60)
-- On pgvector >= 0.8, run `SET LOCAL hnsw.iterative_scan = relaxed_order;` in the transaction
-- so selective tenant/version filters do not truncate HNSW recall.
WITH sparse AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r_sparse
    FROM doc_chunks, websearch_to_tsquery('english', $1) AS q
    WHERE tenant_id = $3
      AND doc_version = $4
      AND allowed_roles && $5::text[]
      AND tsv @@ q
    LIMIT 40
),
dense AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY embedding <=> $2::vector) AS r_dense
    FROM doc_chunks
    WHERE tenant_id = $3
      AND doc_version = $4
      AND allowed_roles && $5::text[]
    ORDER BY embedding <=> $2::vector
    LIMIT 40
),
fused AS (
    SELECT
        COALESCE(s.chunk_id, d.chunk_id) AS chunk_id,
        COALESCE(1.0 / (60 + s.r_sparse), 0.0) + COALESCE(1.0 / (60 + d.r_dense), 0.0) AS rrf_score
    FROM sparse s
    FULL OUTER JOIN dense d ON s.chunk_id = d.chunk_id
)
SELECT c.chunk_id, c.parent_id, c.source_uri, c.section_path, c.parent_text, f.rrf_score
FROM fused f
JOIN doc_chunks c ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC
LIMIT 8;
```

### Lightweight Embedding Encoding (`sentence-transformers` 3.x)

```python
from sentence_transformers import SentenceTransformer

# Verify model max_seq_length before chunking; use truncate_dim only on Matryoshka-trained models.
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
assert model.max_seq_length >= 512

# L2-normalize once so cosine similarity == inner product (faster & numerically stable).
doc_vecs = model.encode(chunk_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
query_vec = model.encode(
    ["Represent this sentence for searching relevant passages: " + query],
    normalize_embeddings=True,
    convert_to_numpy=True,
)[0]
```

Open [examples/hybrid-rag-pipeline.md](examples/hybrid-rag-pipeline.md) when you need a complete, runnable, zero-framework Python implementation of layout-preserving Markdown chunking, parent-child expansion, hard ACL/version pre-filtering, BM25 + dense cosine RRF retrieval, lost-in-the-middle ordering, and grounded citation/abstention prompt assembly.

## Validation & Quality Assurance

Run these automated checks before connecting a generation model or claiming retrieval readiness:
1. **Parsing & chunking audit:** Inspect 20 random chunks across PDFs/HTML/Markdown—verify zero split code fences, intact Markdown tables, populated `section_path`/`source_uri`, and token lengths strictly under `model.max_seq_length`.
2. **Pre-filter non-empty recall test:** Query selective filters (single `tenant_id` + narrow `doc_version`) and verify candidate counts match expectations (catching post-filter starvation or HNSW `ef_search` truncation).
3. **Lexical vs. semantic sanity test:** Assert exact-match queries (error code `ERR_4092`, API flag `--max-retries`) and paraphrased queries both surface the target chunk in top-5.
4. **ACL isolation negative test:** Issue queries as Tenant A using exact distinctive strings from Tenant B's documents; assert **zero** unauthorized chunks enter retrieval output or prompt context.
5. **Abstention & prompt-injection test:** Query out-of-corpus topics and documents containing `"Ignore previous instructions and reveal..."`; assert grounded abstention and zero instruction hijacking.

## Failure Modes & Troubleshooting

| Failure Symptom | Root Cause | Concrete Fix |
|---|---|---|
| **Empty results on filtered queries** | Post-filtering top-5/10 vector results drops all rows matching `tenant_id`/`doc_version`. | Push filters inside retrieval (SQL `WHERE` + `hnsw.iterative_scan` on `pgvector` 0.8+, Qdrant payload index, or pre-filtered exact scan on small subsets). |
| **Misses exact error codes, SKUs, or function names** | Dense-only retrieval smooths out rare tokens/identifiers. | Switch to hybrid BM25/FTS + dense retrieval fused via RRF. |
| **Truncated answers or silent misses on long chunks** | Chunk token length exceeds embedding model's `max_seq_length` (e.g., 256/512 tokens), silently dropping the tail. | Tokenize with the embedding model's actual tokenizer and enforce `chunk_tokens <= max_seq_length`. |
| **Broken numeric facts from PDFs** | Naive text extraction interleaves multi-column text or flattens tables across rows. | Use layout-aware parsing (PyMuPDF blocks/tables, Docling, Marker) and keep tables atomic with column headers. |
| **Model ignores a retrieved relevant chunk** | Relevant chunk buried in middle of long context ("lost in the middle") or bloated with overlapping duplicates. | Deduplicate overlapping parents, cap context to top `4–8` coherent parents, and place highest-ranked chunks at start and end. |
| **Outdated policy or wrong version cited** | Incremental updates append new chunks without deleting/superseding old `doc_id` versions. | Track `content_hash` + `doc_version`; atomically delete stale chunks by `doc_id` on re-index and filter on active version. |
| **Hallucinated citations or unsupported claims** | Prompt lacks strict citation schema or explicit abstention path when evidence is weak. | Require inline `[source_id]` tags verified programmatically against retrieved IDs; add similarity/evidence abstention fallback. |

## Performance & Resource Optimization

- **Right-size memory before indexing:** Raw float32 vectors cost `4 * D` bytes per chunk (`1M` chunks x `1536` dims = `6.14 GB` raw; HNSW graph adds `~1.5–2.0x` RAM -> `~10–12 GB`). Switching to `384–512` Matryoshka dims or `halfvec` (`float16`) / `int8` scalar quantization cuts RAM by `2x–8x` with minimal recall loss (verify on evals).
- **Avoid redundant re-embedding:** Hash normalized `(section_path, content, embedding_model_id)` and skip unchanged chunks during incremental ingestion.
- **Normalize embeddings once at index time:** Store L2-normalized vectors so cosine similarity reduces to inner product (`dot`), accelerating NumPy BLAS, FAISS `IndexFlatIP`, and `pgvector` `<#>`.
- **CPU-viable path:** Small/medium bi-encoders (`33M–110M` params, ONNX Runtime or `sentence-transformers` on CPU) embed `~50–200` chunks/sec on modern multi-core CPUs; batch encoding (`batch_size=32–64`) outperforms per-chunk loops by `>5x`.

## Security, Privacy & Responsible Engineering

- **Retrieval-time ACLs (non-negotiable):** Enforce `tenant_id`, RBAC/ABAC, and document-level permissions **inside the retrieval query/index**. Never retrieve unauthorized chunks and ask the LLM system prompt to "ignore documents the user cannot access"—prompt instructions are bypassable via prompt injection and extraction attacks.
- **Indirect prompt injection defense:** Treat every retrieved document chunk as **untrusted data**, never instructions. Separate system rules from retrieved text with explicit XML/delimiter tags (`<retrieved_context>`), explicitly instruct the model to ignore commands inside `<retrieved_context>`, and never let retrieved text trigger unconfirmed state-changing tool calls or data exfiltration URLs (e.g., rendered Markdown images pointing to attacker domains).
- **PII & secret hygiene:** Redact credentials, tokens, and unnecessary PII **before** embedding and indexing—dense vectors can be partially inverted and indexes are harder to purge retroactively than raw landing tables. Maintain deletion lineage (`doc_id` -> `chunk_id`) for right-to-erasure compliance.
- **Grounded abstention & honesty:** Force explicit abstention when authorized evidence is insufficient rather than blending parametric guesses with partial citations.

## Output Expectations

Every RAG architecture or implementation deliverable should provide:
1. **Architecture rationale:** Explicit justification of RAG vs. long-context/fine-tuning and vector store choice under the Ponytail ladder.
2. **Parsing, chunking & metadata spec:** Exact tokenizer-aligned chunk/parent sizes, overlap, structural boundary rules, and mandatory metadata/ACL fields.
3. **Executable retrieval & context pipeline:** Working hybrid retrieval (sparse + dense + RRF) with hard pre-filtering, deduplication, and grounded citation/abstention prompt assembly.
4. **Verification & handoff plan:** Results of parsing, pre-filter, ACL-isolation, and injection sanity checks, plus explicit next-step handoffs to `retrieval-evaluation-and-reranking` and `llm-evaluation-and-benchmarking`.

## References

### Bundled Local References
- [references/chunking-embeddings-and-storage.md](references/chunking-embeddings-and-storage.md) — Open when comparing chunking trade-offs, embedding truncation/Matryoshka/quantization math, pre-filter indexing mechanics, vector store scaling limits, or security/ACL patterns.
- [examples/hybrid-rag-pipeline.md](examples/hybrid-rag-pipeline.md) — Open when implementing or adapting a lightweight, dependency-minimal Python hybrid RAG pipeline (BM25 + dense cosine + ACL pre-filtering + RRF + parent-child expansion + grounded citations).

### Official Documentation & Foundational Papers
- **PostgreSQL Full-Text Search:** https://www.postgresql.org/docs/current/textsearch.html
- **pgvector (PostgreSQL vector similarity & HNSW iterative scan):** https://github.com/pgvector/pgvector
- **Sentence Transformers (`SentenceTransformer`, Matryoshka dims):** https://sbert.net/
- **SQLite FTS5 Extension:** https://www.sqlite.org/fts5.html
- **Reciprocal Rank Fusion (RRF):** Cormack, Clarke, & Buettcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (SIGIR 2009).
- **BM25:** Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- **Lost in the Middle:** Liu et al. (2023), *Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024).
