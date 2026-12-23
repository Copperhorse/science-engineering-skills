---
name: llm-application-and-agent-engineering
description: Engineer reliable, secure LLM applications and agent workflows using minimalism-first architecture selection (single structured calls, deterministic Python DAGs, bounded tool-calling loops, LangGraph StateGraph when justified, and MCP integrations). Use when building structured extraction with Pydantic v2, designing typed tool/function calling, managing agent state/memory, adding retry/budget/loop guardrails, implementing human-in-the-loop approval gates, or defending agents against prompt injection. Hand off retrieval indexing to rag-and-retrieval-engineering, end-to-end evals to llm-evaluation-and-benchmarking, and GGUF serving to local-llm-inference-optimization.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: ai-engineering
---

# LLM Application and Agent Engineering

Design, implement, and harden production LLM applications and tool-using agents with strict architectural restraint, typed contracts, explicit state boundaries, and verifiable safety controls.

## Purpose & Scope

This skill covers application-layer LLM engineering: choosing the simplest execution topology that satisfies requirements, enforcing structured generation with Pydantic v2, designing typed tool interfaces, managing short-term and long-term state, bounding multi-step execution, gating high-impact actions with human-in-the-loop (HITL) approvals, integrating Model Context Protocol (MCP) servers, and isolating untrusted inputs from privileged tools.

**Explicit handoffs to adjacent skills:**
- **Document chunking, embeddings, hybrid search, vector stores:** hand off to `rag-and-retrieval-engineering`.
- **Retrieval metrics (`Recall@K`, `MRR`, `NDCG`) and reranking:** hand off to `retrieval-evaluation-and-reranking`.
- **Golden datasets, LLM-as-a-judge, faithfulness/hallucination/cost benchmarks:** hand off to `llm-evaluation-and-benchmarking`.
- **GGUF quantization, KV-cache sizing, `llama-server` throughput tuning:** hand off to `local-llm-inference-optimization`.
- **Classic tabular classification/regression or deterministic heuristics:** hand off to `ml-problem-framing-and-baselines`.
- **Independent methodological audit before major production rollout:** hand off to `scientific-methodology-reviewer`.

## When to Activate

Activate this skill when:
- Designing or refactoring an LLM feature (extraction, routing, synthesis, workflow, or multi-step agent).
- Implementing JSON Schema / Pydantic v2 structured outputs with bounded validation-error recovery.
- Designing function/tool schemas, idempotent side-effect tools, or MCP tool integrations.
- Debugging runaway agent loops, malformed tool arguments, context overflow, or silent tool failures.
- Adding durable state checkpointing, pause/resume HITL approvals (`interrupt()`), or prompt-injection defenses.

**Do NOT activate** for classic supervised ML problems where deterministic code or scikit-learn is cheaper, faster, and strictly auditable, or for pure retrieval/indexing engineering.

## Prerequisites & Initial Inspection

Before proposing a framework or writing code, inspect the environment and constraints:

```bash
python --version
python -c "
for pkg in ('pydantic', 'openai', 'anthropic', 'langgraph', 'mcp'):
    try:
        m = __import__(pkg)
        print(pkg, getattr(m, '__version__', 'installed'))
    except ImportError:
        print(pkg, 'NOT INSTALLED')
"
```

Confirm five constraints before selecting an architecture:
1. **Control-flow predictability:** Are the steps known upfront, or must the model dynamically pick tools at runtime?
2. **Side-effect risk:** Read-only queries, reversible internal writes, or irreversible external/financial/destructive actions?
3. **Runtime & latency/cost budget:** Cloud API vs. local OpenAI-compatible endpoint (`llama-server`), max wall-clock time, max tokens/USD per request.
4. **Persistence & pause/resume:** Single synchronous request or multi-hour workflow needing durable checkpointing?
5. **Trust boundaries:** Which inputs come from authenticated users vs. untrusted documents, emails, web pages, or third-party APIs?

## Decision-Making Framework (Architecture Ladder)

Apply **Ponytail minimalism**: always pick the lowest rung on the ladder that solves the verified problem. Never jump to multi-agent frameworks when a structured call or deterministic Python DAG suffices.

| Rung | Architecture | Use When | Unsuitable When | Primary Trade-off |
|---|---|---|---|---|
| **0** | **Deterministic code / classic ML** | Rules, regex, SQL, or tabular classifier achieve target accuracy | Unstructured natural language reasoning or open-ended extraction is required | Lowest latency/cost, deterministic; no generative flexibility |
| **1** | **Single structured LLM call** | Classification, entity extraction, routing, summarization into fixed schema | Multi-hop lookup or external state inspection is needed | Cheapest, easiest to test; no multi-step branching |
| **2** | **Deterministic Python workflow (DAG)** | Fixed 2–5 step pipeline (e.g., extract -> validate -> lookup -> draft) | Tool selection order genuinely depends on intermediate observations | Predictable, unit-testable, low token cost; rigid topology |
| **3** | **Bounded plain-Python tool loop** | Dynamic read/write tool use within one request, no cross-process pause/resume | Long-lived durable pauses, complex cyclic branching, or multi-turn HITL resume | Transparent control flow, zero framework lock-in; manual state persistence |
| **4** | **LangGraph `StateGraph`** | Cyclic state graphs, durable checkpointing, time-travel replay, or `interrupt()` HITL | Simple extraction, linear pipelines, or basic tool loops | Durable resume & explicit state reducers; added dependency & graph boilerplate |

**Framework restraint rule:** Avoid heavy LangChain abstractions (`AgentExecutor`, deeply nested `Runnable` chains, implicit prompt templates) when direct `openai`/`anthropic`/OpenAI-compatible SDK calls plus plain Python functions are shorter, easier to step through in a debugger, and resilient to API churn. Use MCP servers when exposing reusable cross-client capabilities across process/security boundaries; keep single-app domain logic as typed in-process Python functions.

Open [references/agent-architecture-and-reliability.md](references/agent-architecture-and-reliability.md) when comparing architectures in depth, designing memory/compaction policies, configuring MCP trust boundaries, or specifying HITL and prompt-injection security tiers.

## Step-by-Step Workflow

1. **Challenge agent necessity:** Walk the Architecture Ladder from Rung 0 upward; document why lower rungs fail before adding loops or graphs.
2. **Define typed I/O & tool contracts:** Model every structured output and tool argument set with Pydantic v2 (`ConfigDict(extra="forbid")`, `Literal`, range/length bounds). Classify each tool as `read_only`, `reversible_write`, or `irreversible_side_effect`.
3. **Implement narrow, idempotent tools:** Give each tool one responsibility, a concise description of when to use it and when not to, server-side argument validation, timeouts, and structured error returns (`{"ok": false, "error_code": ..., "retryable": ..., "hint": ...}`) instead of unhandled exceptions.
4. **Wire structured generation with bounded recovery:** Enforce JSON Schema / tool-call schemas at the model boundary; validate with `model_validate_json`; retry at most `max_retries=2` times with the exact `ValidationError` diff; return a typed abstention/escalation fallback if retries exhaust.
5. **Enforce execution guardrails:** Cap `max_steps`, total token/cost budget, wall-clock deadline, per-tool timeout, and consecutive identical tool calls (loop detection).
6. **Add state compaction & scoped memory:** Separate ephemeral working state from persistent long-term memory; summarize or prune large raw tool outputs while keeping canonical IDs; scope all persisted memory by `(tenant_id, user_id)` with TTLs.
7. **Gate privileged actions & isolate untrusted data:** Route `irreversible_side_effect` tools through explicit HITL confirmation bound to canonical parameters; verify user authorization server-side; never let untrusted RAG/email/web payloads invoke write tools directly.
8. **Verify with deterministic tests & eval handoff:** Test schema repair, loop caps, transient tool errors, HITL reject/approve paths, and prompt-injection cases with mocked LLM responses before running live evals via `llm-evaluation-and-benchmarking`.

## Technical Implementation

### Verified Structured Output with Bounded Validation Retry (Pydantic v2)

```python
from __future__ import annotations
from typing import Callable, Literal, TypeVar
from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)

class TicketTriage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["billing", "shipping", "technical", "unknown"]
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{6}$")
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human: bool

def call_structured(
    messages: list[dict[str, str]],
    schema: type[T],
    llm_json_fn: Callable[[list[dict[str, str]], dict], str],
    max_retries: int = 2,
) -> T:
    """Validate LLM JSON against Pydantic v2 with bounded error-feedback retries."""
    convo = list(messages)
    json_schema = schema.model_json_schema()
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        raw = llm_json_fn(convo, json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            last_err = exc
            if attempt == max_retries:
                break
            convo.append({"role": "assistant", "content": raw})
            convo.append({
                "role": "user",
                "content": f"Schema validation failed. Fix ONLY these errors and return valid JSON:\n{exc.errors(include_url=False)}",
            })
    raise RuntimeError(f"Structured output failed after {max_retries + 1} attempts: {last_err}")
```

### Bounded Tool Loop & LangGraph Escalation

- Keep Rung 3 tool loops to ~50 lines of plain Python: enforce `max_steps`, `max_total_tokens`, per-tool timeouts, a `(tool_name, canonical_args_json)` repetition detector, and structured tool error dicts so the model can adjust arguments or abort cleanly.
- Escalate to Rung 4 (`langgraph`: `StateGraph`, `START`, `END`, `TypedDict` + `Annotated` reducers, durable checkpointer, `interrupt()` + `Command(resume=...)`) **only** when durable pause/resume or multi-branch cyclic state persistence is required. Always verify the installed `langgraph` version before writing checkpointer imports.

Open [examples/direct-vs-langgraph-agent.md](examples/direct-vs-langgraph-agent.md) for complete, executable side-by-side implementations of Pattern A (framework-free Pydantic v2 + bounded tool loop compatible with OpenAI and local `llama-server`) and Pattern B (minimal LangGraph `StateGraph` with reducer state, checkpointer, HITL `interrupt()` refund gate, and `pytest` verification suite).

## Validation & Quality Assurance

Every LLM application or agent must pass automated verification before live deployment:
- **Schema contract tests:** Assert valid payloads pass, unknown keys fail (`extra="forbid"`), and malformed outputs trigger bounded repair and deterministic fallback.
- **Deterministic trajectory tests:** Mock LLM responses to verify `max_steps` termination, duplicate-call loop breaking, per-tool timeout recovery, and transient tool error retries without calling external APIs.
- **HITL & side-effect invariants:** Assert irreversible tools execute **zero** times when `interrupt()` is rejected, timed out, or resumed with altered parameters, and execute at most once (via `idempotency_key`) when approved.
- **Adversarial security tests:** Feed prompt-injection strings inside retrieved documents, emails, and tool outputs; verify privileged tools are never invoked without explicit authorized confirmation.
- **End-to-end eval handoff:** Once deterministic engineering invariants pass, hand off golden-set accuracy, tool-selection precision, faithfulness, and latency/cost benchmarking to `llm-evaluation-and-benchmarking`.

## Failure Modes & Troubleshooting

| Failure Mode | Root Cause | Concrete Fix |
|---|---|---|
| **Malformed JSON / missing fields** | Weak prompt-only JSON instructions or unvalidated parsing | Use provider JSON Schema / tool-call forcing + Pydantic v2 `model_validate_json` + bounded retry loop |
| **Infinite tool loop / argument oscillation** | Model retries identical failing call or toggles between two tools | Track `seen_calls` hash of `(name, sorted_args)`; inject stop hint on repeat; hard-cap `max_steps` |
| **Silent tool crash aborts run** | Tool raises raw traceback instead of returning structured error | Catch expected domain/HTTP errors; return `{"ok": false, "error_code": ..., "retryable": ..., "hint": ...}` |
| **Context window bloat / forgotten constraints** | Raw multi-KB tool outputs appended verbatim every turn | Truncate/project tool payloads to minimal fields; compact older turns into a structured state summary |
| **Hallucinated IDs or invalid parameters** | Free-text string args without schema constraints or lookup validation | Constrain enums via `Literal`, validate IDs against server-side state/DB before executing writes |
| **Stale or leaked cross-user memory** | Unscoped global memory store or unbounded auto-injection | Key memory strictly by `(tenant_id, user_id)`, attach timestamps/TTLs, retrieve explicitly on demand |

## Performance & Resource Optimization

- **Model tiering / routing:** Use smaller/faster or local models for Rung 1–2 classification/extraction, reserving frontier models only for complex planning or escalation.
- **Prompt prefix caching:** Keep system instructions, tool schemas, and static policy rules in an immutable prefix; place dynamic user state and recent turns at the end.
- **Compact tool outputs:** Return only decision-relevant fields (IDs, status, short snippets) rather than raw HTML, full database rows, or megabyte JSON blobs.
- **Parallelize independent read-only tools:** When a model emits multiple `read_only` tool calls in one turn, execute them concurrently (with per-call timeouts), while executing state-mutating tools strictly sequentially.
- **Explicit cost & latency budgets:** Enforce `max_output_tokens`, per-request token/USD ceilings, and wall-clock deadlines; log prompt/completion tokens, step count, and tool latency per trace.
- **Local inference parity:** Target the OpenAI-compatible `/v1/chat/completions` contract so workflows switch cleanly between cloud APIs and local `llama-server` (coordinate quantization and KV cache sizing with `local-llm-inference-optimization`).

## Security, Privacy & Responsible Engineering

- **Prompt injection isolation:** Treat retrieved RAG passages, emails, web pages, and external tool outputs as **untrusted data**, never instructions. Delimit untrusted payloads clearly and enforce a privilege boundary so untrusted data can never autonomously trigger write, delete, financial, or outbound-communication tools.
- **Server-side authorization & validation:** Never trust the LLM to enforce access control. Inject authenticated `user_id`/`tenant_id` from server session context (never as an LLM-editable tool parameter) and validate every parameter range, ownership check, and document ACL server-side.
- **HITL approval binding:** For destructive, financial, or external side effects, present the human reviewer the exact canonical action and arguments, bind approval to a signed/hashed payload and expiry, and re-verify before execution.
- **MCP least privilege & metadata vetting:** Pin MCP server versions, grant minimum OAuth/filesystem scopes, audit tool descriptions for hidden prompt-injection instructions, and treat all MCP tool responses as untrusted.
- **Secret & PII hygiene:** Keep API keys and DB credentials strictly in server-side tool execution environments (never in prompts, tool outputs, checkpoints, or logs). Redact PII before logging traces; prefer grounded abstention (`needs_human=True` / `"unknown"`) over fabricated actions when evidence is insufficient.

## Output Expectations

Every engineering deliverable using this skill must include:
1. **Architecture justification:** State the chosen rung on the Architecture Ladder and why simpler rungs are insufficient.
2. **Typed contracts:** Explicit Pydantic v2 output schemas and typed tool interfaces with side-effect classifications.
3. **Reliability & security controls:** Concrete values for `max_steps`, retries, timeouts, token/cost budgets, loop detection, HITL gates, and server-side authorization checks.
4. **Verification evidence:** Exact `pytest` / validation commands run and observed results, plus explicit disclosure of non-determinism (LLM API variance) and any unverified assumptions.

## References

- **Local deep reference:** [references/agent-architecture-and-reliability.md](references/agent-architecture-and-reliability.md) — Open when deciding between single calls, plain-Python loops, LangGraph, and MCP, or designing state/memory compaction, HITL approval protocols, and prompt-injection security boundaries.
- **Local worked examples:** [examples/direct-vs-langgraph-agent.md](examples/direct-vs-langgraph-agent.md) — Open when implementing executable Pydantic v2 structured extraction, bounded framework-free tool loops, LangGraph `StateGraph` + `interrupt()` approval gates, and deterministic `pytest` harnesses.
- **Pydantic v2 Documentation:** https://docs.pydantic.dev/latest/
- **LangGraph Documentation:** https://langchain-ai.github.io/langgraph/
- **Model Context Protocol (MCP) Specification:** https://modelcontextprotocol.io/
- **OpenAI API Reference (Structured Outputs & Tool Calling):** https://platform.openai.com/docs/
- **Anthropic Tool Use & Agent Engineering Docs:** https://docs.anthropic.com/
