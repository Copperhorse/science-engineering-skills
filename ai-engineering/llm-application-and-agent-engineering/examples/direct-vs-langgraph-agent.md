# Worked Examples: Direct Framework-Free Agent vs. Minimal LangGraph HITL Agent

Side-by-side executable Python 3.11+ implementations demonstrating when to stay framework-free (Pattern A: Rung 1–3) and when to adopt LangGraph (Pattern B: Rung 4 with durable pause/resume HITL approval).

Check local package versions before running live integrations:

```bash
python --version
python -c "import pydantic; print('pydantic:', pydantic.__version__)"
python -c "import openai; print('openai:', openai.__version__)"          # optional for live API / llama-server
python -c "import langgraph; print('langgraph:', langgraph.__version__)" # required for Pattern B
```

---

## Pattern A: Framework-Free Structured Extraction & Bounded Tool-Calling Loop

**Why Rung 1–3 (no LangChain/LangGraph):** The task runs synchronously inside a single request, requires strict Pydantic v2 output validation, calls read-only lookup tools dynamically up to `max_steps`, and needs zero cross-process pause/resume persistence. Plain Python keeps control flow transparent, testable, and trivial to debug.

```python
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# 1. Typed Output & Tool Contracts (Pydantic v2)
# ---------------------------------------------------------------------------

class SupportResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{6}$")
    category: Literal["shipping_delay", "damaged_item", "billing", "unknown"]
    summary: str = Field(min_length=5, max_length=400)
    recommended_action: Literal["inform_customer", "escalate_to_human"]
    confidence: float = Field(ge=0.0, le=1.0)


class LookupOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD-\d{6}$")


# ---------------------------------------------------------------------------
# 2. Structured Generation with Bounded Validation-Error Retries (Rung 1)
# ---------------------------------------------------------------------------

def extract_structured(
    messages: list[dict[str, str]],
    schema: type[T],
    complete_json: Callable[[list[dict[str, str]], dict[str, Any]], str],
    max_retries: int = 2,
) -> T:
    """Enforce Pydantic v2 schema with bounded repair retries."""
    convo = list(messages)
    json_schema = schema.model_json_schema()
    last_error: ValidationError | None = None

    for attempt in range(max_retries + 1):
        raw = complete_json(convo, json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            last_error = exc
            if attempt == max_retries:
                break
            convo.append({"role": "assistant", "content": raw})
            convo.append({
                "role": "user",
                "content": (
                    "Your JSON violated the required schema. Return ONLY corrected JSON "
                    f"fixing these validation errors:\n{exc.errors(include_url=False)}"
                ),
            })

    raise RuntimeError(f"Schema validation failed after {max_retries + 1} attempts: {last_error}")


# ---------------------------------------------------------------------------
# 3. Bounded Plain-Python Tool-Calling Loop (Rung 3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class ModelTurn:
    content: str | None
    tool_calls: list[ToolCall]
    total_tokens: int


class ChatModel(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn: ...


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, str], dict[str, Any]]  # (validated_args, auth_user_id)
    timeout_s: float = 5.0

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


@dataclass
class RunBudget:
    max_steps: int = 5
    max_tokens: int = 8_000
    max_wall_seconds: float = 20.0
    max_consecutive_tool_errors: int = 2
    tokens_used: int = 0
    seen_calls: set[tuple[str, str]] = field(default_factory=set)
    consecutive_errors: int = 0


def _execute_tool_safely(
    spec: ToolSpec,
    raw_args: str,
    auth_user_id: str,
) -> dict[str, Any]:
    """Validate arguments strictly, enforce timeout, return structured error on failure."""
    try:
        validated = spec.args_model.model_validate_json(raw_args)
    except ValidationError as exc:
        return {
            "ok": False,
            "error_code": "INVALID_ARGUMENTS",
            "retryable": False,
            "hint": str(exc.errors(include_url=False)),
        }

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(spec.handler, validated, auth_user_id)
        try:
            return future.result(timeout=spec.timeout_s)
        except FuturesTimeout:
            return {
                "ok": False,
                "error_code": "TOOL_TIMEOUT",
                "retryable": True,
                "hint": f"Tool '{spec.name}' exceeded {spec.timeout_s}s timeout.",
            }
        except Exception as exc:  # narrow domain exceptions in production handlers
            return {
                "ok": False,
                "error_code": "TOOL_RUNTIME_ERROR",
                "retryable": False,
                "hint": f"Tool failed safely: {type(exc).__name__}",
            }


def run_bounded_agent(
    model: ChatModel,
    tools: dict[str, ToolSpec],
    system_prompt: str,
    user_message: str,
    auth_user_id: str,  # injected from authenticated session, never LLM-editable
    budget: RunBudget | None = None,
) -> dict[str, Any]:
    budget = budget or RunBudget()
    started = time.monotonic()
    tool_schemas = [spec.to_openai_tool() for spec in tools.values()]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    for step in range(1, budget.max_steps + 1):
        if time.monotonic() - started > budget.max_wall_seconds:
            return {"status": "fallback", "reason": "wall_clock_budget_exceeded", "steps": step - 1}
        if budget.tokens_used >= budget.max_tokens:
            return {"status": "fallback", "reason": "token_budget_exceeded", "steps": step - 1}

        turn = model.complete(messages=messages, tools=tool_schemas)
        budget.tokens_used += turn.total_tokens

        if not turn.tool_calls:
            return {
                "status": "completed",
                "content": turn.content or "",
                "steps": step,
                "tokens_used": budget.tokens_used,
            }

        messages.append({
            "role": "assistant",
            "content": turn.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                for tc in turn.tool_calls
            ],
        })

        for tc in turn.tool_calls:
            spec = tools.get(tc.name)
            if spec is None:
                result = {
                    "ok": False,
                    "error_code": "UNKNOWN_TOOL",
                    "retryable": False,
                    "hint": f"Unknown tool '{tc.name}'. Available: {sorted(tools)}",
                }
            else:
                try:
                    canonical = json.dumps(json.loads(tc.arguments_json), sort_keys=True)
                except json.JSONDecodeError:
                    canonical = tc.arguments_json.strip()

                call_key = (tc.name, canonical)
                if call_key in budget.seen_calls:
                    result = {
                        "ok": False,
                        "error_code": "DUPLICATE_TOOL_CALL",
                        "retryable": False,
                        "hint": "Identical tool call already executed. Synthesize an answer or escalate.",
                    }
                else:
                    budget.seen_calls.add(call_key)
                    result = _execute_tool_safely(spec, tc.arguments_json, auth_user_id)

            if result.get("ok") is False:
                budget.consecutive_errors += 1
            else:
                budget.consecutive_errors = 0

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            })

            if budget.consecutive_errors >= budget.max_consecutive_tool_errors:
                return {
                    "status": "fallback",
                    "reason": "consecutive_tool_errors",
                    "steps": step,
                    "tokens_used": budget.tokens_used,
                }

    return {
        "status": "fallback",
        "reason": "max_steps_exceeded",
        "steps": budget.max_steps,
        "tokens_used": budget.tokens_used,
    }
```

### Connecting Pattern A to OpenAI Cloud OR Local `llama-server`

```python
from openai import OpenAI

# Works identically for OpenAI cloud or local llama.cpp llama-server:
# client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-no-key")
def make_openai_json_completer(client: OpenAI, model: str):
    def _complete(messages: list[dict[str, str]], json_schema: dict[str, Any]) -> str:
        # Note: OpenAI strict: true restricts optional defaults and some JSON Schema
        # keywords (e.g., pattern/minimum/maximum). Using strict: False here keeps
        # full Pydantic JSON Schema portability across OpenAI and llama-server,
        # while Pydantic v2 model_validate_json enforces every constraint server-side.
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=512,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": json_schema,
                    "strict": False,
                },
            },
        )
        return resp.choices[0].message.content or "{}"
    return _complete
```

---

## Pattern B: Minimal LangGraph `StateGraph` with Checkpointer & HITL Approval Gate

**Why Rung 4 (LangGraph) is justified here:** Issuing a high-value customer refund is an irreversible financial side effect (Tier 2). The workflow must look up order facts, enforce server-side policy limits, **pause durably** awaiting an authorized human reviewer (`interrupt()`), survive process restarts via a checkpointer, bind approval to canonical frozen parameters, and execute an idempotent refund only on explicit approval.

> **Checkpointer note:** `MemorySaver` is used below for self-contained local tests only. In production, swap in a persistent checkpointer (`SqliteSaver` or `PostgresSaver`) and verify exact import paths for your installed `langgraph` version.

```python
from __future__ import annotations

import hashlib
import json
import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class RefundState(TypedDict):
    request_id: str
    auth_user_id: str          # server-verified customer identity
    order_id: str
    requested_cents: int
    order_total_cents: int
    idempotency_key: str
    approval_digest: str
    decision: Literal["pending", "approved", "rejected", "policy_blocked"]
    refund_status: str
    audit_log: Annotated[list[str], operator.add]


def _canonical_digest(order_id: str, cents: int, idem_key: str) -> str:
    payload = json.dumps(
        {"order_id": order_id, "amount_cents": cents, "idempotency_key": idem_key},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# Deterministic domain adapters (inject real DB/payment clients in production)
ORDER_DB = {"ORD-100042": {"owner_id": "usr_7", "total_cents": 15_000, "refundable": True}}
PROCESSED_IDEM_KEYS: dict[str, dict[str, Any]] = {}


def verify_order_and_policy(state: RefundState) -> dict[str, Any]:
    """Server-side ownership, bounds, and policy verification."""
    order = ORDER_DB.get(state["order_id"])
    if not order or order["owner_id"] != state["auth_user_id"]:
        return {
            "decision": "policy_blocked",
            "refund_status": "blocked_unauthorized_or_missing_order",
            "audit_log": ["policy_check: blocked (missing or ownership mismatch)"],
        }
    if not (0 < state["requested_cents"] <= order["total_cents"]):
        return {
            "decision": "policy_blocked",
            "refund_status": "blocked_invalid_amount",
            "audit_log": ["policy_check: blocked (amount out of bounds)"],
        }

    idem_key = f"refund:{state['order_id']}:{state['request_id']}"
    digest = _canonical_digest(state["order_id"], state["requested_cents"], idem_key)
    return {
        "order_total_cents": order["total_cents"],
        "idempotency_key": idem_key,
        "approval_digest": digest,
        "decision": "pending",
        "audit_log": [f"policy_check: eligible digest={digest}"],
    }


def route_after_policy(state: RefundState) -> Literal["human_approval", "end"]:
    return "human_approval" if state["decision"] == "pending" else "end"


def human_approval(state: RefundState) -> dict[str, Any]:
    """Durable HITL gate bound to frozen canonical refund parameters."""
    review = interrupt({
        "action": "issue_refund",
        "order_id": state["order_id"],
        "amount_cents": state["requested_cents"],
        "idempotency_key": state["idempotency_key"],
        "approval_digest": state["approval_digest"],
        "instruction": "Reply with {'decision': 'approve'|'reject', 'reviewer_id': str, 'digest': str}",
    })

    if (
        isinstance(review, dict)
        and review.get("decision") == "approve"
        and review.get("reviewer_id")
        and review.get("digest") == state["approval_digest"]
    ):
        return {
            "decision": "approved",
            "audit_log": [f"hitl: approved by {review['reviewer_id']} digest={state['approval_digest']}"],
        }

    return {
        "decision": "rejected",
        "refund_status": "cancelled_by_reviewer_or_digest_mismatch",
        "audit_log": ["hitl: rejected or invalid digest"],
    }


def route_after_hitl(state: RefundState) -> Literal["execute_refund", "end"]:
    return "execute_refund" if state["decision"] == "approved" else "end"


def execute_refund(state: RefundState) -> dict[str, Any]:
    """Execute idempotent payment refund with bounded transient retry."""
    key = state["idempotency_key"]
    if key in PROCESSED_IDEM_KEYS:
        return {
            "refund_status": f"already_processed:{PROCESSED_IDEM_KEYS[key]['tx_id']}",
            "audit_log": [f"payment: idempotent replay key={key}"],
        }

    # Verify digest has not been tampered with between pause and execution
    expected = _canonical_digest(state["order_id"], state["requested_cents"], key)
    if expected != state["approval_digest"]:
        return {
            "refund_status": "aborted_digest_mismatch",
            "audit_log": ["payment: aborted due to parameter tamper check"],
        }

    tx_id = f"tx_{expected[:8]}"
    PROCESSED_IDEM_KEYS[key] = {"tx_id": tx_id, "cents": state["requested_cents"]}
    return {
        "refund_status": f"refunded:{tx_id}",
        "audit_log": [f"payment: issued {state['requested_cents']}c tx={tx_id}"],
    }


def build_refund_graph(checkpointer=None):
    graph = StateGraph(RefundState)
    graph.add_node("verify_order_and_policy", verify_order_and_policy)
    graph.add_node("human_approval", human_approval)
    graph.add_node("execute_refund", execute_refund)

    graph.add_edge(START, "verify_order_and_policy")
    graph.add_conditional_edges(
        "verify_order_and_policy",
        route_after_policy,
        {"human_approval": "human_approval", "end": END},
    )
    graph.add_conditional_edges(
        "human_approval",
        route_after_hitl,
        {"execute_refund": "execute_refund", "end": END},
    )
    graph.add_edge("execute_refund", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())
```

---

## Deterministic `pytest` Verification Patterns (Zero Live API Calls)

```python
def test_structured_extraction_repairs_invalid_json():
    responses = iter([
        '{"order_id": "BAD", "category": "shipping_delay", "summary": "Late", "recommended_action": "inform_customer", "confidence": 0.9}',
        '{"order_id": "ORD-100042", "category": "shipping_delay", "summary": "Package delayed in transit", "recommended_action": "inform_customer", "confidence": 0.9}',
    ])
    result = extract_structured(
        messages=[{"role": "user", "content": "Order ORD-100042 is late"}],
        schema=SupportResolution,
        complete_json=lambda _msgs, _schema: next(responses),
        max_retries=2,
    )
    assert result.order_id == "ORD-100042"
    assert result.category == "shipping_delay"


def test_langgraph_hitl_blocks_refund_until_digest_verified_approval():
    app = build_refund_graph()
    config = {"configurable": {"thread_id": "req-42"}}
    initial: RefundState = {
        "request_id": "req-42",
        "auth_user_id": "usr_7",
        "order_id": "ORD-100042",
        "requested_cents": 5_000,
        "order_total_cents": 0,
        "idempotency_key": "",
        "approval_digest": "",
        "decision": "pending",
        "refund_status": "",
        "audit_log": [],
    }
    paused = app.invoke(initial, config=config)
    assert paused["decision"] == "pending"
    assert "refund:ORD-100042:req-42" not in PROCESSED_IDEM_KEYS

    digest = paused["approval_digest"]
    resumed = app.invoke(
        Command(resume={"decision": "approve", "reviewer_id": "ops_1", "digest": digest}),
        config=config,
    )
    assert resumed["decision"] == "approved"
    assert resumed["refund_status"].startswith("refunded:")
```
