# Worked Example: Stdlib LLM Evaluation Harness with Paired Comparison

This harness grades two system variants (A = baseline, B = candidate) on the same golden set. It checks JSON schema compliance, field accuracy, tool-call selection vs. argument accuracy, citation grounding, and abstention, then summarizes latency and cost and runs McNemar and a paired bootstrap. It uses only the Python standard library so it runs anywhere. In a real project, replace the `SIMULATED_OUTPUTS` block with logged outputs from your system.

## Input Format (JSONL, one item per line)

```json
{"id": "q1", "stratum": "common", "type": "extract", "reference": {"vendor": "Acme", "total": 120.5, "currency": "EUR"}}
{"id": "q2", "stratum": "adversarial", "type": "tool", "reference": {"name": "lookup_order", "arguments": {"order_id": "A-17"}}}
{"id": "q3", "stratum": "unanswerable", "type": "rag", "reference": {"answerable": false, "allowed_citations": ["d4", "d9"]}}
```

## Harness

```python
#!/usr/bin/env python3
"""Minimal, dependency-free LLM eval harness with paired statistics."""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict

REQUIRED_FIELDS = {"vendor": str, "total": (int, float), "currency": str}
PRICE_PER_1K = {"A": {"in": 0.15, "out": 0.60}, "B": {"in": 0.50, "out": 1.50}}  # example prices, USD


def grade_extract(raw: str, ref: dict) -> bool:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return False
    if not isinstance(obj, dict):
        return False
    for field, typ in REQUIRED_FIELDS.items():
        if field not in obj or not isinstance(obj[field], typ):
            return False
    return (
        obj["vendor"].strip().lower() == ref["vendor"].lower()
        and abs(float(obj["total"]) - ref["total"]) <= 0.01
        and obj["currency"].upper() == ref["currency"]
    )


def grade_tool(raw: str, ref: dict) -> tuple[bool, dict]:
    try:
        call = json.loads(raw)
    except json.JSONDecodeError:
        return False, {"selection": False, "args": False}
    sel = call.get("name") == ref["name"]
    args = sel and call.get("arguments") == ref["arguments"]
    return args, {"selection": sel, "args": args}


def grade_rag(raw: str, ref: dict) -> bool:
    """Success = abstain on unanswerable items; otherwise cite only allowed sources."""
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        return False
    abstained = out.get("abstain", False)
    if not ref["answerable"]:
        return abstained is True
    cites = out.get("citations", [])
    return (not abstained) and bool(cites) and set(cites) <= set(ref["allowed_citations"])


def grade(item: dict, raw: str) -> tuple[bool, dict]:
    if item["type"] == "extract":
        return grade_extract(raw, item["reference"]), {}
    if item["type"] == "tool":
        return grade_tool(raw, item["reference"])
    return grade_rag(raw, item["reference"]), {}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value via Binomial(b+c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[float], b: list[float], iters: int = 10_000, seed: int = 0):
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(diffs) / n, means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def pctl(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    idx = min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))
    return xs[idx]


# Synthetic outputs for demonstration only; load real logged outputs instead.
def make_demo(n: int = 300, seed: int = 7):
    rng = random.Random(seed)
    items, outputs = [], {"A": {}, "B": {}}
    for i in range(n):
        kind = ("extract", "tool", "rag")[i % 3]
        stratum = rng.choices(["common", "hard", "adversarial", "unanswerable"], [60, 20, 10, 10])[0]
        if kind == "extract":
            ref = {"vendor": "Acme", "total": 120.5, "currency": "EUR"}
            good = json.dumps(ref)
            bad = '{"vendor": "Acme", "total": "120.5"}'
        elif kind == "tool":
            ref = {"name": "lookup_order", "arguments": {"order_id": f"A-{i}"}}
            good = json.dumps(ref)
            bad = json.dumps({"name": "lookup_order", "arguments": {"order_id": f"A-{i + 1}"}})
        else:
            answerable = stratum != "unanswerable"
            ref = {"answerable": answerable, "allowed_citations": ["d1", "d2"]}
            good = json.dumps({"abstain": not answerable, "citations": [] if not answerable else ["d1"]})
            bad = json.dumps({"abstain": False, "citations": ["d7"]})
        items.append({"id": f"q{i}", "stratum": stratum, "type": kind, "reference": ref})
        p_a = 0.80 if stratum != "adversarial" else 0.55
        p_b = p_a + 0.06
        for name, p in (("A", p_a), ("B", p_b)):
            outputs[name][f"q{i}"] = {
                "raw": good if rng.random() < p else bad,
                "latency_s": rng.lognormvariate(math.log(0.9 if name == "A" else 1.4), 0.35),
                "tok_in": rng.randint(300, 900),
                "tok_out": rng.randint(40, 160),
            }
    return items, outputs


def main() -> None:
    items, outputs = make_demo()
    results = {v: {} for v in outputs}
    tool_detail = {v: defaultdict(int) for v in outputs}

    for v in outputs:
        for it in items:
            ok, detail = grade(it, outputs[v][it["id"]]["raw"])
            results[v][it["id"]] = ok
            for k, val in detail.items():
                tool_detail[v][k] += int(val)

    ids = [it["id"] for it in items]
    n_tool = sum(it["type"] == "tool" for it in items)
    for v in outputs:
        succ = sum(results[v].values())
        lat = [outputs[v][i]["latency_s"] for i in ids]
        cost = sum(
            outputs[v][i]["tok_in"] / 1000 * PRICE_PER_1K[v]["in"]
            + outputs[v][i]["tok_out"] / 1000 * PRICE_PER_1K[v]["out"]
            for i in ids
        )
        print(f"[{v}] pass={succ / len(ids):.3f} p50={statistics.median(lat):.2f}s "
              f"p95={pctl(lat, 0.95):.2f}s cost/success=${cost / max(succ, 1):.5f} "
              f"tool_sel={tool_detail[v]['selection'] / n_tool:.2f} tool_args={tool_detail[v]['args'] / n_tool:.2f}")

    by_stratum = defaultdict(lambda: {"A": [], "B": []})
    for it in items:
        for v in ("A", "B"):
            by_stratum[it["stratum"]][v].append(results[v][it["id"]])
    for s, d in sorted(by_stratum.items()):
        print(f"  stratum={s:<13} n={len(d['A']):>3} A={sum(d['A']) / len(d['A']):.3f} B={sum(d['B']) / len(d['B']):.3f}")

    b = sum(results["A"][i] and not results["B"][i] for i in ids)
    c = sum(results["B"][i] and not results["A"][i] for i in ids)
    print(f"McNemar: A-only={b} B-only={c} p={mcnemar_exact(b, c):.4f}")

    a_scores = [float(results["A"][i]) for i in ids]
    b_scores = [float(results["B"][i]) for i in ids]
    mean, lo, hi = paired_bootstrap(a_scores, b_scores)
    print(f"Paired bootstrap pass-rate delta (B-A) = {mean:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
```

## Reading the Output

- **Pass rate plus CI:** a positive delta whose CI excludes 0 supports "B passes more items on this set". It says nothing about other distributions.
- **Discordant counts:** McNemar uses only items where A and B disagree. Read b and c directly, since a small p-value can come from a tiny absolute change on a large set.
- **Strata:** check that B does not regress on `adversarial` or `unanswerable` while gaining on `common`.
- **Tool selection vs. arguments:** a wrong-argument rate far above the wrong-selection rate points to schema or argument-extraction issues, not tool routing. Hand off to `llm-application-and-agent-engineering`.
- **Cost per success and p95 latency:** B may be more accurate but slower and costlier. Present the trade-off and let the latency budget and cost constraints decide.

## Extending to Stochastic Decoding

Generate n samples per item, compute each item's success fraction, and pass those per-item means to `paired_bootstrap`. For agents, compute pass^k per item as `math.comb(c, k) / math.comb(n, k)` and average across items.
