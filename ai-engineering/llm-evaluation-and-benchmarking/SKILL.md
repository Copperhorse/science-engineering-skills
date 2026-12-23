---
name: llm-evaluation-and-benchmarking
description: Design fair, reproducible, task-specific evaluations for LLM applications, RAG answers, and agents. Use when building golden datasets, choosing between programmatic graders, reference metrics, LLM-as-a-judge, and human evaluation, measuring faithfulness, correctness, relevance, hallucination and abstention, tool-call accuracy, JSON/schema compliance, latency (TTFT, decode tok/s, p95), token usage, and cost per successful task, comparing models, prompts, or quantization levels with paired statistics (McNemar, paired bootstrap), estimating run-to-run variance (pass@k, pass^k), calibrating an LLM judge against human labels, or running single-variable ablations. Hand off retrieval-only metrics (Recall@K, NDCG) to retrieval-evaluation-and-reranking, classic classifier metrics to model-evaluation-and-threshold-optimization, and final methodology audits to scientific-methodology-reviewer.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: ai-engineering
---

# LLM Evaluation and Benchmarking

## 1. Purpose & Scope

Decide whether an LLM system is good enough for its job, and whether change A is actually better than change B. Measure that on **your task distribution**, with **deterministic checks first**, **calibrated judges second**, and **paired statistics** for every comparison. Public leaderboard scores do not stand in for task evaluation.

| When You Need To... | Hand Off To |
|---|---|
| Measure whether the right passages were retrieved (Recall@K, MRR, NDCG, RRF, rerankers) | `retrieval-evaluation-and-reranking` |
| Fix prompts, tool schemas, retries, agent state, or structured output plumbing | `llm-application-and-agent-engineering` |
| Choose GGUF quants, context size, or `llama-server` flags after quality-vs-speed results | `local-llm-inference-optimization` |
| Evaluate a non-generative classifier (thresholds, calibration, PR-AUC) | `model-evaluation-and-threshold-optimization` |
| Non-standard inference, power analysis, multi-arm corrections | `statistical-analysis` |
| Independent audit before publishing a benchmark or promoting a model | `scientific-methodology-reviewer` |

---

## 2. When to Activate

- Choosing between models, prompts, decoding settings, quantization levels, or RAG configurations.
- A stakeholder claims "model X is better" based on a handful of examples or a public leaderboard.
- Building a regression suite that gates prompt or model changes in CI.
- Introducing (or questioning) an LLM-as-a-judge.
- Agents complete tasks inconsistently and you need reliability, not just best-case, numbers.
- Reporting latency, token use, and cost alongside quality.

---

## 3. Prerequisites & Initial Inspection

1. **Define the task contract:** the input distribution, what counts as success per item (exact field values, a correct tool sequence, a grounded answer, a correct abstention), and which failures cost the most.
2. **Pull real traffic:** sample production or pilot logs (after PII redaction) to see actual input lengths, languages, edge cases, and failure clusters. Synthetic items are a supplement, not the core.
3. **Freeze the system under test:** model identifier and revision (or GGUF file hash), prompt template version, decoding parameters (temperature, top_p, max_tokens, seed if supported), retrieval index snapshot, and tool versions.
4. **Inspect the runtime:** hosted API (rate limits, model-version drift) vs. local server (hardware, quant, context size). Record it, because latency results only hold for that runtime.
5. **Check for contamination:** make sure golden items were not used as few-shot examples, prompt-tuning targets, or fine-tuning data.

---

## 4. Decision-Making Framework

### A. Grader Hierarchy (cheapest reliable grader first)

| Tier | Grader | Use When | Do Not Use When |
|---|---|---|---|
| 1 | **Programmatic:** JSON parse + Pydantic/JSON Schema, exact/normalized match, regex, unit tests / code execution, tool name + argument equality, citation-ID validity | The output has checkable structure or a verifiable answer | Open-ended prose quality |
| 2 | **Reference-based:** token-F1 / exact match on short spans, numeric tolerance | Short factual answers with a canonical form | Long-form answers. BLEU/ROUGE reward surface overlap and miss paraphrases and factual errors |
| 3 | **LLM-as-a-judge** with an anchored binary or 3-point rubric | Semantic criteria (faithfulness to context, rubric adherence) at scale, **after** calibration against humans | The judge is uncalibrated, from the same family as a contestant without a check, or asked for 1–10 scores |
| 4 | **Human evaluation:** blind side-by-side or rubric annotation with an agreement measure | Building the calibration set, high-stakes launches, subjective quality | As the only grader for large regression suites (too slow and costly) |

### B. Metric Selection by System Type

| System | Primary Quality Metrics | Operational Metrics |
|---|---|---|
| Structured extraction | Schema-valid rate, field-level exact/normalized accuracy, per-field F1 | p95 latency, tokens/request, retry rate |
| RAG question answering | Faithfulness (claims supported by retrieved context), answer correctness, citation precision, correct-abstention rate on unanswerable items | TTFT, p95 end-to-end, context tokens |
| Tool-using agent | Task success, tool-selection accuracy, argument accuracy, pass^k reliability, unsafe-action rate | Steps per task, cost per **successful** task |
| Code generation | pass@k with execution tests | Wall-clock time per solved task |
| Chat / open-ended | Pairwise win rate (with ties) from calibrated judge or humans | Tokens per answer (check for verbosity drift) |

### C. Choosing a Comparison Test

| Data Shape | Test |
|---|---|
| Same items, binary pass/fail for A and B | **McNemar** exact test on discordant pairs |
| Same items, continuous or ordinal scores | **Paired bootstrap** CI of the mean difference (or Wilcoxon signed-rank) |
| Multiple runs per item (stochastic decoding) | Average per item first, then a paired test across items, so items are not counted as replicates |
| Several variants against one baseline | Paired tests plus Holm correction |

Formulas, judge-bias controls, and agreement statistics are in [references/llm-eval-rubrics-and-judge-bias.md](references/llm-eval-rubrics-and-judge-bias.md). Open it before designing a judge rubric or reporting a significance claim.

---

## 5. Step-by-Step Workflow

1. **Write the success definition** per item type (Section 3.1), including abstention behavior for unanswerable inputs.
2. **Build the golden set** (version it in git or DVC):
   - Stratify: common cases (~60%), hard or rare cases (~25%), adversarial items such as prompt injection, malformed input, and out-of-scope requests (~15%), plus unanswerable items for RAG.
   - Size: ~100 items catches only large regressions. Detecting a few-point difference in pass rate typically needs hundreds to thousands of paired items, depending on how often the variants disagree (see the power note in the reference). Do a power check with `statistical-analysis` when the expected effect is small.
   - Store `id`, `input`, `reference` (or rubric), `stratum`, and `tags`.
3. **Implement Tier-1 graders first.** Many "quality" problems turn out to be schema violations or wrong tool arguments.
4. **Add a judge only for criteria Tier 1 cannot check.** Calibrate it on 50–200 human-labeled items. Require agreement (Cohen's κ ≥ ~0.6, or macro-F1 vs. humans reported) before trusting it, and re-check after changing the judge model or prompt.
5. **Run with fixed settings:** identical prompts, decoding parameters, context, and retrieval snapshot across variants. For stochastic settings, run `n ≥ 3` samples per item.
6. **Change one variable per ablation** (model, prompt, retrieval, or quant). Changing several at once makes the gain unattributable.
7. **Compute paired statistics** and per-stratum breakdowns. Report CIs, not only means.
8. **Inspect failures by hand:** read at least 20 failing items per variant and label the failure modes.
9. **Report** quality, reliability, latency, tokens, and cost together, then hand off to `scientific-methodology-reviewer` for promotion decisions.

**Completion criteria:** the golden set is versioned, graders are validated, the comparison has paired CIs, failure modes are categorized, and limitations are listed.

---

## 6. Technical Implementation

A complete stdlib-only harness (schema checks, tool-call accuracy, citation grounding, latency/cost summary, McNemar, paired bootstrap) is in [examples/llm-eval-harness.md](examples/llm-eval-harness.md). Open it when you need runnable code.

Core patterns:

```python
import json
from pydantic import BaseModel, ValidationError  # Pydantic v2

class Invoice(BaseModel):
    vendor: str
    total: float
    currency: str

def grade_extraction(raw: str, ref: dict) -> dict:
    """Tier-1 grader: schema validity plus field-level accuracy."""
    try:
        obj = Invoice.model_validate_json(raw)
    except ValidationError:
        return {"schema_valid": False, "field_acc": 0.0}
    got = obj.model_dump()
    fields = ref.keys()
    correct = sum(
        abs(got[f] - ref[f]) <= 0.01 if isinstance(ref[f], float)
        else str(got[f]).strip().lower() == str(ref[f]).strip().lower()
        for f in fields
    )
    return {"schema_valid": True, "field_acc": correct / len(fields)}

def grade_tool_call(pred: dict, ref: dict) -> dict:
    """Separate selection errors from argument errors; they need different fixes."""
    name_ok = pred.get("name") == ref["name"]
    args_ok = name_ok and pred.get("arguments") == ref["arguments"]
    return {"tool_selection": name_ok, "tool_args": args_ok}
```

Judge prompt pattern (pairwise, position-swapped):

```text
You are grading whether ANSWER is fully supported by CONTEXT.
Return JSON: {"supported": "yes" | "partial" | "no", "unsupported_claims": [..]}
Rules: a claim is supported only if CONTEXT states it or directly entails it.
Do not use outside knowledge. Length and style are irrelevant.
```

For pairwise preference, run every comparison twice with A/B order swapped. Count a win only when both orders agree, and treat disagreement as a tie.

Latency measurement for streaming endpoints: record request start → first token (TTFT), and first → last token divided by output tokens (time per output token). Discard warmup requests and report p50 and p95 over ≥ 50 requests at the target concurrency.

---

## 7. Validation & Quality Assurance

- **Grader unit tests:** each grader passes on known-good outputs and fails on known-bad ones, including near misses (correct value, wrong type; right tool, wrong argument).
- **Judge calibration report:** κ or macro-F1 vs. humans, the confusion matrix, and a position-swap consistency rate.
- **Variance check:** rerun the baseline twice with identical settings. A "gain" smaller than this run-to-run spread is noise.
- **Stratum check:** an aggregate improvement must not hide a regression in the adversarial or unanswerable stratum.
- **Contamination check:** confirm no golden item appears in prompts, few-shot examples, or tuning data.
- **Reproducibility:** log model revision, prompt hash, decoding parameters, dataset version, and raw outputs for every run.

---

## 8. Failure Modes & Troubleshooting

| Symptom | Likely Cause | Diagnostic / Fix |
|---|---|---|
| Judge prefers longer answers | Verbosity bias | Add "length is irrelevant" to the rubric, compare length-matched pairs, regress score on length |
| Win rate flips when A/B order flips | Position bias | Always swap order; count only order-consistent wins |
| New model "wins" but only with its own family as judge | Self-preference bias | Use a judge from a different family, or human-calibrate |
| +2% gain disappears on rerun | Sampling noise, small n | Multiple samples per item, paired CI, larger set |
| Scores drift over weeks with no code change | Hosted model version changed | Pin dated model IDs; rerun the baseline on every eval |
| High faithfulness, low correctness | Retrieval returned wrong-but-consistent context | Hand off to `retrieval-evaluation-and-reranking` |
| Agent succeeds 80% of the time, users report flakiness | Single-run pass@1 hides inconsistency | Report pass^k (all k trials succeed) |
| JSON failures only on long inputs | Truncation from `max_tokens` or the context limit | Log `finish_reason`; stratify by input length |

---

## 9. Performance & Resource Optimization

- Run Tier-1 graders on every commit, and judge or human evaluation on release candidates only.
- Cache model outputs keyed by (model revision, prompt hash, input hash, decoding parameters) so grader changes don't force regeneration.
- Use a small, calibrated local judge for bulk screening and escalate disagreements to a stronger judge or a human.
- On local hardware, measure quality **and** speed for each quant (`Q4_K_M` vs `Q5_K_M` vs `Q8_0`). Smaller quants are faster but can lose accuracy on structured output, so let measurements decide.
- Cost per successful task = total spend ÷ successful tasks. Cheap models with many retries can cost more per success than an expensive model.

---

## 10. Security, Privacy & Responsible Engineering

- Redact PII and secrets from golden sets drawn from production logs. Restrict access to raw outputs.
- Include prompt-injection and data-exfiltration items in the adversarial stratum, and score unsafe tool actions as hard failures.
- Treat model outputs under evaluation as untrusted: never `eval()` them. Run generated code in a sandbox with time and memory limits.
- Report subgroup or language-stratum performance when the system serves diverse users.
- Do not publish benchmark claims without the dataset version, settings, and variance.

---

## 11. Output Expectations

Deliver:
1. **Eval spec:** task contract, success criteria, strata, grader per criterion.
2. **Versioned golden dataset** and grader code with unit tests.
3. **Judge calibration report** (if a judge is used).
4. **Results table:** per variant and per stratum, with quality metrics plus 95% CIs, pass^k where relevant, p50/p95 latency, tokens, and cost per successful task.
5. **Paired comparison:** McNemar or paired bootstrap result, effect size, and win/tie/loss counts.
6. **Failure-mode analysis** with example IDs.
7. **Limitations:** set size, coverage gaps, judge residual bias, runtime specificity.

---

## 12. References

- [references/llm-eval-rubrics-and-judge-bias.md](references/llm-eval-rubrics-and-judge-bias.md): open when designing rubrics, calibrating judges, computing agreement, or choosing a paired test.
- [examples/llm-eval-harness.md](examples/llm-eval-harness.md): open when implementing the harness or comparing two variants.
- Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, arXiv:2306.05685 (position, verbosity, and self-enhancement biases).
- Chen et al. (2021), *Evaluating Large Language Models Trained on Code*, arXiv:2107.03374 (unbiased pass@k estimator).
- Yao et al. (2024), *τ-bench*, arXiv:2406.12045 (pass^k reliability metric for agents).
- OpenAI Evals: https://github.com/openai/evals
- Pydantic v2 validation: https://docs.pydantic.dev/latest/
- SciPy `binomtest` (exact McNemar via discordant pairs): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
