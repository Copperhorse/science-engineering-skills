# LLM Evaluation: Rubrics, Judge Bias, Agreement, and Paired Statistics

Open this reference when designing a judge rubric, calibrating a judge against humans, computing inter-annotator agreement, estimating pass@k / pass^k, or choosing and reporting a paired significance test.

---

## 1. Rubric Design

**Prefer binary or anchored 3-point scales.** Judges and humans agree far less on 1–10 scales, because the midpoints have no shared meaning.

| Criterion | Scale | Anchors |
|---|---|---|
| Faithfulness | yes / partial / no | yes = every factual claim is stated in or directly entailed by the context; partial = at least one unsupported minor claim; no = a central claim is unsupported or contradicted |
| Correctness (vs. reference) | correct / partially correct / incorrect | correct = semantically equivalent to the reference on every required element |
| Relevance | relevant / partially / irrelevant | Does it answer the question asked, not a neighbouring one? |
| Abstention | correct abstain / wrong abstain / wrong answer | For unanswerable items, abstaining is the success case |

Rubric rules:
- Ask the judge for **evidence before the verdict** (quote the unsupported claim), and keep the verdict in a parseable JSON field.
- Judge **one criterion per call** when criteria interact. Combined rubrics blur them.
- Tell the judge explicitly that length, tone, and formatting are irrelevant unless they are the criterion.
- Give the judge the **context** for faithfulness and the **reference** for correctness. Never ask it to rely on its own knowledge.

---

## 2. Known LLM-as-a-Judge Biases and Controls

Documented in Zheng et al. (2023), arXiv:2306.05685, among others.

| Bias | Description | Control |
|---|---|---|
| Position bias | Prefers the first (or second) answer in pairwise prompts | Evaluate both orders; win only if consistent; report the consistency rate |
| Verbosity bias | Prefers longer answers | Rubric instruction; length-matched subsets; regress verdict on length difference |
| Self-preference | Prefers outputs from its own model family | Use a different-family judge or human calibration; report judge identity |
| Rubric drift | Verdicts change with judge model version or prompt edits | Pin judge model ID; re-run the calibration set on any judge change |
| Leniency / sycophancy | Accepts confident but wrong answers | Provide the reference; include known-wrong confident answers in calibration |
| Limited reasoning | Fails on maths/code correctness | Use execution or programmatic checks instead |

---

## 3. Agreement Statistics

**Cohen's κ** (two raters, categorical):

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

- $p_o$: observed agreement proportion.
- $p_e = \sum_c p_{1c}\,p_{2c}$: chance agreement from each rater's marginal label frequencies.
- Interpretation (Landis & Koch convention, a rough guide): 0.41–0.60 moderate, 0.61–0.80 substantial, > 0.80 almost perfect.
- Caveat: κ is depressed when one class dominates (prevalence paradox). Also report raw agreement, per-class precision/recall of the judge against humans, and the confusion matrix.

**Fleiss' κ** extends this to more than two raters with a fixed number of ratings per item. **Krippendorff's α** handles missing ratings and ordinal or interval data. For ordinal 3-point scales, a weighted κ (linear or quadratic weights) credits near misses.

**Calibration protocol:**
1. Draw 50–200 items stratified by expected difficulty and by verdict class.
2. Get two independent human labels per item and adjudicate disagreements. Compute human-human κ, which is the ceiling a judge can reasonably reach.
3. Compute judge-vs-adjudicated κ and the confusion matrix.
4. Accept the judge if its agreement approaches the human-human level and it shows no systematic error on a critical class (for example, missing unsupported claims).

---

## 4. Reliability Metrics for Stochastic Systems

**pass@k** (probability that at least one of k samples succeeds). The unbiased estimator from n ≥ k samples with c successes (Chen et al., 2021):

$$\text{pass@}k = \mathbb{E}_{\text{items}}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$$

Use it when a downstream verifier can pick a correct sample (for example, unit tests for code).

**pass^k** (probability that all k independent trials succeed; Yao et al., 2024, τ-bench). Estimated per item as $\binom{c}{k}/\binom{n}{k}$, then averaged. Use it for agents and user-facing systems with no verifier, where consistency matters. pass^k falls quickly as k grows when per-trial success is below ~95%.

Report pass@1 plus pass^k for k ∈ {2, 4, 8} for agents.

---

## 5. Paired Comparison Tests

Always compare variants on the **same items**. Paired designs remove between-item difficulty variance and need far fewer items than unpaired ones.

### McNemar (binary outcome per item)

Let b = items A passes and B fails, c = items B passes and A fails. Under H₀ (equal pass rates), b ~ Binomial(b + c, 0.5).

- Exact test: `scipy.stats.binomtest(b, b + c, 0.5).pvalue`. Use the exact test whenever b + c < ~25.
- Chi-square approximation with continuity correction: $\chi^2 = (|b - c| - 1)^2 / (b + c)$, 1 degree of freedom.
- Effect size: report the pass-rate difference $(c - b)/n$ with a CI, plus b and c themselves. A significant result driven by 3 vs. 15 discordant items out of 1,000 is a small absolute change.

### Paired bootstrap (continuous or ordinal scores)

1. Compute per-item differences $d_i = s_i^B - s_i^A$ (average over repeated samples per item first).
2. Resample items with replacement B = 10,000 times and compute the mean $\bar d^*$ each time.
3. Take the 2.5th and 97.5th percentiles as the 95% CI. If the CI excludes 0, the difference is unlikely to be resampling noise.
4. Resample **items**, never individual generations, when there are several generations per item.

### Multiple variants

When testing m variants against one baseline, apply Holm-Bonferroni to the m p-values. Pre-register the primary metric. Picking whichever metric looks best after the fact inflates false positives.

### Sample-size intuition

For McNemar, power depends on the number of **discordant** pairs. If the true split of disagreements is 60/40, you need roughly 190–200 discordant pairs for 80% power at α = 0.05 (normal approximation). If the systems disagree on 10% of items, that means about 2,000 items. A 30–100 item set can only detect large differences. Use `statistical-analysis` for exact power calculations.

---

## 6. Operational Metrics

| Metric | Definition | Notes |
|---|---|---|
| TTFT | Request sent → first output token received | Dominated by queueing + prompt processing (prefill) |
| Time per output token (TPOT) | (last token time − first token time) / (output tokens − 1) | Decode speed; memory-bandwidth-bound on local hardware |
| End-to-end latency | Request → final token, plus tool and retrieval time for agents | Report p50 and p95 at target concurrency |
| Tokens per request | Prompt + completion tokens, from API usage fields or the tokenizer | Watch verbosity drift between versions |
| Cost per successful task | Σ cost / # successes | The fair way to compare cheap-but-flaky against expensive-but-reliable |

Discard warmup requests. Note the concurrency level, hardware, and region, because results don't transfer across runtimes.

---

## 7. Benchmark Fairness Checklist

- [ ] Same golden set version, same items, same order randomization seed.
- [ ] Same prompt template (or each model's officially recommended template, documented).
- [ ] Same decoding settings, or each tuned on a separate dev split, never on the test set.
- [ ] Same context and retrieval snapshot.
- [ ] Equal tuning effort per variant (prompt iterations, few-shot examples).
- [ ] Multiple runs where decoding is stochastic; variance reported.
- [ ] Judge calibrated and not from the same family as a contestant (or bias checked).
- [ ] Results reported per stratum, including adversarial and unanswerable items.
- [ ] Contamination checked.
