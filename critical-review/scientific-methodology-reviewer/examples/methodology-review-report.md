# Worked Examples: Methodology Review Reports

This file provides two contrasting, end-to-end review reports demonstrating the **Review Report Contract** from `SKILL.md`:
1. **Example 1 (`BLOCKED — REVISION REQUIRED`):** A clean-running churn pipeline with impressive metrics (`0.94 ROC-AUC`) that hides fatal entity/temporal leakage, an unfair baseline, and a p-hacked causal subgroup claim.
2. **Example 2 (`APPROVED WITH RESERVATIONS`):** A methodologically sound clinical readmission pipeline demonstrating the **Intellectual Honesty Guardrail**—crediting verified rigor without manufacturing nitpicks while isolating genuine residual limitations.

---

## Example 1: `BLOCKED — REVISION REQUIRED` — B2B SaaS Churn Model & Retention Report

### 1. Verdict
**`BLOCKED — REVISION REQUIRED`**

Do not deploy this model or act on the reported Enterprise-West retention claim. Although the training script (`src/train_churn.py`) executes cleanly and reports `0.941 ROC-AUC`, static inspection and executed split checks confirm **two BLOCKER defects**: (1) severe entity and post-outcome target leakage invalidating the headline AUC, and (2) an uncorrected, observational subgroup correlation presented as a causal `+4.2%` retention lift. Two additional **MAJOR** defects (strawman baseline and uncalibrated cost thresholding without uncertainty bounds) must be resolved during revision.

### 2. Scope & Audited Artifacts
- **Inspected:** `src/train_churn.py` (lines 1–214), `reports/q4_churn_readout.md`, `data/splits_manifest.parquet` (144,000 monthly account-snapshot rows, 12,000 unique accounts across 2025-01 to 2025-12), `requirements.txt`.
- **Verification Executed:** Ran entity/time split check on `data/splits_manifest.parquet` and Holm-Bonferroni correction on the 24 reported subgroup p-values from `reports/q4_churn_readout.md` Table 4.

### 3. Verified Strengths
- **Schema & Missingness Discipline (Dim 2):** Account billing snapshots have zero duplicate `(account_id, billing_month)` primary keys and explicit missingness indicators for optional telemetry columns (`src/train_churn.py:42-55`).
- **Clear Operational Cost Framing (Dim 1):** The report explicitly specifies the intervention cost (\$180 CSM outreach credit) and average saved ARR (\$2,400), establishing a concrete decision problem once modeling defects are repaired.

### 4. Prioritized Findings

#### [BLOCKER-1] Entity, Temporal, and Post-Outcome Target Leakage (Dimension 4)
- **Evidence / Location:**
  - `src/train_churn.py:88`: Uses random `train_test_split(df, test_size=0.2, stratify=df["churned_30d"], random_state=42)` across monthly panel snapshots. Running the split audit on `data/splits_manifest.parquet` shows **11,812 / 12,000 accounts (98.4%) appear in both train and test**, with `max_train_ts = 2025-12-01` overlapping `min_test_ts = 2025-01-01`.
  - `src/train_churn.py:61-65`: Includes `days_since_cancel_ticket` and `csm_offboarding_flag`, both populated *after* customers submit cancellation notice inside the 30-day prediction window.
  - `src/train_churn.py:74`: Fits `StandardScaler()` on the full DataFrame before splitting.
- **Why It Invalidates Claims:** The model memorizes account-level histories across adjacent months and reads post-outcome cancellation flags. The reported `0.941 ROC-AUC` measures future-to-past memorization, not prospective churn risk.
- **Concrete Remediation:**
  1. Remove `days_since_cancel_ticket`, `csm_offboarding_flag`, and audit all remaining 38 features strictly against `prediction_timestamp` (end of billing month $t$ predicting churn in $[t+1, t+30]$).
  2. Replace random splitting with a chronological lockbox holdout (train on months 1–8, validate on months 9–10 with a 30-day label-resolution purge gap, lock months 11–12 as single-touch test) and use `GroupKFold`/`StratifiedGroupKFold` by `account_id` inside development.
  3. Move `StandardScaler`, imputation, and encoding strictly inside a `scikit-learn` `Pipeline`/`ColumnTransformer` fit per fold, then verify zero overlap and run a label-permutation sanity test (~0.50 AUC).
- **Handoff Skill:** `model-validation-and-data-leakage-audit`, `feature-engineering`

#### [BLOCKER-2] P-Hacked Observational Subgroup Claim Framed as Causal Lift (Dimensions 5 & 10)
- **Evidence / Location:** `reports/q4_churn_readout.md` Section 4 & Table 4 claims *"Proactive CSM emails caused a statistically significant +4.2% retention lift in Enterprise-West ($p = 0.031$)."* Table 4 tests 24 segment $\times$ region slices without multiplicity correction; executing `statsmodels.stats.multitest.multipletests(p_vals, method="holm")` yields **Holm-adjusted $p = 0.744$** for Enterprise-West. Moreover, CSM emails were sent non-randomly to accounts with higher historical engagement (observational selection bias, no randomization or DAG/confounder adjustment).
- **Why It Invalidates Claims:** Neither statistical significance nor causation holds. The apparent lift is consistent with chance under 24 unadjusted tests and confounded by CSM targeting bias.
- **Concrete Remediation:** Retract the causal claim; report observational associations only as exploratory hypotheses with Holm/BH-adjusted p-values, and design a randomized outreach experiment (with power/MDE and SRM monitoring) if causal retention lift is needed.
- **Handoff Skill:** `experimental-design-and-causal-inference`, `statistical-analysis`

#### [MAJOR-1] Unfair Strawman Baseline & Missing Heuristic Benchmark (Dimensions 6 & 9)
- **Evidence / Location:** `src/train_churn.py:112-145` compares a 150-trial Optuna-tuned `LGBMClassifier` against an unscaled default `LogisticRegression(max_iter=100)` that emitted `ConvergenceWarning`, and omits any simple business-rule baseline (e.g., `usage_drop_30d > 40%`).
- **Why It Weakens Claims:** The headline "+18 AUC points over baseline" compares a heavily tuned model against a broken linear model.
- **Concrete Remediation:** Evaluate (a) a deterministic domain heuristic baseline and (b) a properly scaled, regularized `LogisticRegression(max_iter=1000)` tuned over `C` on identical leak-free CV splits.
- **Handoff Skill:** `ml-problem-framing-and-baselines`, `scikit-learn-model-development`

#### [MAJOR-2] Uncalibrated Probabilities, Arbitrary Threshold & Missing Uncertainty Bounds (Dimensions 7 & 8)
- **Evidence / Location:** `reports/q4_churn_readout.md` reports only point-estimate `ROC-AUC` and applies a hardcoded `0.50` threshold at `4.5%` churn prevalence without checking calibration or expected net profit under the \$180 / \$2,400 cost matrix, and reports zero confidence intervals or fold variance.
- **Why It Weakens Claims:** At 4.5% prevalence, ROC-AUC masks poor precision in the actionable top decile; an uncalibrated `0.50` threshold leaves substantial expected value unmeasured and unverified against noise.
- **Concrete Remediation:** Add PR-AUC and expected net savings per 1,000 accounts, calibrate probabilities (`CalibratedClassifierCV`) on validation folds, tune the operating threshold strictly on validation folds (`TunedThresholdClassifierCV` or cost curve), and report paired bootstrap 95% CIs vs. the baseline.
- **Handoff Skill:** `model-evaluation-and-threshold-optimization`, `statistical-analysis`

#### [MINOR-1] Partial Reproducibility Metadata (Dimension 11)
- **Evidence / Location:** `requirements.txt` pins `scikit-learn>=1.5` and `lightgbm` without exact versions; no dataset SHA-256 hash or git commit SHA is recorded in `reports/q4_churn_readout.md`.
- **Why It Weakens Claims:** Does not invalidate results on its own, but hinders exact audit replay.
- **Concrete Remediation:** Export an exact lockfile (`uv.lock` or pinned `requirements.txt`), record dataset SHA-256 and git SHA in the evaluation report.
- **Handoff Skill:** `experiment-tracking-and-reproducibility`

### 5. Explicit Unverified Items & Residual Limitations
- **Unverified:** Upstream CRM ETL code generating `data/splits_manifest.parquet` was not provided, so raw ingestion deduplication and timezone alignment remain unverified (`data-quality-and-validation`).
- **Next Gate:** Re-submit for a second pass once BLOCKER-1, BLOCKER-2, MAJOR-1, and MAJOR-2 are remediated on the leak-free chronological test lockbox.

---

## Example 2: `APPROVED WITH RESERVATIONS` — Clinical 30-Day Readmission Risk Model

### 1. Verdict
**`APPROVED WITH RESERVATIONS`**

The study methodology is **rigorous and free of BLOCKER defects**. Split integrity, leak-free preprocessing, fair baselines, probability calibration, validation-only threshold selection, paired uncertainty bounds, and reproducibility controls all pass audit cleanly. Approval is granted for **urban hospital pilot / shadow deployment**, subject to one genuine **MAJOR** reservation: prospective calibration in rural clinics cannot be certified from the current 34-event rural validation sample and must be gated on a shadow-mode calibration check before rural rollout.

### 2. Scope & Audited Artifacts
- **Inspected:** `src/readmission/splits.py`, `src/readmission/pipeline.py`, `src/readmission/evaluate.py`, `reports/validation_summary.json`, `reports/clinical_eval_memo.md`, `uv.lock`, `data/cohort_manifest.sha256`.
- **Verification Executed:** Verified zero patient overlap across dev/val/test, confirmed 30-day purge gap (`max_dev_label_end = 2025-06-30 < min_test_admit = 2025-07-01`), and reproduced paired bootstrap 95% CIs from `reports/validation_summary.json` per-patient predictions.

### 3. Verified Strengths
- **Leak-Free Temporal + Entity Split Integrity (Dim 4):** Chronological lockbox holdout (H2 2025) with exact 30-day label-resolution purge gap (`splits.py:34-61`); zero `patient_id` overlap across partitions; all admission-time features audited against `admit_ts`; `ColumnTransformer` fit strictly inside `Pipeline` per `StratifiedGroupKFold` fold (`pipeline.py:48-89`).
- **Strong, Fair Baselines (Dims 1 & 6):** Evaluated against both the clinical LACE heuristic score (`PR-AUC 0.241`) and a properly scaled, L2-tuned logistic regression (`PR-AUC 0.289`) on identical folds before selecting `HistGradientBoostingClassifier` (`PR-AUC 0.334`).
- **Metric Alignment, Calibration & Validation-Only Thresholding (Dim 7):** Primary evaluation uses PR-AUC and decision-curve net benefit at the clinician-specified 15% risk threshold. Isotonic calibration fit on validation folds reduced Brier score from `0.079` to `0.071` and urban ECE to `0.014`; threshold locked prior to single-touch test evaluation (`evaluate.py:72-118`).
- **Uncertainty & Practical Significance (Dim 8):** Paired bootstrap (5,000 resamples) confirms `+0.045 PR-AUC` over tuned logistic regression (`95% CI [+0.026, +0.064]`) and `+11.2` net true positives per 1,000 discharges at fixed nurse-outreach capacity.
- **Reproducibility & Honest Claim Scope (Dims 10 & 11):** Exact `uv.lock`, dataset SHA-256, fixed seeds (`np.random.default_rng(2025)`), git SHA logged in report; memo frames output strictly as risk stratification (predictive, not causal intervention effect).
- **Intellectual Honesty Note (Explicit Non-Issues):** The absence of a deep neural network or extra SHAP interaction plots is *not* flagged as a defect—tabular GBDT + tuned linear baselines are appropriate for 42,000 structured visits, and permutation importance + subgroup error tables already cover error diagnostics cleanly.

### 4. Prioritized Findings

#### [MAJOR-1] Underpowered Rural Clinic Subgroup Calibration (Dimensions 2, 8 & 12)
- **Evidence / Location:** `reports/clinical_eval_memo.md` Table 5 (Subgroup Audit) shows that while urban hospitals have `n = 6,840` test visits (`612` readmissions, `ECE = 0.014, 95% CI [0.008, 0.021]`), the two newly added rural clinics have only `n = 410` visits and `34` positive readmissions (`ECE = 0.092, 95% CI [0.038, 0.186]`).
- **Why It Weakens Claims:** Because the intervention triggers at a fixed `0.15` predicted probability threshold, wide calibration uncertainty in rural clinics risks either over-alerting limited rural nursing staff or missing high-risk discharges. Urban performance does not automatically transport to rural care patterns.
- **Concrete Remediation:**
  1. Restrict initial live rollout to the 6 urban hospitals where calibration and net benefit are well-powered.
  2. Deploy in **shadow mode** at rural clinics until $\ge 150$ positive readmission events accrue, then evaluate rural calibration slope/intercept and recalibrate if needed before enabling live clinical alerts.
- **Handoff Skill:** `model-evaluation-and-threshold-optimization`, `model-error-analysis-and-interpretability`

#### [MINOR-1] Operational Drift Trigger Thresholds Not Yet Codified (Dimension 12)
- **Evidence / Location:** `reports/clinical_eval_memo.md` Section 7 notes quarterly recalibration checks, but does not define numeric PSI/ECE alert thresholds or rollback criteria for production monitoring.
- **Why It Weakens Claims:** Does not affect current study validity, but codifying quantitative degradation triggers strengthens post-deployment safety.
- **Concrete Remediation:** Define explicit monthly calibration-drift and feature-missingness alert thresholds plus fallback to the LACE score during rollout setup.
- **Handoff Skill:** `model-serving-and-monitoring`

### 5. Explicit Unverified Items & Residual Limitations
- **Unverified:** Real-time EHR latency and HL7/FHIR feature-fetch SLA under peak discharge load were outside the offline evaluation package; verify in staging (`model-serving-and-monitoring`).
- **Residual Limitation (Properly Disclosed):** Readmissions to out-of-network hospitals without HIE data sharing are unobserved (estimated ~6% under-ascertainment in Section 6 of the memo); risk probabilities reflect in-network/HIE-observable readmission risk.
