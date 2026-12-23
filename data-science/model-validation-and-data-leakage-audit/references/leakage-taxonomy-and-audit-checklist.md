# Data Leakage Taxonomy, Temporal Purge/Embargo Rules & Validation Audit Reference

This reference provides deep operational guidance for classifying all six forms of data leakage, executing concrete detection tests, constructing purged/embargoed temporal and 2D entity+time validation schemes, and selecting between nested CV and 3-way holdouts.

---

## 1. Complete Six-Class Data Leakage Taxonomy

### Class 1: Target Leakage (Post-Outcome & Label-Proxy Features)
Information that is generated **after** the prediction timestamp `t_predict` or is causally downstream of the target event $Y$.
- **Canonical examples:**
  - `days_since_cancellation`, `account_closed_flag`, or `final_retention_call_outcome` in churn prediction.
  - `chargeback_flag`, `dispute_opened_at`, or `fraud_analyst_reviewed` in real-time transaction fraud scoring.
  - `discharge_disposition`, `total_length_of_stay`, or `followup_billing_code` when predicting 30-day readmission at hospital admission.
  - Missingness indicators created by downstream workflows (e.g., `collections_agency_id IS NOT NULL` only exists for defaulted loans).
- **Concrete detection tests:**
  1. **Lineage timestamp audit:** Compare column population time `t_col_populated` against `t_predict` in ETL/warehouse schemas. Any column updated by a mutable table (`UPDATE ... SET status = ...`) without a point-in-time snapshot (SCD Type 2) is suspect.
  2. **Single-feature univariate screen:** Fit a depth-2 decision tree or compute ROC-AUC / Spearman $|\rho|$ for each feature alone on `train_dev`. Flag any feature with univariate ROC-AUC $> 0.88$ (or $R^2 > 0.70$ in noisy human domains) for immediate domain lineage inspection.
  3. **Null-pattern target correlation:** Compute $P(Y=1 \mid X_j \text{ is null})$ vs. $P(Y=1 \mid X_j \text{ is not null})$. Extreme conditional disparity often reveals workflow-triggered columns.

### Class 2: Temporal Leakage (Lookahead, Unshifted Windows & Overlapping Horizons)
Using future observations—directly or through aggregated statistics—to predict earlier events.
- **Canonical examples:**
  - Random `train_test_split` on timestamped logs, allowing tomorrow's market/user state to predict today.
  - Unshifted rolling windows (`df['val'].rolling(7).mean()` on a series including the target day, or centered windows `center=True`).
  - Point-in-time join errors: joining a slowly changing dimension (e.g., user subscription tier, credit score) using the *current* table state instead of `AS OF t_predict`.
  - Overlapping forward-horizon labels (e.g., daily rows predicting 30-day forward return or 14-day failure risk) evaluated with standard `TimeSeriesSplit` without purging training rows whose label window extends into the validation period.
  - Global normalization or seasonal decomposition computed across the full timeline before splitting.
- **Concrete detection tests:**
  1. **Strict boundary check:** Verify `max(train.t_predict) < min(val.t_predict)` and, for horizon labels, `max(train.t_label_end) < min(val.t_predict)`.
  2. **Future-truncation invariance test:** Truncate the raw dataset at an arbitrary cutoff $T$, recompute all features from scratch, and assert bitwise (or floating-point `atol=1e-9`) equality for all rows with $t \le T$ compared to the full-dataset feature table. Any mismatch proves lookahead in feature generation.
  3. **Lag-direction code audit:** Verify every pandas `.rolling()`/`.expanding()`/`.ewm()` aggregation over target or contemporaneous variables uses `.shift(1)` (or `.shift(horizon)` for target lags) and `closed="left"` where applicable.

### Class 3: Entity Leakage (Group / Cluster / Hierarchical Contamination)
Multiple observations belonging to the same underlying physical or logical entity appear in both training and evaluation splits, allowing the model to memorize entity-specific signatures instead of generalizing.
- **Canonical examples:**
  - Same `patient_id` across multiple hospital visits, scans, or ICU hours split randomly into train and test.
  - Same `user_id`, `device_id`, `household_id`, or `merchant_id` across transactions when the production task requires generalizing to new users/merchants.
  - Same source image, audio recording, or document chunked/augmented before splitting (e.g., 5 rotated crops of an X-ray split across train and val).
  - Hierarchical leakage: splitting by `patient_id` while evaluating whether a model generalizes to an unseen `hospital_id` with different scanner hardware or coding conventions.
- **Concrete detection tests:**
  1. **Exact entity intersection:** `len(set(train[entity_col]) & set(val[entity_col])) == 0`.
  2. **Multi-level hierarchy audit:** Repeat intersection checks across parent keys (`clinic_id`, `account_id`, `household_id`, `source_file_id`). Document explicitly which hierarchy levels are intentionally shared (warm-start) vs. strictly disjoint (cold-start).
  3. **Entity-ID memorization probe:** Fit a high-capacity model using *only* static entity attributes (e.g., age, zip code, device resolution). If it achieves unusually high accuracy on a random split that collapses under `GroupKFold`, entity memorization is occurring.

### Class 4: Duplicate & Near-Duplicate Leakage
Identical or near-identical records present in both training and validation/test sets due to ETL retries, multi-table join fan-outs, web scraping overlap, or pre-split synthetic augmentation.
- **Canonical examples:**
  - Upstream ingestion retries producing duplicate rows with different surrogate `row_id` values.
  - Many-to-many SQL join fan-out duplicating target events before splitting.
  - Applying `SMOTE`, `ADASYN`, text paraphrasing, or image flips to the full dataset prior to `train_test_split`.
  - Near-duplicate support tickets, resumes, or code snippets with minor boilerplate edits appearing on both sides of the split.
- **Concrete detection tests:**
  1. **Feature-tuple exact hash overlap:** Hash normalized feature columns (excluding surrogate row IDs) across train and eval splits; assert 0 overlapping hashes (implemented in `scripts/audit_splits.py`).
  2. **Within-split duplicate rate:** Measure duplicate rate inside train and inside eval; high within-split duplication flags join fan-out or retry bugs upstream.
  3. **Near-duplicate similarity probe:** For text, run MinHash/LSH or cosine similarity on TF-IDF vectors (flag pairs $> 0.90$ cosine across splits); for images, compute perceptual hashes (`pHash`/`dHash`) across splits; for tabular data, check nearest-neighbor standardized Euclidean distance from eval rows to train rows (clusters at distance $\approx 0$ indicate near-duplicates or pre-split SMOTE).

### Class 5: Feature & Preprocessing Leakage
Statistical parameters of data transformations are estimated using information from validation or test partitions.
- **Canonical examples:**
  - `StandardScaler().fit_transform(X)` or `SimpleImputer().fit_transform(X)` run on full `X` before `train_test_split` or `cross_val_score`.
  - Supervised feature selection (`SelectKBest`, L1/Lasso selection, Boruta, SHAP-based pruning, correlation filtering against `y`) executed on the full dataset prior to CV.
  - `TargetEncoder`, out-of-fold mean encoding, or frequency encoding computed across all rows before splitting.
  - `TfidfVectorizer`, `CountVectorizer`, `PCA`, `TruncatedSVD`, or k-means cluster features fit on combined train+test text/matrices.
  - Oversampling (`SMOTE`) or undersampling fit before CV splitting.
- **Concrete detection tests:**
  1. **Label-permutation sanity test:** Randomly permute `y` on `train_dev` and run the full pipeline + CV. If preprocessing or feature selection happened outside CV, the permuted CV score stays artificially above chance (e.g., AUC 0.65–0.85 instead of 0.50).
  2. **Static code review:** Verify `.fit()` and `.fit_transform()` are *never* called on the full DataFrame or on `X_val`/`X_test`. Every stateful transformer must live inside `sklearn.pipeline.Pipeline`, `ColumnTransformer`, or `imblearn.pipeline.Pipeline`.
  3. **Fold-invariant transform check:** Confirm that mutating values in `X_val` does not alter transformed outputs of `X_train` (and vice versa during `.transform()`).

### Class 6: Test-Set Contamination (Adaptive Overfitting / Lockbox Breach)
Repeatedly evaluating models, features, hyperparameters, or decision thresholds on the held-out test set and selecting the winner based on test performance.
- **Canonical examples:**
  - Running 40 experiments, checking test AUC after each run, and reporting the best test score as "unbiased generalization."
  - Inspecting test-set false positives to engineer new rules or drop "outlier" test rows.
  - Optimizing classification thresholds or probability calibration on test labels.
- **Concrete detection tests:**
  1. **Access-log / lockbox audit:** Count how many commits/runs evaluated the test set. If $> 1$ evaluation influenced modeling decisions, the test set is officially burned and must be demoted to a validation set.
  2. **Fresh temporal holdout check:** Mint a new out-of-time test window collected strictly after modeling froze and compare performance against the suspected contaminated test set.

---

## 2. Purged & Embargoed Temporal Cross-Validation

When rows are sampled at interval $\Delta t$ (e.g., daily) but each label $y_i$ depends on an event window $[t_i, t_i^{\text{end}}]$ spanning horizon $H > \Delta t$ (e.g., 30-day forward return, 30-day hospital readmission, 14-day equipment failure), standard `TimeSeriesSplit` leaks future information at the fold boundary.

### Timeline Geometry

```text
Time --->
|================ TRAIN (kept) ================|--- PURGE ---|===== VAL / TEST =====|-- EMBARGO --|=== FUTURE TRAIN (if K-fold) ===|
                                               ^             ^                      ^             ^
                                         t_val_start - H  t_val_start           t_val_end   t_val_end + E

Legend:
  H = Label horizon (t_label_end - t_predict)
  E = Embargo buffer (covers feature serial autocorrelation / lag decay after validation ends)
```

### Exact Mathematical Inclusion Rules

For any validation block spanning $[t_{\text{val\_start}}, t_{\text{val\_end}}]$:

1. **Purge rule (before validation block — mandatory for ALL rolling-origin and K-fold temporal splits):**
   Drop every training observation $i$ whose label interval $[t_i, t_i^{\text{end}}]$ overlaps $[t_{\text{val\_start}}, t_{\text{val\_end}}]$:
   $$\text{Keep training row } i \text{ before validation} \iff t_i^{\text{end}} < t_{\text{val\_start}}$$
   *(If $H$ is fixed, e.g., 30 calendar days, this drops all training rows in $[t_{\text{val\_start}} - 30\text{d}, t_{\text{val\_start}})$.)*

2. **Embargo rule (after validation block — mandatory for Purged K-Fold / Combinatorial Purged CV where training rows also exist after the validation block):**
   Drop training observations immediately following the validation block within embargo duration $E$ (commonly $E \ge H$ or $1\%\text{–}5\%$ of total series length, sized to exceed feature autocorrelation decay):
   $$\text{Keep training row } j \text{ after validation} \iff t_j > t_{\text{val\_end}} + E$$
   *(In strictly causal forward-chaining / expanding-window CV, there are no training rows after validation, so only the **purge** gap before validation applies; however, if you also step validation blocks consecutively or evaluate out-of-time regimes, add an embargo buffer between train/val and the final locked test block to prevent serial correlation bleed across boundaries.)*

3. **Multi-entity panel rule:** Apply the purge/embargo rule per timestamp across the entire cross-section whenever cross-sectional features (market index, sector mean, regional demand, shared inventory) exist. Only per-entity purging is safe if entities are strictly causally independent with zero shared features.

---

## 3. 2D Temporal + Entity (Cold-Start Future) Holdout

When production requires predicting on **unseen entities at future timestamps** (e.g., new clinics onboarding next quarter, new users signing up next month), neither pure `GroupKFold` (leaks future regime) nor pure `TimeSeriesSplit` (leaks seen entities) matches production.

```text
                       Time Axis
             t < T_split         t >= T_split
          +-----------------+-------------------+
Seen      |                 |  Warm-Start Val   |
Entities  |   TRAIN SET     |  (Seen entities,  |
(G_train) |   (t < T_split, |   future time)    |
          |    g in G_tr)   |  [DISCARD or log  |
          +-----------------+   separately]     |
Unseen    |  Cold-Start     |                   |
Entities  |  Past (DISCARD) |  TRUE COLD-START  |
(G_eval)  |                 |  FUTURE EVAL SET  |
          +-----------------+-------------------+
```

- **Important:** Do NOT fold the discarded upper-right (seen entities in future) or lower-left (unseen entities in past) quadrants back into training! Doing so violates either the temporal boundary or entity disjointness.
- **Diagnostic value:** Scoring *both* the upper-right quadrant (warm-start future) and lower-right quadrant (cold-start future) separately quantifies how much performance comes from temporal drift vs. entity cold-start.

---

## 4. Nested CV vs. 3-Way Holdout Decision Matrix

| Criterion | Use Nested CV (`Outer K x Inner K`) | Use 3-Way Split (`Train / Val-or-CV / Locked Test`) |
|---|---|---|
| **Sample size ($N$)** | Small to moderate ($N < 10{,}000$ or $< 500$ minority events) | Large ($N \ge 20{,}000$ and $\ge 1{,}000$ minority events in test) |
| **Temporal structure** | Rarely suitable for strict time series unless using nested rolling-origin blocks | Preferred: latest chronological block is the locked test set; earlier data uses rolling-origin CV |
| **Hyperparameter / model search intensity** | High (comparing multiple model families or tuning $> 5$ hyperparameters) | Low to moderate (fixed family or small search budget) |
| **Compute budget** | Can afford $K_{\text{out}} \times K_{\text{in}} \times |\Theta|$ fits (e.g., $5 \times 3 \times 20 = 300$ fits) | Expensive models (deep nets, massive GBDTs) where repeated outer loops are infeasible |
| **Final deployment refit** | Outer CV estimates performance; refit **inner CV tuning procedure** once on 100% of `train_dev` to produce the deployable artifact | Lock best config from inner CV/val, verify once on locked test set, optionally refit on `train_dev` (or full data only after test verification and lockbox audit) |

### Nested CV Reference Pattern (scikit-learn)

```python
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_val_score

outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=43)

search = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=param_dist,
    n_iter=20,
    scoring="average_precision",
    cv=inner_cv,
    random_state=42,
    n_jobs=1,  # Avoid nested oversubscription
)

# Pass groups through params (sklearn >= 1.4 metadata routing or fit_params)
outer_scores = cross_val_score(
    search, X_dev, y_dev, groups=groups_dev, cv=outer_cv,
    scoring="average_precision", params={"groups": groups_dev}, n_jobs=2,
)
```
*(Note: `params={"groups": groups_dev}` requires enabling metadata routing via `sklearn.set_config(enable_metadata_routing=True)` or running an explicit outer `for train_idx, val_idx in outer_cv.split(X_dev, y_dev, groups_dev):` loop, which is often clearer, version-safe, and easier to audit.)*

---

## 5. Pre-Deployment Leakage Audit Sign-Off Checklist

Before promoting any validation score or model artifact, verify every box:

- [ ] **Lockbox integrity:** Held-out test set was partitioned first, stored in an immutable manifest, and evaluated **at most once**.
- [ ] **Prediction-time contract:** Every feature has verified lineage $\le t_{\text{predict}}$; zero mutable-table backfills or post-outcome proxies remain.
- [ ] **DGP alignment:** Splitter matches entity grouping, temporal ordering, and cold-start vs. warm-start deployment reality.
- [ ] **Horizon purge & embargo:** For overlapping labels ($H > \Delta t$), `max(train.t_label_end) < min(val.t_predict)` holds on every fold.
- [ ] **Pipeline containment:** Every imputer, scaler, encoder, vectorizer, feature selector, and resampler (`SMOTE`) fits strictly inside CV folds.
- [ ] **Zero overlap verification:** `scripts/audit_splits.py --strict` passes with zero exact-row overlap, zero unintended entity overlap, and valid temporal bounds.
- [ ] **Behavioral probes passed:** Label-permutation test yields chance performance (~0.50 AUC / $\le 0$ $R^2$); univariate screen explains any high-AUC single feature; adversarial validation drift is diagnosed and documented.
- [ ] **Uncertainty disclosed:** Cross-fold mean, std, min/max fold scores, and group counts are reported alongside known regime/cold-start limitations.
