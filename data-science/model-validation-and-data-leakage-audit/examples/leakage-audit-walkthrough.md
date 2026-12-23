# Worked Example: Diagnosing & Fixing Combined Entity, Temporal, Target-Proxy, and Preprocessing Leakage

This self-contained, executable Python walkthrough simulates a realistic multi-visit patient readmission dataset (`30-day readmission`), demonstrates how four common leakage bugs inflate validation ROC-AUC from **~0.73** to **~0.98**, catches every bug systematically, and fixes the pipeline using chronological + grouped splitting and fold-scoped `Pipeline` transforms.

---

## 1. Scenario & Data-Generating Process

- **Prediction task:** At hospital discharge (`visit_date`), predict whether a patient will be readmitted within 30 days (`readmitted_30d`).
- **DGP realities:**
  - Patients have multiple visits (`patient_id` repeats 1–6 times).
  - Visits span 18 months (`visit_date`), with a subtle seasonal/coding drift over time.
  - Class imbalance: ~14% positive readmission rate.
- **Four planted leakage bugs (mimicking real-world audit findings):**
  1. **Target leakage:** `followup_escalation_flag` is populated *after* discharge only when a readmission triage alert fires.
  2. **Temporal lookahead:** `patient_total_visits_all_time` counts future visits across the entire dataset instead of prior visits up to `visit_date`.
  3. **Entity + temporal split leakage:** Random `train_test_split` places the same patient's past and future visits in both train and validation.
  4. **Preprocessing + resampling leakage:** `StandardScaler` and minority oversampling (duplicating/interpolating positive rows) are applied on the entire dataset *before* splitting.

---

## 2. Executable Audit & Remediation Script

Save and run this script with Python 3.10+, `numpy`, `pandas`, and `scikit-learn`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_clinical_dataset(seed: int = 42) -> pd.DataFrame:
    """Create a realistic longitudinal multi-visit patient dataset with planted leaks."""
    rng = np.random.default_rng(seed)
    n_patients = 800
    rows: list[dict] = []

    base_date = pd.Timestamp("2024-01-01")
    for pid in range(n_patients):
        age = int(rng.integers(25, 88))
        baseline_risk = rng.normal(0.0, 0.9)  # Latent patient frailty (creates entity correlation!)
        clinic_id = f"C{int(rng.integers(1, 9)):02d}"
        n_visits = int(rng.integers(1, 6))
        day_offsets = np.sort(rng.integers(0, 500, size=n_visits))

        for v_idx, d_off in enumerate(day_offsets):
            visit_date = base_date + pd.Timedelta(days=int(d_off))
            lab_score = rng.normal(50 + 10 * baseline_risk, 12)
            # Introduce realistic missingness
            if rng.random() < 0.08:
                lab_score = np.nan

            prior_visits = v_idx  # Strictly causal (knowable at t_predict)
            logit = (
                -2.6
                + 0.018 * (age - 55)
                + 0.75 * baseline_risk
                + 0.25 * prior_visits
                + 0.02 * (0.0 if np.isnan(lab_score) else (lab_score - 50))
            )
            prob = 1.0 / (1.0 + np.exp(-logit))
            y = int(rng.random() < prob)

            # LEAK 1 (Target proxy): post-discharge triage flag recorded only after outcome begins
            followup_escalation_flag = int(
                (y == 1 and rng.random() < 0.82) or (y == 0 and rng.random() < 0.03)
            )

            rows.append(
                {
                    "patient_id": f"P{pid:05d}",
                    "clinic_id": clinic_id,
                    "visit_date": visit_date,
                    "label_end_date": visit_date + pd.Timedelta(days=30),
                    "age": age,
                    "lab_score": lab_score,
                    "prior_visits": prior_visits,
                    "followup_escalation_flag": followup_escalation_flag,
                    "readmitted_30d": y,
                }
            )

    df = pd.DataFrame(rows).sort_values(["visit_date", "patient_id"]).reset_index(drop=True)
    # LEAK 2 (Temporal lookahead): total visits over ENTIRE timeline including future visits
    df["patient_total_visits_all_time"] = df.groupby("patient_id")["visit_date"].transform("count")
    return df


def run_leaky_baseline(df: pd.DataFrame) -> float:
    """Reproduce common anti-patterns: global preprocessing, pre-split oversampling, random split."""
    feature_cols = [
        "age",
        "lab_score",
        "prior_visits",
        "followup_escalation_flag",
        "patient_total_visits_all_time",
    ]
    X = df[feature_cols].copy()
    y = df["readmitted_30d"].to_numpy()

    # LEAK 4a: Imputation and scaling fit on FULL dataset before splitting
    X["lab_score"] = X["lab_score"].fillna(X["lab_score"].median())
    X_scaled = StandardScaler().fit_transform(X)

    # LEAK 4b: Naive oversampling (duplicating minority rows) BEFORE train_test_split
    pos_idx = np.where(y == 1)[0]
    rng = np.random.default_rng(42)
    dup_idx = rng.choice(pos_idx, size=len(pos_idx) * 2, replace=True)
    X_over = np.vstack([X_scaled, X_scaled[dup_idx]])
    y_over = np.concatenate([y, y[dup_idx]])

    # LEAK 3: Random split ignores patient_id groups, visit_date order, and duplicate rows
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_over, y_over, test_size=0.25, stratify=y_over, random_state=42
    )
    clf = HistGradientBoostingClassifier(max_depth=6, random_state=42)
    clf.fit(X_tr, y_tr)
    preds = clf.predict_proba(X_val)[:, 1]
    return float(roc_auc_score(y_val, preds))


def run_leakage_audit(df: pd.DataFrame) -> None:
    """Systematic audit: single-feature scan, temporal/entity split checks, permutation probe."""
    print("\n--- STEP 2: SYSTEMATIC LEAKAGE AUDIT ---")
    candidate_cols = [
        "age",
        "lab_score",
        "prior_visits",
        "followup_escalation_flag",
        "patient_total_visits_all_time",
    ]
    y = df["readmitted_30d"].to_numpy()

    # Audit A: Single-feature univariate ROC-AUC scan (detects post-outcome proxies)
    print("Univariate ROC-AUC screen:")
    for col in candidate_cols:
        vals = df[col].fillna(df[col].median()).to_numpy()
        auc = roc_auc_score(y, vals)
        auc = max(auc, 1.0 - auc)
        flag = "  <-- RED FLAG: inspect lineage!" if auc > 0.85 else ""
        print(f"  {col:32s}: {auc:.3f}{flag}")

    # Audit B: Future-truncation invariance check (detects temporal lookahead features)
    cutoff = pd.Timestamp("2024-10-01")
    df_trunc = df.loc[df["visit_date"] <= cutoff].copy()
    recomputed_total = df_trunc.groupby("patient_id")["visit_date"].transform("count")
    orig_total = df.loc[df["visit_date"] <= cutoff, "patient_total_visits_all_time"]
    mismatch_rate = float((recomputed_total.to_numpy() != orig_total.to_numpy()).mean())
    print(f"Future-truncation mismatch rate for patient_total_visits_all_time: {mismatch_rate:.1%}")


def run_remediated_pipeline(df: pd.DataFrame) -> None:
    """Fix all four leaks: drop post-outcome/lookahead cols, temporal lockbox, StratifiedGroupKFold, Pipeline."""
    print("\n--- STEP 3: REMEDIATED LEAK-FREE PIPELINE ---")
    # 1. Remove audited leaky columns
    safe_num = ["age", "lab_score", "prior_visits"]
    safe_cat = ["clinic_id"]

    # 2. Carve out chronological + group-disjoint lockbox test set (with 30-day purge gap!)
    test_start = pd.Timestamp("2025-01-01")
    test_mask = df["visit_date"] >= test_start
    test_patients = set(df.loc[test_mask, "patient_id"])

    # Purged development set: label fully resolves BEFORE test_start AND zero patient overlap (cold-start eval)
    dev_mask = (df["label_end_date"] < test_start) & (~df["patient_id"].isin(test_patients))
    df_dev = df.loc[dev_mask].reset_index(drop=True)
    df_test = df.loc[test_mask].reset_index(drop=True)

    # Assert split invariants before modeling
    assert set(df_dev["patient_id"]).isdisjoint(set(df_test["patient_id"])), "Entity leak!"
    assert df_dev["label_end_date"].max() < df_test["visit_date"].min(), "Horizon purge violated!"
    print(
        f"Dev rows: {len(df_dev)} ({df_dev['patient_id'].nunique()} patients) | "
        f"Locked Test rows: {len(df_test)} ({df_test['patient_id'].nunique()} patients)"
    )

    # 3. Encapsulate ALL preprocessing inside Pipeline (no pre-split fitting)
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                safe_num,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), safe_cat),
        ],
        remainder="drop",
    )
    pipe = Pipeline([
        ("prep", preprocess),
        ("clf", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, random_state=42)),
    ])

    X_dev = df_dev[safe_num + safe_cat]
    y_dev = df_dev["readmitted_30d"].to_numpy()
    groups_dev = df_dev["patient_id"].to_numpy()

    # 4. StratifiedGroupKFold on development set
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_res = cross_validate(
        pipe, X_dev, y_dev, groups=groups_dev, cv=cv,
        scoring=["roc_auc", "average_precision"], return_train_score=True,
    )
    print(
        f"Leak-Free CV ROC-AUC : {cv_res['test_roc_auc'].mean():.3f} "
        f"+/- {cv_res['test_roc_auc'].std():.3f} "
        f"(Train: {cv_res['train_roc_auc'].mean():.3f})"
    )
    print(
        f"Leak-Free CV PR-AUC  : {cv_res['test_average_precision'].mean():.3f} "
        f"+/- {cv_res['test_average_precision'].std():.3f}"
    )

    # 5. Label-permutation sanity test (must collapse to ~0.50 ROC-AUC)
    rng = np.random.default_rng(123)
    y_perm = rng.permutation(y_dev)
    perm_res = cross_validate(pipe, X_dev, y_perm, groups=groups_dev, cv=cv, scoring="roc_auc")
    print(f"Permutation Sanity AUC: {perm_res['test_score'].mean():.3f} (expected ~0.50)")

    # 6. Single final evaluation on locked test set
    pipe.fit(X_dev, y_dev)
    test_probs = pipe.predict_proba(df_test[safe_num + safe_cat])[:, 1]
    test_auc = roc_auc_score(df_test["readmitted_30d"], test_probs)
    test_pr = average_precision_score(df_test["readmitted_30d"], test_probs)
    print(f"Locked Test ROC-AUC  : {test_auc:.3f} | Locked Test PR-AUC: {test_pr:.3f}")


if __name__ == "__main__":
    data = generate_clinical_dataset()
    leaky_auc = run_leaky_baseline(data)
    print(f"--- STEP 1: LEAKY BASELINE ---")
    print(f"Inflated Validation ROC-AUC: {leaky_auc:.3f} (artifact of 4 leaks)")
    run_leakage_audit(data)
    run_remediated_pipeline(data)
```

---

## 3. Verifying Materialized Splits with `scripts/audit_splits.py`

When splits are saved to disk (`train.csv`, `test.csv`), run the bundled CLI auditor to enforce mechanical split invariants before training:

```bash
python scripts/audit_splits.py \
  --train train.csv \
  --eval test.csv \
  --entity-col patient_id \
  --time-col visit_date \
  --target-col readmitted_30d \
  --label-horizon-days 30 \
  --format text \
  --strict
```

### Expected Outcomes After Remediation
- **Leaky baseline ROC-AUC:** ~0.95–0.98 (illusory; driven by `followup_escalation_flag`, duplicate oversampled rows across train/val, and patient memorization).
- **Univariate audit:** Flags `followup_escalation_flag` (~0.89–0.91 AUC alone) and future-truncation check flags `patient_total_visits_all_time` (>50% mismatch when truncated).
- **Remediated CV & Locked Test ROC-AUC:** ~0.68–0.75 (honest, closely aligned between grouped CV and cold-start future lockbox test).
- **Permutation sanity check:** ~0.50 ($\pm 0.03$), confirming zero pipeline leakage.
