# Worked Example: Imbalanced Classification Evaluation, Calibration & Cost-Optimal Thresholding

This executable end-to-end example demonstrates leak-free evaluation on a 2% positive imbalanced binary classification dataset under asymmetric costs ($C_{FP} = \$10$, $C_{FN} = \$200$, Bayes threshold $t^* = 10 / 210 \approx 0.0476$).

**What this script proves:**
1. Strict 3-way stratified split (`train` 60% / `val` 20% / locked `test` 20%) with zero test-set peeking.
2. Comparing an uncalibrated Random Forest, a `class_weight="balanced"` Random Forest (showing why uncalibrated rescaled probabilities break Bayes thresholding), and leak-free CV-calibrated variants (`sigmoid` and `isotonic` via `CalibratedClassifierCV(cv=5)`).
3. Verifying calibration improvement via Brier Score, Log Loss, quantile ECE, and reliability bins on `val`.
4. Comparing default $t = 0.50$, theoretical Bayes $t^*$ on uncalibrated vs calibrated probabilities, and empirical validation cost sweep (`sweep_cost_thresholds` + `TunedThresholdClassifierCV`).
5. Running a single-shot locked `test` evaluation with stratified bootstrap 95% confidence intervals and raw + row-normalized confusion matrices.

---

## Executable Python Script

Requires: `Python >= 3.10`, `numpy >= 1.26`, `scikit-learn >= 1.5`.

```python
"""End-to-end imbalanced evaluation, calibration, and cost-optimal thresholding."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split

# --- 1. Configuration & Decision Economics ---
SEED = 42
C_FP = 10.0   # Cost of false alarm (e.g., manual review / customer friction)
C_FN = 200.0  # Cost of missed positive (e.g., undetected fraud / defect)
BAYES_T = C_FP / (C_FP + C_FN)  # 0.047619 when probabilities are well-calibrated


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    if len(edges) < 2:
        return float(abs(y_true.mean() - y_prob.mean()))
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if np.any(mask):
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def cost_per_1k(y_true: np.ndarray, y_pred: np.ndarray, c_fp: float = C_FP, c_fn: float = C_FN) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fp * c_fp + fn * c_fn) / len(y_true) * 1000.0)


def sweep_cost_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, c_fp: float = C_FP, c_fn: float = C_FN
) -> tuple[float, float]:
    """Exact O(n log n) vectorized threshold sweep minimizing expected cost."""
    order = np.argsort(-y_prob)
    y_s, s_s = y_true[order], y_prob[order]
    tp = np.cumsum(y_s)
    fp = np.cumsum(1 - y_s)
    total_pos = y_s.sum()
    fn = total_pos - tp
    distinct = np.r_[np.where(np.diff(s_s) != 0)[0], len(s_s) - 1]
    costs = (fp[distinct] * c_fp + fn[distinct] * c_fn) / len(y_true) * 1000.0
    all_neg_cost = (total_pos * c_fn) / len(y_true) * 1000.0
    best_i = int(np.argmin(costs))
    if all_neg_cost < costs[best_i]:
        return 1.0, float(all_neg_cost)
    return float(s_s[distinct[best_i]]), float(costs[best_i])


def summarize_probabilities(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    p_clip = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    prev = float(y_true.mean())
    brier = float(brier_score_loss(y_true, p_clip))
    brier_ref = prev * (1.0 - prev)
    return {
        "model": name,
        "pr_auc": float(average_precision_score(y_true, p_clip)),
        "roc_auc": float(roc_auc_score(y_true, p_clip)),
        "brier": brier,
        "bss": float(1.0 - brier / brier_ref),
        "log_loss": float(log_loss(y_true, p_clip)),
        "ece_q10": expected_calibration_error(y_true, p_clip, n_bins=10, strategy="quantile"),
        "mean_p": float(p_clip.mean()),
        "cost_t50": cost_per_1k(y_true, (p_clip >= 0.50).astype(int)),
        "cost_bayes": cost_per_1k(y_true, (p_clip >= BAYES_T).astype(int)),
    }


def stratified_bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = SEED
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    stats = {"pr_auc": [], "brier": [], "cost_per_1k": [], "mcc": []}
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yt, yp = y_true[idx], y_prob[idx]
        yhat = (yp >= threshold).astype(int)
        stats["pr_auc"].append(average_precision_score(yt, yp))
        stats["brier"].append(brier_score_loss(yt, yp))
        stats["cost_per_1k"].append(cost_per_1k(yt, yhat))
        stats["mcc"].append(matthews_corrcoef(yt, yhat))
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        for k, v in stats.items()
    }


def main() -> None:
    # --- 2. Generate 2% Imbalanced Dataset & Lock 3-Way Stratified Split ---
    X, y = make_classification(
        n_samples=25_000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        weights=[0.98, 0.02],
        flip_y=0.005,
        class_sep=1.2,
        random_state=SEED,
    )
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=SEED
    )  # 60% train, 20% val, 20% locked test

    prev_val = y_val.mean()
    print(f"Split sizes: train={len(y_train)}, val={len(y_val)} (pos={y_val.sum()}, prev={prev_val:.4f}), test={len(y_test)} (LOCKED)")
    print(f"Naive baselines on val: PR-AUC={prev_val:.4f}, ROC-AUC=0.5000, Brier={prev_val*(1-prev_val):.5f}, All-Neg Cost/1k=${prev_val*C_FN*1000:.2f}\n")

    # --- 3. Fit Raw, Balanced-Weight, and CV-Calibrated Models STRICTLY on Train ---
    rf_raw = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    rf_bal = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED
    )
    rf_sig = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        method="sigmoid",
        cv=5,
    )
    rf_iso = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        method="isotonic",
        cv=5,
    )

    candidates = {
        "rf_raw": rf_raw.fit(X_train, y_train),
        "rf_balanced_wt": rf_bal.fit(X_train, y_train),
        "rf_cal_sigmoid": rf_sig.fit(X_train, y_train),
        "rf_cal_isotonic": rf_iso.fit(X_train, y_train),
    }

    # --- 4. Evaluate Calibration & Ranking on Validation Split ---
    print("=== VALIDATION COMPARISON (pre-thresholding + t=0.50 vs Bayes t*=0.0476) ===")
    val_probs: dict[str, np.ndarray] = {}
    val_summaries: dict[str, dict[str, float]] = {}
    for name, mdl in candidates.items():
        p_val = mdl.predict_proba(X_val)[:, 1]
        val_probs[name] = p_val
        s = summarize_probabilities(name, y_val, p_val)
        val_summaries[name] = s
        print(
            f"{name:16s} | PR-AUC={s['pr_auc']:.4f} | ROC={s['roc_auc']:.4f} | "
            f"Brier={s['brier']:.5f} (BSS={s['bss']:.3f}) | LogLoss={s['log_loss']:.4f} | "
            f"ECE_q={s['ece_q10']:.4f} | mean_p={s['mean_p']:.4f} | "
            f"Cost@0.5=${s['cost_t50']:.1f} | Cost@Bayes=${s['cost_bayes']:.1f}"
        )

    # Select best calibrated candidate strictly on validation Log Loss / Brier
    best_name = min(
        ["rf_cal_sigmoid", "rf_cal_isotonic"],
        key=lambda k: (val_summaries[k]["brier"], val_summaries[k]["log_loss"]),
    )
    best_model = candidates[best_name]
    p_val_best = val_probs[best_name]

    # Inspect reliability table for winning calibrated model on val
    prob_true, prob_pred = calibration_curve(y_val, p_val_best, n_bins=8, strategy="quantile")
    print(f"\nSelected calibrator on val: {best_name}")
    print("Quantile reliability bins (val): " + ", ".join(
        f"(pred={pp:.4f}, obs={pt:.4f})" for pp, pt in zip(prob_pred, prob_true)
    ))

    # --- 5. Threshold Optimization on Validation (and Cross-Check via TunedThresholdClassifierCV) ---
    t_val_emp, val_cost_emp = sweep_cost_thresholds(y_val, p_val_best, C_FP, C_FN)
    val_cost_bayes = cost_per_1k(y_val, (p_val_best >= BAYES_T).astype(int))
    print(
        f"\nValidation threshold check ({best_name}): "
        f"Bayes t*={BAYES_T:.4f} -> ${val_cost_bayes:.2f}/1k | "
        f"Empirical val sweep t={t_val_emp:.4f} -> ${val_cost_emp:.2f}/1k"
    )

    # Also demonstrate CV-scoped threshold tuning inside train (sklearn >= 1.5)
    neg_cost_scorer = make_scorer(lambda yt, yp: -cost_per_1k(yt, yp), greater_is_better=True)
    tuned_cv = TunedThresholdClassifierCV(
        best_model, scoring=neg_cost_scorer, cv=5, thresholds=200, random_state=SEED
    ).fit(X_train, y_train)
    print(f"TunedThresholdClassifierCV (OOF on train): t_oof={tuned_cv.best_threshold_:.4f}")

    # Freeze operating threshold (use Bayes t* when calibrated and within val noise of empirical sweep)
    frozen_t = BAYES_T

    # --- 6. SINGLE-SHOT LOCKED TEST EVALUATION ---
    p_test = best_model.predict_proba(X_test)[:, 1]
    y_test_pred = (p_test >= frozen_t).astype(int)
    test_summary = summarize_probabilities(best_name, y_test, p_test)
    cis = stratified_bootstrap_ci(y_test, p_test, threshold=frozen_t, n_boot=1000, seed=SEED)
    cm_raw = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    cm_norm = confusion_matrix(y_test, y_test_pred, labels=[0, 1], normalize="true")

    print("\n=== LOCKED TEST-SET EVALUATION (SINGLE SHOT) ===")
    print(f"Frozen model={best_name}, Frozen threshold t*={frozen_t:.4f}")
    print(f"PR-AUC:       {test_summary['pr_auc']:.4f}  (95% CI: [{cis['pr_auc'][0]:.4f}, {cis['pr_auc'][1]:.4f}])")
    print(f"ROC-AUC:      {test_summary['roc_auc']:.4f}")
    print(f"Brier Score:  {test_summary['brier']:.5f} (95% CI: [{cis['brier'][0]:.5f}, {cis['brier'][1]:.5f}], BSS={test_summary['bss']:.3f})")
    print(f"Log Loss:     {test_summary['log_loss']:.4f}, Quantile ECE: {test_summary['ece_q10']:.4f}")
    print(f"MCC @ t*:     {matthews_corrcoef(y_test, y_test_pred):.4f}  (95% CI: [{cis['mcc'][0]:.4f}, {cis['mcc'][1]:.4f}])")
    print(f"Balanced Acc: {balanced_accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Cost / 1k @ t*:   ${cost_per_1k(y_test, y_test_pred):.2f} (95% CI: [${cis['cost_per_1k'][0]:.2f}, ${cis['cost_per_1k'][1]:.2f}])")
    print(f"Cost / 1k @ 0.50: ${test_summary['cost_t50']:.2f} (naive default comparison)")
    print(f"Raw confusion matrix [[TN, FP], [FN, TP]]:\n{cm_raw}")
    print(f"Row-normalized confusion matrix:\n{np.round(cm_norm, 4)}")


if __name__ == "__main__":
    main()
```

---

## Expected Behavior & Diagnostic Interpretation

When executed, expect the following structural findings:
1. **`rf_balanced_wt` breaks Bayes thresholding:** Even though its ROC-AUC and PR-AUC are competitive, `class_weight="balanced"` inflates `mean_p` far above the true $2\%$ prevalence (large ECE and poor Brier Score). Applying $t^* = 0.0476$ directly to `rf_balanced_wt` produces excessive false positives and dramatically higher cost than calibrated models.
2. **Calibration repairs probability semantics:** `rf_cal_sigmoid` and `rf_cal_isotonic` pull `mean_p` close to $0.02$, reduce Log Loss and quantile ECE, and align theoretical Bayes $t^* = 0.0476$ closely with the empirical validation optimum.
3. **Default $t = 0.50$ fails asymmetric costs:** At $2\%$ prevalence with $20\times$ higher FN cost than FP cost, $t = 0.50$ misses the majority of positives, yielding substantially higher cost per 1,000 cases than $t^* = 0.0476$.
4. **Locked test CIs quantify minority-class uncertainty:** With ~100 positives in `test` ($2\%$ of $5{,}000$), bootstrap 95% CIs on PR-AUC and cost per 1,000 cases remain non-trivially wide—demonstrating why point estimates alone should never be reported without uncertainty bounds.
