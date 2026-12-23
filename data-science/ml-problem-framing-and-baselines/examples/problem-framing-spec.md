# Worked Example: Capacity-Constrained B2B SaaS Churn Retention Framing & Baseline Ladder

This example shows a complete, production-grade **Problem Framing Specification** followed by an **executable Python baseline ladder** comparing Level 0 (domain rule heuristic), Level 1 (`DummyClassifier`), and Level 2 (`LogisticRegression`) on proper scoring rules and expected net business value under a weekly outreach budget.

---

## Part 1: 1-Page Problem Framing Specification

### 1. Business Context & Ambiguous Ask
- **Original Stakeholder Ask:** *"Build an AI churn predictor so Customer Success can save more accounts."*
- **Reframed Decision Statement:** Every Monday at 06:00 UTC ($t_0$), rank active monthly-billed SMB accounts so the Customer Success (CS) team can select up to **$K = 250$ accounts/week** for a proactive retention outreach + 1-month fee credit offer.

### 2. Decision Mechanics & Operational Envelope
- **Unit of Prediction:** Active account ID on Monday snapshot $t_0$ (not yet canceled, tenure $\ge 30$ days).
- **Label Definition & Horizon:** $Y = 1$ if account cancels or fails to renew within $(t_0, t_0 + 30\text{ days}]$; $Y = 0$ otherwise.
- **Label Maturity Lag:** 30 days. Training and validation snapshots must end at least 30 days prior to the data extraction date so immature accounts are never falsely labeled `0`.
- **Action & Capacity:** CS team has capacity for at most **$K = 250$ calls/week**.
- **Latency SLA:** Weekly batch scoring (< 5 minutes total wall-clock on CPU; no real-time endpoint required).
- **Feedback Loop / Censoring Risk:** Accounts receiving retention calls have altered churn probabilities in future snapshots. **Mitigation:** Log `received_outreach` and hold out a 5% randomized control group among top-ranked accounts to measure true causal save rate $\gamma$ and prevent label contamination.

### 3. Economics & Expected Value Payoff Matrix
From historical retention pilots (observed averages, to be validated via randomized holdout):
- Expected retained lifetime value if saved: **\$600**
- Estimated conditional save rate when a true churner is contacted: $\gamma = 0.25$
- Direct outreach + offer cost per contacted account (agent time + expected credit): **$c = \$30$**
- Payoffs relative to **Do Nothing ($V_{\text{TN}} = \$0, V_{\text{FN}} = \$0$)**:
  - **False Positive ($a=1, Y=0$):** $V_{\text{FP}} = -\$30$ (wasted outreach + goodwill friction)
  - **True Positive ($a=1, Y=1$):** $V_{\text{TP}} = 0.25 \times \$600 - \$30 = +\$120$
- **Unconstrained Break-Even Threshold:**
  $$p^* = \frac{30}{120 + 30} = 0.20 \quad (20.0\%)$$
- **Constrained Policy:** Contact an account only if $\hat{p}_i > 0.20$ (positive expected value), ranked descending by $\Delta EV_i = \hat{p}_i \cdot 120 - (1 - \hat{p}_i) \cdot 30$, capped at $K = 250$ accounts/week.

### 4. ML Necessity Gate Verdict
- **Can a deterministic rule solve this?** Current Level 0 CS heuristic ("contact accounts with logins down > 50% or $\ge 2$ support tickets") captures obvious disengagement, but misses silent churn driven by billing failures, seat contraction, and plan-feature mismatch.
- **Verdict:** **Proceed to Level 2 baseline** (calibrated `LogisticRegression` on tabular snapshot features). Reject deep learning / LLMs: tabular behavioral metrics (< 20 features), weekly batch CPU job, and interpretability needed for CS talking points.
- **Promotion Criterion:** Level 2 must beat Level 0 on held-out temporal validation net business value by **$\ge +\$1{,}500/\text{week}$** with a 95% paired bootstrap CI strictly above zero before considering Level 3 GBDTs.

### 5. Offline-to-Online Metric Chain
- **Surrogate Loss:** Binary cross-entropy (`log_loss`) — strictly proper for calibrated probabilities.
- **Offline Metrics:** Primary = **Net Expected Value at $K=250$ (with $\Delta EV > 0$ filter)**; Secondary = **PR-AUC**, **Log-loss**, **Brier score** (calibration check).
- **Online KPI:** Incremental 90-day retained gross margin net of outreach/credit cost measured via randomized 5% control holdout (hand off experimental power sizing to `experimental-design-and-causal-inference`).

---

## Part 2: Executable Python Baseline Ladder Script

This self-contained script generates a realistic temporal churn dataset (with point-in-time snapshot features and an intentional time split), evaluates **Level 0 (Rule Heuristic)**, **Level 1 (`DummyClassifier`)**, and **Level 2 (`LogisticRegression`)**, and computes a **paired bootstrap 95% CI** for the lift of Level 2 over Level 0.

> **Environment note:** Requires Python 3.10+, `numpy >= 1.26`, `pandas >= 2.2`, `scikit-learn >= 1.5`.

```python
"""Executable baseline ladder for capacity-constrained churn retention framing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_synthetic_churn_snapshots(
    n_train: int = 8000,
    n_val: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Simulate time-ordered Monday account snapshots with realistic noise & missingness."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_val

    plan_tier = rng.choice(["starter", "growth", "pro"], size=n_total, p=[0.55, 0.30, 0.15])
    tenure_days = rng.integers(30, 730, size=n_total)
    days_since_login = rng.exponential(scale=8.0, size=n_total).clip(0, 60)
    login_ratio_30d = rng.lognormal(mean=-0.05, sigma=0.45, size=n_total).clip(0.05, 3.0)
    support_tickets_30d = rng.poisson(lam=0.8, size=n_total)
    failed_payments_60d = rng.binomial(n=2, p=0.07, size=n_total)
    seat_utilization = rng.beta(a=2.5, b=2.0, size=n_total)

    # Inject 4% MAR missingness in telemetry columns
    miss_mask = rng.random(n_total) < 0.04
    seat_utilization_obs = seat_utilization.astype(float)
    seat_utilization_obs[miss_mask] = np.nan

    # True underlying log-odds (~14% base churn rate)
    tier_effect = np.where(plan_tier == "starter", 0.45, np.where(plan_tier == "growth", 0.0, -0.55))
    logits = (
        -2.35
        + tier_effect
        - 0.0018 * tenure_days
        + 0.055 * days_since_login
        - 0.95 * np.log(login_ratio_30d)
        + 0.38 * support_tickets_30d
        + 1.25 * failed_payments_60d
        - 1.30 * seat_utilization
    )
    prob_churn = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, prob_churn).astype(int)

    df = pd.DataFrame({
        "plan_tier": plan_tier,
        "tenure_days": tenure_days,
        "days_since_login": days_since_login,
        "login_ratio_30d": login_ratio_30d,
        "support_tickets_30d": support_tickets_30d,
        "failed_payments_60d": failed_payments_60d,
        "seat_utilization": seat_utilization_obs,
    })

    # Strict temporal split (train = earlier snapshots, val = later week)
    return (
        df.iloc[:n_train].reset_index(drop=True),
        y[:n_train],
        df.iloc[n_train:].reset_index(drop=True),
        y[n_train:],
    )


def level0_domain_rule_score(df: pd.DataFrame) -> np.ndarray:
    """Level 0: Existing CS heuristic score (login drop > 50% or >= 2 support tickets)."""
    score = (
        2.0 * (df["login_ratio_30d"] < 0.50).astype(float)
        + 1.5 * (df["support_tickets_30d"] >= 2).astype(float)
        + 0.5 * (df["days_since_login"] > 14.0).astype(float)
    )
    return score.to_numpy(dtype=float)


def select_actions_top_k(
    scores: np.ndarray,
    k: int,
    min_score: float | None = None,
) -> np.ndarray:
    """Return boolean action mask for top-k candidates optionally gated by min_score."""
    n = len(scores)
    act = np.zeros(n, dtype=bool)
    k = min(max(int(k), 0), n)
    if k == 0:
        return act
    eligible = np.ones(n, dtype=bool) if min_score is None else (scores > min_score)
    eligible_idx = np.flatnonzero(eligible)
    if len(eligible_idx) == 0:
        return act
    order = np.argsort(-scores[eligible_idx], kind="mergesort")
    chosen = eligible_idx[order[: min(k, len(eligible_idx))]]
    act[chosen] = True
    return act


def net_business_value(
    y_true: np.ndarray,
    act_mask: np.ndarray,
    v_tp: float = 120.0,
    v_fp: float = -30.0,
) -> tuple[float, int, int]:
    """Compute net expected business value, action count, and true positives caught."""
    tp = int(np.sum(act_mask & (y_true == 1)))
    fp = int(np.sum(act_mask & (y_true == 0)))
    return tp * v_tp + fp * v_fp, int(np.sum(act_mask)), tp


def paired_bootstrap_lift_ci(
    y_true: np.ndarray,
    act_a: np.ndarray,
    act_b: np.ndarray,
    v_tp: float = 120.0,
    v_fp: float = -30.0,
    n_boot: int = 2000,
    seed: int = 123,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for Value(act_b) - Value(act_a) on per-row payoffs."""
    rng = np.random.default_rng(seed)
    payoff_a = np.where(act_a, np.where(y_true == 1, v_tp, v_fp), 0.0)
    payoff_b = np.where(act_b, np.where(y_true == 1, v_tp, v_fp), 0.0)
    diff = payoff_b - payoff_a
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_totals = diff[idx].sum(axis=1)
    point = float(diff.sum())
    lo, hi = np.quantile(boot_totals, [0.025, 0.975])
    return point, float(lo), float(hi)


def main() -> None:
    X_train, y_train, X_val, y_val = generate_synthetic_churn_snapshots()
    budget_k = 250
    v_tp, v_fp = 120.0, -30.0
    p_star = abs(v_fp) / (v_tp + abs(v_fp))  # 0.20

    num_cols = [
        "tenure_days",
        "days_since_login",
        "login_ratio_30d",
        "support_tickets_30d",
        "failed_payments_60d",
        "seat_utilization",
    ]
    cat_cols = ["plan_tier"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    # Level 0: Domain Rule Heuristic (act on top-K accounts triggering >= 1 rule)
    l0_scores = level0_domain_rule_score(X_val)
    l0_act = select_actions_top_k(l0_scores, k=budget_k, min_score=0.0)

    # Level 1: Dummy Prior Baseline (act on K random/first accounts to measure naive outreach)
    l1_model = DummyClassifier(strategy="prior")
    l1_model.fit(X_train, y_train)
    l1_probs = l1_model.predict_proba(X_val)[:, 1]
    # Note: Dummy prior (~0.14) < p_star (0.20), so EV-gated policy wisely takes 0 actions;
    # we also show ungated top-K to illustrate the cost of untargeted outreach.
    l1_act_ungated = select_actions_top_k(l1_probs, k=budget_k, min_score=None)

    # Level 2: Regularized Logistic Regression (EV-gated + Top-K capacity)
    l2_model = Pipeline([
        ("pre", preprocessor),
        ("clf", LogisticRegression(C=1.0, max_iter=1000)),
    ])
    l2_model.fit(X_train, y_train)
    l2_probs = l2_model.predict_proba(X_val)[:, 1]
    l2_act = select_actions_top_k(l2_probs, k=budget_k, min_score=p_star)

    results = []
    for name, scores, act, is_prob in [
        ("L0_domain_rule", l0_scores, l0_act, False),
        ("L1_dummy_ungated_topK", l1_probs, l1_act_ungated, True),
        ("L2_logistic_ev_topK", l2_probs, l2_act, True),
    ]:
        val_dollars, n_act, tp = net_business_value(y_val, act, v_tp=v_tp, v_fp=v_fp)
        results.append({
            "baseline": name,
            "actions": n_act,
            "true_churners_caught": tp,
            "precision_at_act": round(tp / n_act, 3) if n_act > 0 else 0.0,
            "pr_auc": round(float(average_precision_score(y_val, scores)), 4),
            "log_loss": round(float(log_loss(y_val, scores, labels=[0, 1])), 4) if is_prob else None,
            "brier": round(float(brier_score_loss(y_val, scores)), 4) if is_prob else None,
            "net_value_usd": round(val_dollars, 2),
        })

    summary = pd.DataFrame(results)
    lift, ci_lo, ci_hi = paired_bootstrap_lift_ci(y_val, l0_act, l2_act, v_tp=v_tp, v_fp=v_fp)

    print(f"Validation N={len(y_val)}, Base Churn Rate={y_val.mean():.3%}, Break-Even p*={p_star:.1%}\n")
    print(summary.to_string(index=False))
    print(f"\nPaired Bootstrap Lift (L2 - L0): ${lift:,.2f}/week (95% CI: [${ci_lo:,.2f}, ${ci_hi:,.2f}])")
    if ci_lo > 0 and lift >= 1500.0:
        print("Promotion Decision: PASS -> Proceed to feature-engineering & model-validation-and-data-leakage-audit.")
    else:
        print("Promotion Decision: HOLD -> Lift does not clear economic materiality bar; keep Level 0 or revisit features.")


if __name__ == "__main__":
    main()
```

### Interpreting the Baseline Ladder Output
- **Why `L1_dummy_ungated_topK` loses money:** Because the base churn rate (~14%) is below the break-even threshold $p^* = 20\%$, blindly calling 250 accounts destroys value. An EV-gated Dummy baseline correctly makes 0 calls (\$0 value).
- **Why `L0_domain_rule` is essential:** It captures the real operational status quo. Even if `L2_logistic` has a great ROC-AUC, it only justifies ML maintenance if its net dollar lift over `L0_domain_rule` has a bootstrap 95% CI comfortably above the operational break-even bar.
- **Next Handoff:** Once Level 2 clears the gate, hand off to `feature-engineering` and `model-validation-and-data-leakage-audit` (rolling-origin temporal CV + account-level leakage audit), and coordinate with `experimental-design-and-causal-inference` to verify the assumed save rate $\gamma = 0.25$ via a live randomized control holdout.
