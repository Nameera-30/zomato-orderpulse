"""Day 10: cost-based threshold and refund savings (PRD 5.7). All costs in INR per 1,000 orders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

C_REACTIVE, C_PROACTIVE, C_FALSE_ALARM = 95.0, 35.0, 12.0
TAUS = np.linspace(0.05, 0.95, 91)


def cost_at(y: np.ndarray, p: np.ndarray, tau: float, c_re: float = C_REACTIVE,
            c_pro: float = C_PROACTIVE, c_fa: float = C_FALSE_ALARM) -> float:
    """Cost(tau) = FN*C_reactive + FP*C_false_alarm + TP*C_proactive, per 1,000 orders."""
    pred = p >= tau
    pos = np.asarray(y) == 1
    tp = np.sum(pred & pos)
    fp = np.sum(pred & ~pos)
    fn = np.sum(~pred & pos)
    return float((fn * c_re + fp * c_fa + tp * c_pro) / len(y) * 1000)


def baseline_cost(y: np.ndarray, c_re: float = C_REACTIVE) -> float:
    """Today's reactive process: every breach is found by the customer."""
    return float(np.sum(np.asarray(y) == 1) * c_re / len(y) * 1000)


def cost_curve(y: np.ndarray, p: np.ndarray, **kw: float) -> np.ndarray:
    return np.array([cost_at(y, p, t, **kw) for t in TAUS])


def best_tau(y: np.ndarray, p: np.ndarray, **kw: float) -> float:
    """tau* = argmin Cost(tau) over 0.05 .. 0.95."""
    return float(TAUS[int(np.argmin(cost_curve(y, p, **kw)))])


def savings_table(y_val: np.ndarray, p_val: np.ndarray,
                  y_test: np.ndarray, p_test: np.ndarray) -> pd.DataFrame:
    """tau* is chosen on validation, savings are measured on test; C_reactive +-30%."""
    rows = []
    for scale in (0.7, 1.0, 1.3):
        c_re = C_REACTIVE * scale
        tau = best_tau(y_val, p_val, c_re=c_re)
        base = baseline_cost(y_test, c_re)
        cost = cost_at(y_test, p_test, tau, c_re=c_re)
        rows.append({"C_reactive": round(c_re, 1), "tau_star": tau,
                     "baseline_per_1000": base, "orderpulse_per_1000": cost,
                     "savings_per_1000": base - cost,
                     "savings_pct": 100 * (base - cost) / base})
    return pd.DataFrame(rows)


def plot_cost(y: np.ndarray, p: np.ndarray, tau: float, path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(TAUS, cost_curve(y, p), label="Cost(tau)")
    ax.axhline(baseline_cost(y), ls="--", c="gray", label="reactive baseline")
    ax.axvline(tau, c="red", ls=":", label=f"tau* = {tau:.2f}")
    ax.set_xlabel("threshold tau")
    ax.set_ylabel("Rs per 1,000 orders")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)