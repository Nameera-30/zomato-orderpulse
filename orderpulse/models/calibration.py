"""Day 10: temperature scaling, ECE and reliability diagrams (PRD 5.5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit as sigmoid  # noqa: F401  (re-exported)


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per equal-width bin: mean predicted prob, observed rate, share of samples."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    conf, acc, share = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf.append(float(p[m].mean()))
            acc.append(float(y[m].mean()))
            share.append(float(m.mean()))
    return np.array(conf), np.array(acc), np.array(share)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error: sum over bins of share * |observed - predicted|."""
    conf, acc, share = reliability_bins(y, p, n_bins)
    return float(np.sum(share * np.abs(acc - conf)))


class TemperatureScaler:
    """p = sigmoid(logit / T [+ b]); T (and b) fitted by minimising NLL on validation data.

    T alone cannot move a biased prior (which pos_weight training creates), so the
    optional bias b is available as a documented fallback.
    """

    def __init__(self, with_bias: bool = False) -> None:
        self.with_bias = with_bias
        self.T = 1.0
        self.b = 0.0

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        z = torch.tensor(logits, dtype=torch.float64)
        t = torch.tensor(y, dtype=torch.float64)
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros(1, dtype=torch.float64, requires_grad=self.with_bias)
        params = [log_t] + ([bias] if self.with_bias else [])
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(z / torch.exp(log_t) + bias, t)
            loss.backward()
            return loss

        opt.step(closure)
        self.T = float(torch.exp(log_t).item())
        self.b = float(bias.item())
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(sigmoid(np.asarray(logits, dtype=np.float64) / self.T + self.b))


def plot_reliability(y: np.ndarray, curves: dict[str, np.ndarray], path: str | Path) -> None:
    """One reliability panel per entry in `curves` (e.g. before vs after scaling)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 5), squeeze=False)
    for ax, (title, p) in zip(axes[0], curves.items()):
        conf, acc, _ = reliability_bins(y, p)
        ax.plot([0, 1], [0, 1], "k--", label="perfect")
        ax.plot(conf, acc, "o-", label=f"model (ECE {ece(y, p):.3f})")
        ax.set_title(title)
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed breach rate")
        ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)