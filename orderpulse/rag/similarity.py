"""Hand-written vector maths (PRD 5.2): dot product, L2 norm, cosine similarity."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def dot(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(np.sum(a * b))


def l2_norm(a: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.sum(a * a)))


def cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """cos(a, b) = (a . b) / (|a| |b|); only the direction matters, not the length."""
    return dot(a, b) / (l2_norm(a) * l2_norm(b))