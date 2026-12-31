"""Day 12: hybrid policy retrieval.

score = alpha * cosine + (1 - alpha) * BM25_norm   (BM25 min-max normalised to [0, 1])
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from orderpulse.rag.embedder import embed
from orderpulse.rag.index import OUT, PolicyIndex, tokenize

CONFIG_PATH = OUT / "retrieval_config.json"
DEFAULT_ALPHA = 0.7
GOLD_BOOST = 0.15  # added to Gold-section clauses when the customer is Gold


@dataclass(frozen=True)
class Hit:
    """One retrieved clause with its hybrid score."""

    clause_id: str
    section: str
    title: str
    text: str
    max_credit_inr: int | None
    score: float


def load_alpha(path: Path = CONFIG_PATH) -> float:
    """Alpha saved by rag_eval, else the default."""
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["alpha"])
    return DEFAULT_ALPHA


class HybridRetriever:
    """Dense (FAISS cosine) + keyword (BM25) search over the policy clauses."""

    def __init__(self, index: PolicyIndex | None = None, alpha: float | None = None) -> None:
        self.px = index or PolicyIndex.load()
        self.alpha = load_alpha() if alpha is None else alpha
        self.chunks = self.px.chunks.reset_index(drop=True)
        self.ids: list[str] = self.chunks["clause_id"].astype(str).tolist()
        self.sections = self.chunks["section"].astype(str).to_numpy()

    def components(self, query: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (cosine score, min-max normalised BM25 score) for EVERY clause."""
        n = len(self.ids)
        scores, idx = self.px.index.search(embed([query]), n)
        dense = np.zeros(n)
        dense[idx[0]] = scores[0]
        raw = np.asarray(self.px.bm25.get_scores(tokenize(query)), dtype=float)
        span = raw.max() - raw.min()
        sparse = (raw - raw.min()) / span if span > 0 else np.zeros(n)
        return dense, sparse

    @staticmethod
    def combine(dense: NDArray[np.float64], sparse: NDArray[np.float64],
                alpha: float) -> NDArray[np.float64]:
        return alpha * dense + (1 - alpha) * sparse

    def search(self, query: str, k: int = 5, section: str | None = None,
               is_gold: bool = False, alpha: float | None = None) -> list[Hit]:
        """Top-k clauses. `section` is a hard metadata filter; `is_gold` boosts Gold clauses."""
        a = self.alpha if alpha is None else alpha
        dense, sparse = self.components(query)
        score = self.combine(dense, sparse, a)
        if is_gold:
            score = score + GOLD_BOOST * (self.sections == "gold")
        if section is not None:
            score = np.where(self.sections == section, score, -np.inf)
        hits: list[Hit] = []
        for i in np.argsort(-score)[:k]:
            if not np.isfinite(score[i]):
                break
            row = self.chunks.iloc[int(i)]
            cap = row["max_credit_inr"]
            hits.append(Hit(
                str(row["clause_id"]), str(row["section"]), str(row["title"]),
                str(row["text"]), None if pd.isna(cap) else int(cap), float(score[i])))
        return hits