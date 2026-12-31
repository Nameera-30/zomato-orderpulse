"""Day 11: MiniLM embeddings, L2-normalised so that cosine similarity = dot product."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
_model: SentenceTransformer | None = None


def l2_normalize(x: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype("float32")


def embed(texts: list[str]) -> NDArray[np.float32]:
    """Embed texts and L2-normalise. The model is loaded once and reused."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    vecs = _model.encode(texts, batch_size=64, show_progress_bar=False)
    return l2_normalize(np.asarray(vecs, dtype="float32"))
