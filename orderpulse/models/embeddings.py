"""Embed kitchen notes ONCE (not inside the training loop) and cache to Parquet."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # 384-d, handles Hinglish


def embed_texts(texts: list[str], model_name: str = MODEL_NAME) -> np.ndarray:
    """Return a float32 array [len(texts), 384]."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=64, show_progress_bar=False).astype("float32")


def main() -> None:
    """Embed the distinct notes and save data/processed/note_embeddings.parquet."""
    prep = pd.read_parquet("data/processed/prep_logs.parquet", columns=["kitchen_note"])
    notes = sorted(prep["kitchen_note"].dropna().unique())
    emb = embed_texts(notes)
    out = pd.DataFrame({"kitchen_note": notes, "embedding": emb.tolist()})
    out.to_parquet(Path("data/processed/note_embeddings.parquet"), index=False)
    print("distinct notes:", len(notes), "| embedding shape:", emb.shape)


if __name__ == "__main__":
    main()