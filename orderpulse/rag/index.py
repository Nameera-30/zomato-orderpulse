"""Day 11: build and load the FAISS (dense) + BM25 (keyword) policy index."""
from __future__ import annotations

import argparse
import pickle
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from orderpulse.rag.chunker import PolicyChunk, load_all_chunks
from orderpulse.rag.embedder import embed

OUT = Path("artifacts/index")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def chunk_text(c: PolicyChunk) -> str:
    return f"{c.title}. {c.text}"


def build_index(policy_dir: str = "data/policies", out_dir: Path = OUT) -> None:
    """Embed every clause, build IndexFlatIP (exact inner product) and a BM25 index."""
    chunks = load_all_chunks(policy_dir)
    texts = [chunk_text(c) for c in chunks]
    vecs = embed(texts)
    norms = np.linalg.norm(vecs, axis=1)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    bm25 = BM25Okapi([tokenize(t) for t in texts])

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    df = pd.DataFrame([asdict(c) for c in chunks])
    df["max_credit_inr"] = df["max_credit_inr"].astype("Int64")
    df.to_parquet(out_dir / "chunks.parquet", index=False)
    print(f"indexed {len(chunks)} clauses | vector dim {vecs.shape[1]} | "
          f"norms min {norms.min():.4f} max {norms.max():.4f} (should be 1.0)")


class PolicyIndex:
    """Loaded index with separate dense and keyword search (hybrid comes on Day 12)."""

    def __init__(self, index: Any, bm25: BM25Okapi, chunks: pd.DataFrame) -> None:
        self.index, self.bm25, self.chunks = index, bm25, chunks

    @classmethod
    def load(cls, out_dir: Path = OUT) -> "PolicyIndex":
        with open(out_dir / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)
        return cls(faiss.read_index(str(out_dir / "faiss.index")), bm25,
                   pd.read_parquet(out_dir / "chunks.parquet"))

    def dense(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        scores, idx = self.index.search(embed([query]), k)
        return [(str(self.chunks.iloc[i]["clause_id"]), float(s))
                for s, i in zip(scores[0], idx[0])]

    def sparse(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        s = self.bm25.get_scores(tokenize(query))
        top = np.argsort(s)[::-1][:k]
        return [(str(self.chunks.iloc[i]["clause_id"]), float(s[i])) for i in top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str, default=None)
    a = ap.parse_args()
    if a.build:
        build_index()
    if a.query:
        idx = PolicyIndex.load()
        print("dense :", [(c, round(s, 3)) for c, s in idx.dense(a.query)])
        print("bm25  :", [(c, round(s, 3)) for c, s in idx.sparse(a.query)])


if __name__ == "__main__":
    main()