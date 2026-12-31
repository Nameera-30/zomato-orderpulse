"""Day 12: Recall@3 and MRR for the hybrid retriever; tunes alpha on the labelled queries.

Recall@3: a query is a hit if ANY of its relevant clauses is in the top 3.
MRR: mean of 1 / (rank of the first relevant clause).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orderpulse.rag.retriever import CONFIG_PATH, HybridRetriever

QUERIES = Path("eval_sets/rag_queries.jsonl")
ALPHAS = [0.0, 0.5, 0.6, 0.7, 0.8, 1.0]
TUNE_RANGE = (0.5, 0.8)  # PRD: alpha in [0.5, 0.8]
Comps = dict[str, tuple[np.ndarray, np.ndarray]]


def load_queries(path: Path = QUERIES) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def check_labels(r: HybridRetriever, queries: list[dict[str, Any]]) -> None:
    unknown = {c for q in queries for c in q["relevant"]} - set(r.ids)
    if unknown:
        raise ValueError(f"labels not in the index: {sorted(unknown)}")


def evaluate(r: HybridRetriever, queries: list[dict[str, Any]],
             comps: Comps, alpha: float) -> pd.DataFrame:
    rows = []
    for q in queries:
        dense, sparse = comps[q["id"]]
        order = np.argsort(-r.combine(dense, sparse, alpha))
        ranked = [r.ids[i] for i in order]
        first = min(ranked.index(c) + 1 for c in q["relevant"])
        rows.append({"id": q["id"], "lang": q["lang"], "query": q["query"],
                     "first_rank": first, "top3": ranked[:3],
                     "hit3": first <= 3, "rr": 1.0 / first})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict[str, float]:
    return {
        "recall@3": float(df["hit3"].mean()),
        "recall@3 en": float(df.loc[df["lang"] == "en", "hit3"].mean()),
        "recall@3 hinglish": float(df.loc[df["lang"] == "hinglish", "hit3"].mean()),
        "MRR": float(df["rr"].mean()),
    }


def pick_alpha(r: HybridRetriever, queries: list[dict[str, Any]], comps: Comps) -> float:
    """Best Recall@3, then best MRR, among alphas in TUNE_RANGE. Ties go to the higher alpha."""
    cands = sorted((a for a in ALPHAS if TUNE_RANGE[0] <= a <= TUNE_RANGE[1]), reverse=True)

    def key(a: float) -> tuple[float, float]:
        df = evaluate(r, queries, comps, a)
        return float(df["hit3"].mean()), float(df["rr"].mean())

    return max(cands, key=key)


def main() -> None:
    r = HybridRetriever()
    queries = load_queries()
    check_labels(r, queries)
    comps: Comps = {q["id"]: r.components(q["query"]) for q in queries}
    n_h = sum(1 for q in queries if q["lang"] == "hinglish")
    print(f"{len(queries)} queries ({n_h} Hinglish)\n")

    table = pd.DataFrame({a: summarise(evaluate(r, queries, comps, a)) for a in ALPHAS}).T.round(3)
    table.index.name = "alpha"
    print(table.to_string())
    Path("reports").mkdir(exist_ok=True)
    table.to_csv("reports/rag_alpha_table.csv")

    # Honest check: choose alpha on half of the queries, measure on the other half.
    held = pick_alpha(r, queries[0::2], comps)
    hold_df = evaluate(r, queries[1::2], comps, held)
    print(f"\nheld-out check: alpha {held} chosen on even queries -> "
          f"Recall@3 {hold_df['hit3'].mean():.3f} on the other half")

    best = pick_alpha(r, queries, comps)
    final = evaluate(r, queries, comps, best)
    s = summarise(final)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps({
        "alpha": best, "recall_at_3": round(s["recall@3"], 3),
        "mrr": round(s["MRR"], 3), "n_queries": len(queries)}, indent=1), encoding="utf-8")
    print(f"\nchosen alpha = {best} | Recall@3 {s['recall@3']:.3f} | MRR {s['MRR']:.3f}"
          f"  (target Recall@3 >= 0.90)")

    miss = final[~final["hit3"]]
    if len(miss):
        print("\nMissed in top 3:")
        for rec in miss.to_dict("records"):
            print(f"  {rec['id']} [{rec['lang']}] {rec['query']!r} -> got {rec['top3']}, "
                  f"first relevant at rank {rec['first_rank']}")


if __name__ == "__main__":
    main()