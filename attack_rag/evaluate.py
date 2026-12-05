"""Retrieval evaluation on held-out ATT&CK procedure examples.

ATT&CK records thousands of real observations of the form "APT29 has used
encoded PowerShell commands..." each linked to one technique. Those sentences
are never indexed (only technique descriptions are), so they work as a labelled
test set: the query is the observation, the answer key is its technique.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .corpus import Procedure
from .retrieve import Retriever

KS = (1, 5, 10)


@dataclass
class Result:
    retriever: str
    n: int
    recall: dict[int, float]  # exact technique ID in top k
    parent_recall: dict[int, float]  # right technique family (T1055 for T1055.011) in top k
    mrr: float  # mean reciprocal rank of the exact ID, within the top max(KS)


def sample(procedures: list[Procedure], n: int, seed: int = 0) -> list[Procedure]:
    rng = random.Random(seed)
    return rng.sample(procedures, min(n, len(procedures)))


def evaluate(retriever: Retriever, queries: list[Procedure]) -> Result:
    depth = max(KS)
    hits = {k: 0 for k in KS}
    parent_hits = {k: 0 for k in KS}
    rr = 0.0
    for q in queries:
        ranked = [h.tid for h in retriever.search(q.text, depth)]
        parents = [t.split(".")[0] for t in ranked]
        if q.tid in ranked:
            rr += 1 / (ranked.index(q.tid) + 1)
        for k in KS:
            hits[k] += q.tid in ranked[:k]
            parent_hits[k] += q.tid.split(".")[0] in parents[:k]
    n = len(queries) or 1
    return Result(
        retriever=retriever.name,
        n=len(queries),
        recall={k: hits[k] / n for k in KS},
        parent_recall={k: parent_hits[k] / n for k in KS},
        mrr=rr / n,
    )


def to_markdown(results: list[Result]) -> str:
    head = "| Retriever | " + " | ".join(f"Recall@{k}" for k in KS) + " | MRR | Family Recall@5 |"
    sep = "|---" * (len(KS) + 3) + "|"
    rows = [
        f"| {r.retriever} | " + " | ".join(f"{r.recall[k]:.3f}" for k in KS)
        + f" | {r.mrr:.3f} | {r.parent_recall[5]:.3f} |"
        for r in results
    ]
    return "\n".join([head, sep, *rows]) + f"\n\n{results[0].n} held-out procedure examples per retriever."
