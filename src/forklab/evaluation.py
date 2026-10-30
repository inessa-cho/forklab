"""Fixed evaluation contract: graded nDCG@10 and binary Recall@100, macro averaged."""

from __future__ import annotations

import math

VERSION = "ndcg-exp2-recall-positive-macro-v1"


def evaluate(
    rankings: dict[str, list[tuple[str, float]]], qrels: dict[str, dict[str, int]]
) -> dict[str, float]:
    if not qrels or set(rankings) != set(qrels):
        raise ValueError("Rankings and judgments must cover exactly the same nonempty query set.")
    ndcg, recall = [], []
    for query, judgments in qrels.items():
        order = [doc for doc, _ in rankings[query]]
        if len(order) != len(set(order)):
            raise ValueError("Duplicate document in ranking.")
        grades = [judgments.get(doc, 0) for doc in order[:10]]
        dcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))
        ideal = sorted(judgments.values(), reverse=True)[:10]
        idcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
        ndcg.append(dcg / idcg if idcg else 0.0)
        relevant = {doc for doc, grade in judgments.items() if grade > 0}
        recall.append(len(set(order[:100]) & relevant) / len(relevant) if relevant else 0.0)
    return {"ndcg@10": sum(ndcg) / len(ndcg), "recall@100": sum(recall) / len(recall)}
