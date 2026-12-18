"""Config A, standard RAG: the top hybrid hits (dense + BM25 + image, RRF, reranker)."""

from __future__ import annotations

from typing import Any

from mmrag.common.schemas import TraceStep


def retrieve_standard(retriever: Any, question: str, max_items: int) -> tuple[list[str], list[str], list[TraceStep]]:
    hits = retriever.search(question, k=max_items)
    trace = [TraceStep(node="retrieve", detail={
        "method": "hybrid", "hits": [{"id": h.id, "score": round(h.score, 4), "ranks": h.ranks} for h in hits],
        "timing": {k: round(v, 3) for k, v in retriever.last_timing.items()}},
        duration_s=round(sum(retriever.last_timing.values()), 3))]
    return [h.id for h in hits], [], trace
