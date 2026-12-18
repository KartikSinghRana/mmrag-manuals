"""Config B, graph RAG: hybrid hits -> graph_expand -> rerank the union -> top items,
plus the advisories the graph reached (up to `max_advisories`).

The pool always contains the hits config A would use, so the graph can only add
candidates; the cross-encoder decides which ones make the context.
"""

from __future__ import annotations

import time
from typing import Any

from mmrag.common.schemas import TraceStep
from mmrag.graph.expand import graph_expand

# advisories reached through the element, its procedure or a lead-in list rank before
# those reached only through the section
_PRIORITY = ("element advisory", "procedure advisory", "lead-in list item")


def retrieve_graph(retriever: Any, graph: Any, question: str, max_items: int, cfg: dict[str, Any],
                   expand_cfg: dict[str, Any]) -> tuple[list[str], list[str], list[TraceStep]]:
    trace: list[TraceStep] = []
    hits = retriever.search(question, k=max(max_items, int(cfg["n_seeds"])))
    trace.append(TraceStep(node="retrieve", detail={
        "method": "hybrid", "hits": [{"id": h.id, "score": round(h.score, 4), "ranks": h.ranks} for h in hits],
        "timing": {k: round(v, 3) for k, v in retriever.last_timing.items()}},
        duration_s=round(sum(retriever.last_timing.values()), 3)))
    seeds = [h.id for h in hits[: int(cfg["n_seeds"])]]
    t0 = time.perf_counter()
    exp = graph_expand(graph, seeds, expand_cfg)
    t_exp = time.perf_counter() - t0

    score = {h.id: h.score for h in hits}
    pool = [h.id for h in hits] + [a for a in exp.added if a not in score]
    t0 = time.perf_counter()
    new = [a for a in pool if a not in score]
    texts = lambda ids: [retriever.ix.units[i]["text"][: int(retriever.cfg["hybrid"]["rerank_max_chars"])]
                         if i in retriever.ix.units else "" for i in ids]  # noqa: E731
    if cfg.get("rerank_pool", True) and retriever.reranker is not None and new:
        score.update(zip(new, retriever.reranker(question, texts(new))))
    else:
        score.update({a: float("-inf") for a in new})
    ranked = sorted(pool, key=lambda i: -score[i])  # stable: hybrid order breaks ties
    adv = [w for w in exp.warnings if w not in ranked[:max_items]]
    adv_score = dict(zip(adv, retriever.reranker(question, texts(adv)))) if (adv and retriever.reranker) else {}
    adv.sort(key=lambda w: (not exp.reasons.get(w, "").startswith(_PRIORITY), -adv_score.get(w, 0.0)))
    adv = adv[: int(cfg["max_advisories"])]
    t_rr = time.perf_counter() - t0
    trace.append(TraceStep(node="graph_expand", detail={
        "seeds": seeds, "added": exp.added, "advisories_reached": exp.warnings, "advisories_used": adv,
        "reasons": exp.reasons, "pool": len(pool), "reranked_new": len(new)},
        duration_s=round(t_exp + t_rr, 3)))
    return ranked, adv, trace
