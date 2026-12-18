"""The agent's tools: deterministic functions over the indexes and the graph.

  vector_search(query)   hybrid search over every unit type (dense + BM25 + image, RRF, reranker)
  table_lookup(query)    the same, restricted to tables and table rows
  warning_search(query)  advisories only (top 3), when the question is about doing a task
  figure_search(query)   figure-only search (caption/labels/description text + SigLIP image)
  graph_expand(ids)      procedure context, references, entity bridges, advisories (config D only)

Each search tool returns (element id, reranker score) pairs in rank order.
"""

from __future__ import annotations

from typing import Any

from mmrag.graph.expand import Expansion, graph_expand


class Tools:
    def __init__(self, retriever: Any, graph: Any | None, expand_cfg: dict[str, Any], k: int = 8) -> None:
        self.r, self.g, self.expand_cfg, self.k = retriever, graph, expand_cfg, k

    def vector_search(self, query: str) -> list[tuple[str, float]]:
        return [(h.id, h.score) for h in self.r.search(query, k=self.k)]

    def table_lookup(self, query: str) -> list[tuple[str, float]]:
        return [(h.id, h.score) for h in self.r.search(query, k=self.k, types=["table", "table_row"])]

    def warning_search(self, query: str) -> list[tuple[str, float]]:
        """Advisories only (WARNING / CAUTION / NOTE), for safety-relevant questions."""
        return [(h.id, h.score) for h in self.r.search(query, k=3, types=["warning"], use_image=False)]

    def figure_search(self, query: str) -> list[tuple[str, float]]:
        return [(h.id, h.score) for h in self.r.search_figures(query, k=min(self.k, 5))]

    def graph_expand(self, seeds: list[str]) -> Expansion:
        if self.g is None:
            raise RuntimeError("graph_expand is not available in this config")
        return graph_expand(self.g, seeds, self.expand_cfg)

    def score(self, query: str, ids: list[str]) -> dict[str, float]:
        """Cross-encoder scores of `ids` against `query` (used for graph-added elements)."""
        if not ids or self.r.reranker is None:
            return {i: 0.0 for i in ids}
        clip = int(self.r.cfg["hybrid"]["rerank_max_chars"])
        texts = [self.r.ix.units[i]["text"][:clip] if i in self.r.ix.units else "" for i in ids]
        return dict(zip(ids, self.r.reranker(query, texts)))
