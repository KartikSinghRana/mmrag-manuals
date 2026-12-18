"""Hybrid retrieval: bge-m3 dense + BM25 (+ SigLIP text->image for figures), fused with
RRF, then reranked with bge-reranker-v2-m3. Every setting is in configs/retrieval.yaml.

    r = HybridRetriever.from_disk()
    hits = r.search("torque for a 3/8 inch flared fitting", k=10)
    figs = r.search_figures("valve seat angles", k=5)
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mmrag.common import config
from mmrag.retrieval.fusion import rrf

log = logging.getLogger(__name__)

RerankFn = Callable[[str, list[str]], list[float]]


@dataclass
class Hit:
    id: str
    type: str
    score: float  # reranker score if reranked, else the RRF score
    rrf: float
    ranks: dict[str, int] = field(default_factory=dict)  # signal -> 1-based rank in that signal
    text: str = ""


class Indexes:
    """Everything `embed_text` and `embed_images` assembled, loaded once."""

    def __init__(self, units: list[dict[str, Any]], dense: Any, bm25: Any, image: Any | None) -> None:
        self.units = {u["id"]: u for u in units}
        self.order = [u["id"] for u in units]
        self.dense, self.bm25, self.image = dense, bm25, image
        self._by_type: dict[str, set[str]] = {}
        for u in units:
            self._by_type.setdefault(u["type"], set()).add(u["id"])

    def ids_of_types(self, types: Sequence[str]) -> set[str]:
        out: set[str] = set()
        for t in types:
            out |= self._by_type.get(t, set())
        return out

    @classmethod
    def load(cls, folder: Path | None = None) -> Indexes:
        from mmrag.indexing.bm25 import BM25Index
        from mmrag.indexing.embed import index_dir
        from mmrag.indexing.vector_index import VectorIndex

        folder = folder or index_dir()
        if not (folder / "units.jsonl").exists():
            raise FileNotFoundError(f"No index in {folder}. Run: python -m scripts.jobs run embed_text")
        units = [json.loads(line) for line in (folder / "units.jsonl").read_text(encoding="utf-8").splitlines() if line]
        image = VectorIndex.load(folder / "figure_image") if (folder / "figure_image" / "ids.json").exists() else None
        if image is None:
            log.warning("No image index; figure search uses text only. Run: python -m scripts.jobs run embed_images")
        return cls(units, VectorIndex.load(folder / "text_dense"), BM25Index.load(folder / "bm25"), image)


def model_reranker(batch_size: int | None = None) -> RerankFn:
    from mmrag.common import models

    cfg = config.load("models")["reranker"]

    def fn(query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = models.reranker().predict([(query, t) for t in texts],
                                           batch_size=int(batch_size or cfg.get("batch_size", 16)),
                                           show_progress_bar=False)
        return [float(s) for s in scores]

    return fn


class HybridRetriever:
    def __init__(self, indexes: Indexes, encoder: Any, reranker: RerankFn | None,
                 cfg: dict[str, Any] | None = None) -> None:
        self.ix = indexes
        self.encoder = encoder
        self.reranker = reranker
        self.cfg = cfg or config.load("retrieval")
        self.last_timing: dict[str, float] = {}

    @classmethod
    def from_disk(cls, rerank: bool = True) -> HybridRetriever:
        from mmrag.indexing.encoders import ModelEncoder

        return cls(Indexes.load(), ModelEncoder(), model_reranker() if rerank else None)

    # ---- signals -------------------------------------------------------------
    def signals(self, query: str, allowed: set[str] | None, use_image: bool,
                ks: dict[str, int]) -> dict[str, list[tuple[str, float]]]:
        out: dict[str, list[tuple[str, float]]] = {}
        t = time.perf_counter()
        qv = self.encoder.encode_texts([query])[0]
        out["dense"] = self.ix.dense.search(qv, k=ks["dense"], allowed=allowed)
        self.last_timing["dense_s"] = time.perf_counter() - t
        t = time.perf_counter()
        out["bm25"] = self.ix.bm25.search(query, k=ks["bm25"], allowed=allowed)
        self.last_timing["bm25_s"] = time.perf_counter() - t
        if use_image and self.ix.image is not None and ks.get("image", 0) > 0:
            t = time.perf_counter()
            iv = self.encoder.encode_image_queries([query])[0]
            out["image"] = [(i, s) for i, s in self.ix.image.search(iv, k=ks["image"], allowed=allowed)
                            if i in self.ix.units]
            self.last_timing["image_s"] = time.perf_counter() - t
        return out

    def fuse(self, sig: dict[str, list[tuple[str, float]]], weights: dict[str, float]) -> list[Hit]:
        names = list(sig)
        fused = rrf([[i for i, _ in sig[n]] for n in names], k=int(self.cfg["hybrid"]["rrf_k"]),
                    weights=[float(weights.get(n, 1.0)) for n in names])
        ranks = {n: {i: r for r, (i, _) in enumerate(sig[n], start=1)} for n in names}
        return [Hit(id=i, type=self.ix.units[i]["type"], score=s, rrf=s,
                    ranks={n: ranks[n][i] for n in names if i in ranks[n]}, text=self.ix.units[i]["text"])
                for i, s in fused]

    def rerank(self, query: str, hits: list[Hit], top: int) -> list[Hit]:
        if self.reranker is None or not hits:
            return hits
        head, tail = hits[:top], hits[top:]
        clip = int(self.cfg["hybrid"]["rerank_max_chars"])
        t = time.perf_counter()
        scores = self.reranker(query, [h.text[:clip] for h in head])
        self.last_timing["rerank_s"] = time.perf_counter() - t
        for h, s in zip(head, scores):
            h.score = s
        head.sort(key=lambda h: -h.score)  # stable: ties keep RRF order
        return head + tail

    # ---- public --------------------------------------------------------------
    def search(self, query: str, k: int | None = None, types: Sequence[str] | None = None,
               allowed: set[str] | None = None, rerank: bool | None = None,
               use_image: bool = True) -> list[Hit]:
        h = self.cfg["hybrid"]
        self.last_timing = {}
        allow = allowed
        if types:
            allow = self.ix.ids_of_types(types) if allow is None else allow & self.ix.ids_of_types(types)
        use_image = use_image and (not types or "figure" in types)
        sig = self.signals(query, allow, use_image, {"dense": int(h["dense_k"]), "bm25": int(h["bm25_k"]),
                                                     "image": int(h["image_k"])})
        hits = self.fuse(sig, h["weights"])
        if rerank if rerank is not None else h.get("rerank", True):
            hits = self.rerank(query, hits, int(h["rerank_k"]))
        return hits[: (k or int(h["final_k"]))]

    def search_figures(self, query: str, k: int = 5, rerank: bool | None = None) -> list[Hit]:
        f = self.cfg["figure_search"]
        self.last_timing = {}
        allow = self.ix.ids_of_types(["figure"])
        sig = self.signals(query, allow, True, {"dense": int(f["dense_k"]), "bm25": int(f["bm25_k"]),
                                                "image": int(f["image_k"])})
        hits = self.fuse(sig, f["weights"])
        if rerank if rerank is not None else self.cfg["hybrid"].get("rerank", True):
            hits = self.rerank(query, hits, int(self.cfg["hybrid"]["rerank_k"]))
        return hits[:k]
