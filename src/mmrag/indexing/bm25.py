"""BM25 index over element text (bm25s), persisted to disk."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import bm25s

log = logging.getLogger(__name__)

try:  # optional English stemmer
    import Stemmer

    _STEMMER = Stemmer.Stemmer("english")
except ImportError:  # pragma: no cover
    _STEMMER = None


class BM25Index:
    def __init__(self, ids: list[str], retriever: bm25s.BM25) -> None:
        self.ids = ids
        self.retriever = retriever

    @classmethod
    def build(cls, ids: list[str], texts: list[str]) -> BM25Index:
        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=_STEMMER, show_progress=False)
        retriever = bm25s.BM25()
        retriever.index(tokens, show_progress=False)
        log.info("BM25 index built over %d texts", len(texts))
        return cls(list(ids), retriever)

    def search(self, query: str, k: int = 50, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = bm25s.tokenize([query], stopwords="en", stemmer=_STEMMER, show_progress=False)
        if not q.vocab:
            return []
        n = len(self.ids) if allowed is not None else min(k, len(self.ids))
        docs, scores = self.retriever.retrieve(q, k=n, show_progress=False)
        out: list[tuple[str, float]] = []
        for idx, s in zip(docs[0], scores[0]):
            if s <= 0:
                continue
            eid = self.ids[int(idx)]
            if allowed is None or eid in allowed:
                out.append((eid, float(s)))
            if len(out) >= k:
                break
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(folder / "bm25s"))
        (folder / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> BM25Index:
        retriever = bm25s.BM25.load(str(folder / "bm25s"))
        ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
        return cls(ids, retriever)
