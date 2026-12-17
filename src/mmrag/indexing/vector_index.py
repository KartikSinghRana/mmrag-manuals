"""Exact inner-product vector index (FAISS IndexFlatIP) over L2-normalised vectors."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

log = logging.getLogger(__name__)


class VectorIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray) -> None:
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids and vectors differ in length")
        self.ids = list(ids)
        self._pos = {eid: i for i, eid in enumerate(self.ids)}
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vecs)
        self.vectors = vecs
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def search(self, query: np.ndarray, k: int = 50, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        faiss.normalize_L2(q)
        n = len(self.ids) if allowed is not None else min(k, len(self.ids))
        scores, idx = self.index.search(q, n)
        out: list[tuple[str, float]] = []
        for i, s in zip(idx[0], scores[0]):
            if i < 0:
                continue
            eid = self.ids[int(i)]
            if allowed is None or eid in allowed:
                out.append((eid, float(s)))
            if len(out) >= k:
                break
        return out

    def vector(self, eid: str) -> np.ndarray | None:
        i = self._pos.get(eid)
        return None if i is None else self.vectors[i]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> VectorIndex:
        vecs = np.load(folder / "vectors.npy")
        ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
        return cls(ids, vecs)
