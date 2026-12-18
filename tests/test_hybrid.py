"""Hybrid retrieval and unit construction, with a fake hashing encoder (no GPU, no models)."""

from __future__ import annotations

import hashlib
import re

import numpy as np

from mmrag.common.schemas import Element
from mmrag.indexing.bm25 import BM25Index
from mmrag.indexing.units import Unit, unit_text
from mmrag.indexing.vector_index import VectorIndex
from mmrag.retrieval.hybrid import HybridRetriever, Indexes

DIM = 64


def _vec(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for w in re.findall(r"[a-z0-9/]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v / max(np.linalg.norm(v), 1e-9)


class FakeEncoder:
    def encode_texts(self, texts):
        return np.stack([_vec(t) for t in texts])

    def encode_image_queries(self, texts):
        return np.stack([_vec(t) for t in texts])


UNITS = [
    {"id": "d-p0001-para-001", "type": "paragraph", "text": "Tighten the flared fitting nut to the torque in the table."},
    {"id": "d-p0001-tab-001-row-01", "type": "table_row", "text": "Flared fitting data: tubing 3/8; torque 75-125 in-lb"},
    {"id": "d-p0002-fig-001", "type": "figure", "text": "Figure 1-1. Valve seat angles. Labels: 30 45 inner corner"},
    {"id": "d-p0002-warn-001", "type": "warning", "text": "Caution: never tighten the nut beyond one-third turn."},
    {"id": "d-p0003-para-001", "type": "paragraph", "text": "Magnesium fires are extinguished with dry sand."},
]
# The "image" of the figure is closest to queries about seats and valves.
IMAGE_VECS = {"d-p0002-fig-001": _vec("valve seat angles grinding stone")}


def make(reranker=None) -> HybridRetriever:
    ids = [u["id"] for u in UNITS]
    dense = VectorIndex(ids, np.stack([_vec(u["text"]) for u in UNITS]))
    bm25 = BM25Index.build(ids, [u["text"] for u in UNITS])
    image = VectorIndex(list(IMAGE_VECS), np.stack(list(IMAGE_VECS.values())))
    cfg = {
        "hybrid": {"dense_k": 10, "bm25_k": 10, "image_k": 5, "rrf_k": 60,
                   "weights": {"dense": 1.0, "bm25": 1.0, "image": 0.5},
                   "rerank": reranker is not None, "rerank_k": 10, "rerank_max_chars": 500, "final_k": 3},
        "figure_search": {"dense_k": 5, "bm25_k": 5, "image_k": 5, "weights": {"dense": 1, "bm25": 1, "image": 1}},
    }
    return HybridRetriever(Indexes(UNITS, dense, bm25, image), FakeEncoder(), reranker, cfg)


def test_search_ranks_the_matching_row_first_and_records_signal_ranks():
    hits = make().search("torque for 3/8 flared fitting")
    assert hits[0].id == "d-p0001-tab-001-row-01"
    assert set(hits[0].ranks) >= {"dense", "bm25"}
    assert len(hits) == 3


def test_type_filter_and_image_signal():
    hits = make().search("valve seat", types=["figure"])
    assert [h.id for h in hits] == ["d-p0002-fig-001"]
    assert "image" in hits[0].ranks
    hits = make().search("valve seat", types=["paragraph"])
    assert all(h.type == "paragraph" for h in hits)
    assert all("image" not in h.ranks for h in hits)


def test_reranker_reorders_and_sets_score():
    def prefer_warning(q, texts):
        return [1.0 if t.startswith("Caution") else 0.0 for t in texts]

    hits = make(prefer_warning).search("tighten the nut")
    assert hits[0].id == "d-p0002-warn-001" and hits[0].score == 1.0


def test_unit_text_for_figure_has_caption_labels_and_description():
    e = Element(id="31B-p0010-fig-001", doc_id="31B", page=10, type="figure", order=1,
                section_path=["Ch 4", "Rivets"], text="Figure 4-1. Rivet codes.",
                description="Shows a rivet head.", meta={"inner_text": "MS20426 AD 5-8"})
    cfg = {"figure_labels_max_chars": 100, "figure_description_max_chars": 100, "use_descriptions": True}
    t = unit_text(e, {"31B": "Airframe handbook"}, cfg)
    assert t.splitlines()[0] == "[Airframe handbook] Ch 4 > Rivets"
    assert "Figure 4-1. Rivet codes." in t and "Labels: MS20426 AD 5-8" in t and "Description: Shows a rivet head." in t
    cfg["use_descriptions"] = False
    assert "Description" not in unit_text(e, {}, cfg)


def test_unit_key_changes_only_with_text():
    assert Unit("a", "paragraph", "x").key == Unit("b", "table", "x").key
    assert Unit("a", "paragraph", "x").key != Unit("a", "paragraph", "y").key
