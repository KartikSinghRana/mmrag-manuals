"""BM25 and vector index round-trips on toy data."""

from __future__ import annotations

import numpy as np

from mmrag.indexing.bm25 import BM25Index
from mmrag.indexing.vector_index import VectorIndex


def test_bm25_search_and_persist(tmp_path):
    ids = ["e1", "e2", "e3"]
    texts = ["Torque the brake caliper bolts to 90 inch-pounds.",
             "Drain the hydraulic reservoir before removal.",
             "Inspect the brake disc for warping and wear."]
    idx = BM25Index.build(ids, texts)
    hits = idx.search("caliper bolt torque", k=2)
    assert hits[0][0] == "e1"
    assert {h[0] for h in idx.search("brake", k=5)} == {"e1", "e3"}  # e2 has no query term
    assert idx.search("brake", k=5, allowed={"e3"})[0][0] == "e3"
    idx.save(tmp_path / "bm25")
    again = BM25Index.load(tmp_path / "bm25")
    assert again.search("caliper bolt torque", k=1)[0][0] == "e1"


def test_vector_index_search_and_persist(tmp_path):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(20, 8)).astype(np.float32)
    ids = [f"e{i}" for i in range(20)]
    vi = VectorIndex(ids, vecs)
    hits = vi.search(vecs[7], k=3)
    assert hits[0][0] == "e7" and abs(hits[0][1] - 1.0) < 1e-5
    assert vi.search(vecs[7], k=3, allowed={"e3", "e4"})[0][0] in {"e3", "e4"}
    vi.save(tmp_path / "vec")
    again = VectorIndex.load(tmp_path / "vec")
    assert again.search(vecs[7], k=1)[0][0] == "e7"
