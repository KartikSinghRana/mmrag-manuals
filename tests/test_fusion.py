from mmrag.retrieval.fusion import rrf


def test_rrf_orders_by_fused_rank():
    dense = ["a", "b", "c"]
    bm25 = ["c", "a", "d"]
    fused = [d for d, _ in rrf([dense, bm25], k=60)]
    assert fused[0] == "a"  # rank 1 + rank 2
    assert fused[1] == "c"  # rank 3 + rank 1
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_is_deterministic_on_ties():
    fused = rrf([["x", "y"], ["y", "x"]], k=60)
    assert [d for d, _ in fused] == ["x", "y"]
    assert abs(fused[0][1] - fused[1][1]) < 1e-12
