from eval.failures import flags, trace_line


def _m(**kw):
    base = {"unanswerable": False, "abstained": False}
    base.update(kw)
    return base


def test_clean_answer_has_no_flags():
    m = _m(**{"recall@10": 1.0, "all@10": 1.0, "figure_acc": 1.0, "numeric_em": 1.0, "warning_recall": 1.0})
    assert flags(m, {"correctness": 2, "faithfulness": 2}) == []


def test_each_failure_kind_is_flagged():
    assert flags(_m(unanswerable=True), None) == ["answered an unanswerable question"]
    assert flags(_m(abstained=True), None) == ["abstained on an answerable question"]
    f = flags(_m(**{"recall@10": 1.0, "all@10": 0.5, "figure_acc": 0.0, "numeric_em": 0.0, "warning_recall": 0.5}),
              {"correctness": 1, "faithfulness": 2})
    assert f == ["gold figure not cited", "numeric value missing", "some evidence groups missing from top 10",
                 "advisory recall 0.50", "judge correctness 1/2"]


def test_recall_miss_is_not_double_counted_as_partial():
    f = flags(_m(**{"recall@10": 0.0, "all@10": 0.0}), None)
    assert f == ["no gold evidence in top 10"]


def test_trace_line_summarises_verify_and_retrieve():
    v = trace_line({"node": "verify", "detail": {"rounds": [{"passed": False, "feedback": "number 5 not found"}],
                                                  "repairs": 1, "abstained_by_verifier": True, "advisories_appended": []}})
    assert "first_pass=False" in v and "forced_abstain=True" in v and "number 5" in v
    r = trace_line({"node": "retrieve", "detail": {"hits": [{"id": "a"}, {"id": "b"}]}})
    assert r == "retrieve: a, b"
