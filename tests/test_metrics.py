"""Eval metrics, citation parsing, abstention and judge parsing (no models)."""

from __future__ import annotations

import pytest

from eval.judge import parse_judgement
from eval.metrics import abstention_pr, aggregate, paired_diff, question_metrics, warning_covered
from mmrag.generation.generator import is_abstention, parse_citations

Q = {"id": "warn-x", "type": "warning", "gold_evidence_ids": ["d-p0001-step-001", "d-p0002-warn-001"],
     "gold_evidence_groups": [["d-p0001-step-001"], ["d-p0002-warn-001"]], "gold_figure_ids": [],
     "gold_numeric_values": ["1/3"], "required_warning_ids": ["d-p0002-warn-001"]}
WTEXT = {"d-p0002-warn-001": "Caution: Never tighten the nut beyond one-third turn (two flats on the hex nut)."}


def result(answer, context, cited, abstained=False):
    return {"answer": answer, "context_ids": context, "citations": [{"element_id": c} for c in cited],
            "figure_ids": [], "abstained": abstained, "latency_s": 1.0, "llm_calls": 1,
            "prompt_tokens": 100, "completion_tokens": 20}


def test_question_metrics_warning_cited_and_restated():
    r = result("Turn 1/3 turn at most [E:d-p0001-step-001].\nAdvisories:\n- Caution: never beyond one-third turn "
               "[E:d-p0002-warn-001]", ["d-p0001-step-001", "d-p0002-warn-001"], ["d-p0001-step-001", "d-p0002-warn-001"])
    m = question_metrics(Q, r, WTEXT.get)
    assert m["recall@5"] == 1.0 and m["all@10"] == 1.0 and m["warning_recall"] == 1.0 and m["numeric_em"] == 1.0
    r = result("Turn it. Never tighten the nut beyond one-third turn, two flats on the hex nut.",
               ["d-p0001-step-001"], ["d-p0001-step-001"])
    m = question_metrics(Q, r, WTEXT.get)
    assert m["all@10"] == 0.0 and m["warning_recall"] == 1.0  # restated without a citation still counts
    m = question_metrics(Q, result("INSUFFICIENT_EVIDENCE", [], [], abstained=True), WTEXT.get)
    assert m["warning_recall"] == 0.0 and m["numeric_em"] == 0.0


def test_warning_not_covered_by_unrelated_answer():
    assert not warning_covered("Use a torque wrench.", [], "w", WTEXT["d-p0002-warn-001"])


def test_abstention_precision_recall_and_aggregate():
    rows = [{"abstained": True, "unanswerable": True, "latency_s": 1}, {"abstained": True, "unanswerable": False, "latency_s": 2},
            {"abstained": False, "unanswerable": True, "latency_s": 3}, {"abstained": False, "unanswerable": False, "latency_s": 4}]
    assert abstention_pr(rows) == (0.5, 0.5)
    agg = aggregate(rows)
    assert agg["n"] == 4 and agg["latency_p50"] == 3


def test_paired_diff():
    a = {"q1": {"x": 0.0}, "q2": {"x": 1.0}, "q3": {"x": None}}
    b = {"q1": {"x": 1.0}, "q2": {"x": 1.0}, "q3": {"x": 1.0}}
    d = paired_diff(a, b, "x", n=200)
    assert d["n"] == 2 and d["diff"] == 0.5 and d["ci"][0] <= 0.5 <= d["ci"][1]


def test_parse_citations_exact_ids_in_order():
    ctx = ["30B-p0365-tab-001", "30B-p0365-tab-001-row-03", "30B-p0367-warn-002"]
    ans = "Use 135-150 in-lb [E:30B-p0365-tab-001-row-03]. Caution [E:30B-p0367-warn-002, E:30B-p0365-tab-001-row-03]"
    assert parse_citations(ans, ctx) == ["30B-p0365-tab-001-row-03", "30B-p0367-warn-002"]


def test_abstention_detection():
    assert is_abstention("INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE")
    assert is_abstention("INSUFFICIENT_EVIDENCE\nAdvisories: none", "INSUFFICIENT_EVIDENCE")
    assert not is_abstention("The torque is 90 in-lb. " * 10 + "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE")
    assert is_abstention("The provided excerpts do not contain information on compass swinging. They discuss wiring.",
                         "INSUFFICIENT_EVIDENCE")
    assert not is_abstention("Use 000 sandpaper [E:x]. The excerpts do not contain a grit number.", "INSUFFICIENT_EVIDENCE")


def test_parse_judgement():
    j = parse_judgement('Sure: {"correctness": 2, "faithfulness": 1, "rationale": "ok"}')
    assert (j["correctness"], j["faithfulness"]) == (2, 1)
    with pytest.raises(ValueError):
        parse_judgement('{"correctness": 3, "faithfulness": 1}')


def test_cohen_kappa_against_hand_computed_values():
    from eval.judge_agreement import agreement, cohen_kappa

    # perfect agreement
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    # 2x2 example: judge [2,2,0,0], human [2,0,0,0] -> po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5, kappa = 0.5
    assert abs(cohen_kappa([2, 2, 0, 0], [2, 0, 0, 0]) - 0.5) < 1e-9
    # quadratic weights give partial credit for 1 vs 2
    a, b = [2, 2, 1, 0], [1, 2, 1, 0]
    assert cohen_kappa(a, b, "quadratic") > cohen_kappa(a, b)
    # undefined when both raters are constant on the same value
    assert cohen_kappa([2, 2], [2, 2]) is None
    g = agreement([(2, 2), (1, 2)])
    assert g["n"] == 2 and g["percent_agreement"] == 0.5


def test_parse_judgement_tolerates_unescaped_inch_mark():
    j = parse_judgement('{"correctness": 2, "faithfulness": 1, "rationale": "It gives the 3/8" tube torque."}')
    assert (j["correctness"], j["faithfulness"]) == (2, 1)
    assert "3/8" in j["rationale"]
