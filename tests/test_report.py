"""Per-question verifier tally used by the post-hoc ablation in eval/report.py."""
from __future__ import annotations

from eval.report import verifier_effect


def _row(judge: float, abstained: bool, unanswerable: bool, ctx: list[str], answer: str, passed: bool | None = None):
    trace = [] if passed is None else [{"node": "verify", "detail": {
        "rounds": [{"passed": passed}], "advisories_appended": []}}]
    return {"metrics": {"judge_correctness": judge, "abstained": abstained, "unanswerable": unanswerable},
            "result": {"context_ids": ctx, "answer": answer, "trace": trace}}


def test_verifier_effect_counts_each_outcome() -> None:
    on = {
        "q1": _row(0.0, True, False, ["a"], "INSUFFICIENT_EVIDENCE", passed=False),  # false abstention
        "q2": _row(1.0, True, True, ["b"], "INSUFFICIENT_EVIDENCE", passed=False),   # caught an unanswerable
        "q3": _row(1.0, False, False, ["c"], "same", passed=True),                  # untouched, identical
        "q4": _row(1.0, False, False, ["d", "e"], "x", passed=True),                # rerun saw other context
    }
    off = {
        "q1": _row(1.0, False, False, ["a"], "right"),
        "q2": _row(0.0, False, True, ["b"], "invented"),
        "q3": _row(1.0, False, False, ["c"], "same"),
        "q4": _row(1.0, False, False, ["e", "d"], "y"),
    }
    t = verifier_effect(on, off)
    assert (t["better"], t["worse"], t["same"]) == (1, 1, 2)
    assert (t["false_abstain"], t["true_abstain"]) == (1, 1)
    assert t["ctx_differs"] == 1
    assert (t["untouched"], t["untouched_identical"]) == (1, 1)
