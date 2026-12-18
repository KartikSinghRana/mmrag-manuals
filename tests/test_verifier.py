"""Verifier checks and advisory repair with a fake store and graph (no models)."""

from __future__ import annotations

from mmrag.common.schemas import Element
from mmrag.graph.build import build_graph
from mmrag.graph.expand import GraphIndex
from mmrag.verification.verifier import Verifier
from tests.test_graph import CFG as GCFG
from tests.test_graph import elements

VCFG = {"max_figure_checks": 1, "figure_prompt": "{caption} {question} {answer}"}


class Store:
    def __init__(self, els):
        self.by_id = {e.id: e for e in els}

    def get(self, i):
        return self.by_id[i]


def make():
    els = elements()
    b = build_graph(els, GCFG)
    return Verifier(Store(els), vlm=None, cfg=VCFG, graph=GraphIndex(b.nodes, b.edges))


def test_numeric_claim_must_be_in_cited_excerpt():
    v = make()
    ok = v.check("torque?", "Torque the AN818 nut to 135-150 in-lb [E:r1].", ["r1"], ["r1"], False)
    assert ok.passed
    bad = v.check("torque?", "Torque the nut to 200 in-lb [E:r1].", ["r1"], ["r1"], False)
    assert not bad.passed and "200" in bad.feedback


def test_uncited_answer_fails_and_abstention_passes():
    v = make()
    assert not v.check("q", "Tighten it by hand.", [], ["s1"], False).passed
    assert v.check("q", "INSUFFICIENT_EVIDENCE", [], [], True).passed


def test_repair_appends_graph_attached_advisory_once():
    v = make()
    ans, added = v.repair_advisories("Turn the nut one-sixth turn [E:s2].\n\nAdvisories: none", ["s2"], ["s2", "w1", "w2"])
    assert added == ["w1"]  # w2 is not attached to s2
    assert ans.endswith("- Caution: Never tighten beyond one-third turn. [E:w1]")
    assert "Advisories: none" not in ans
    ans2, added2 = v.repair_advisories(ans, ["s2", "w1"], ["s2", "w1"])
    assert added2 == [] and ans2 == ans


def test_no_graph_means_no_advisory_repair():
    els = elements()
    v = Verifier(Store(els), vlm=None, cfg=VCFG, graph=None)
    assert v.repair_advisories("x [E:s2]", ["s2"], ["s2", "w1"]) == ("x [E:s2]", [])


def test_element_helper_is_unchanged():
    assert isinstance(elements()[0], Element)
