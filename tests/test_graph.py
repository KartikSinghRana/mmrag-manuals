"""Graph rules and graph_expand on a small synthetic manual section."""

from __future__ import annotations

from mmrag.common.schemas import Element
from mmrag.graph.build import build_graph, sec_id
from mmrag.graph.entities import TermVocabulary, pattern_entities
from mmrag.graph.expand import GraphIndex, graph_expand

SEC = ["Ch 9: Fluid Lines", "Flareless Fittings"]
CFG = {
    "entities": {"min_df": 2, "max_df": 50, "max_words": 3},
    "has_warning": {"window_before": 2, "window_after": 1, "lead_in_max_items": 5},
    "expand": {"procedure_max_steps": 12, "step_window": 2, "max_references": 3, "max_referrers": 2,
               "entity_bridge_per_seed": 2, "entity_max_degree": 25, "max_added": 30},
}


def el(id_, type_, order, text, sec=SEC, doc="30B", **kw):
    return Element(id=id_, doc_id=doc, page=1, type=type_, order=order, section_path=sec, text=text, **kw)


def elements():
    return [
        el("h1", "section_heading", 0, "Flareless Fittings", sec=SEC),
        el("p1", "paragraph", 1, "Flareless fittings use an AN818 nut. See the torque values [Figure 9-20]."),
        el("s1", "procedure_step", 2, "1. Tighten the nut by hand.", procedure_id="P1", step_number=1),
        el("s2", "procedure_step", 3, "2. Turn the nut one-sixth turn.", procedure_id="P1", step_number=2),
        el("w1", "warning", 4, "Caution: Never tighten beyond one-third turn.", procedure_id="P1", severity="CAUTION",
           meta={"advisory_position": "within"}),
        el("s3", "procedure_step", 5, "3. Pressure test the system.", procedure_id="P1", step_number=3),
        el("t1", "table", 6, "Figure 9-20. Flared fitting data.", figure_label="Figure 9-20"),
        el("r1", "table_row", 7, "Figure 9-20: Nut: AN818; Torque (in-lb): 135-150", table_id="t1"),
        el("c1", "caption", 8, "Figure 9-20. Flared fitting data.", meta={"caption_of": "t1", "label": "Figure 9-20"}),
        el("w2", "warning", 9, "Warning: Before moving the propeller, accomplish the following:", severity="WARNING",
           sec=["Ch 9: Fluid Lines", "Propellers"]),
        el("p2", "paragraph", 10, "Disconnect all spark plug leads.", sec=["Ch 9: Fluid Lines", "Propellers"]),
        el("p3", "paragraph", 11, "Close the throttle.", sec=["Ch 9: Fluid Lines", "Propellers"]),
        el("p4", "paragraph", 12, "Another doc also uses the AN818 nut.", doc="31B", sec=["Ch 1", "Hardware"]),
    ]


def edges_of(b, etype):
    return {(e.src, e.dst) for e in b.edges if e.type == etype}


def test_edge_rules():
    b = build_graph(elements(), CFG)
    assert edges_of(b, "NEXT_STEP") == {("s1", "s2"), ("s2", "s3")}
    hw = edges_of(b, "HAS_WARNING")
    assert {("proc:P1", "w1"), ("s2", "w1"), ("s3", "w1")} <= hw  # steps on both sides of the advisory
    assert (sec_id("30B", SEC), "w1") in hw
    assert ("p1", "t1") in edges_of(b, "REFERENCES")
    assert ("c1", "t1") in edges_of(b, "CAPTION_OF")
    assert {("r1", "t1"), ("s1", "proc:P1"), ("proc:P1", sec_id("30B", SEC))} <= edges_of(b, "PART_OF")
    assert {("p2", "w2"), ("p3", "w2")} <= edges_of(b, "PART_OF")  # lead-in advisory owns its list
    assert ("p1", "ent:an818") in edges_of(b, "MENTIONS") and ("r1", "ent:an818") in edges_of(b, "SPECIFIES")
    assert all(e.meta.get("rule") for e in b.edges)


def test_expand_always_brings_the_advisory_and_the_procedure():
    b = build_graph(elements(), CFG)
    g = GraphIndex(b.nodes, b.edges)
    exp = graph_expand(g, ["s1"], CFG["expand"])
    assert "w1" in exp.warnings
    assert {"s2", "s3"} <= set(exp.added)
    exp = graph_expand(g, ["p2"], CFG["expand"])  # a list item brings its lead-in advisory
    assert "w2" in exp.warnings


def test_expand_follows_references_and_entity_bridges_within_budget():
    b = build_graph(elements(), CFG)
    g = GraphIndex(b.nodes, b.edges)
    exp = graph_expand(g, ["p1"], CFG["expand"])
    assert "t1" in exp.added  # cited table
    assert "p4" in exp.added  # other handbook, shares the AN818 entity
    tight = dict(CFG["expand"], max_added=1)
    exp = graph_expand(g, ["p1"], tight)
    assert len(exp.added) == 1 and "w1" in exp.warnings  # advisories are never cut by the budget
    assert "t1" in graph_expand(g, ["r1"], CFG["expand"]).added  # a row brings its whole table


def test_entity_patterns_and_vocabulary():
    assert pattern_entities("Use an AN 818 nut, MIL-H-5606 fluid, 2024-T3 sheet and Halon 1301.") == {
        "an818", "mil-h-5606", "2024-t3", "halon 1301"}
    v = TermVocabulary.from_headings(["Torque Wrenches", "General", "Example 3"],
                                     ["use a torque wrench", "two torque wrenches", "general text"], 2, 10)
    assert v.terms == ["torque wrench"]
