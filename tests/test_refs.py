"""Reference detection and resolution."""

from __future__ import annotations

from mmrag.graph.refs import RefResolver, find_refs, normalize_label, parse_caption


def labels(text: str) -> list[tuple[str, str]]:
    return [(r.kind, r.label) for r in find_refs(text)]


def test_single_refs():
    assert labels("Remove the caliper (see Figure 13-45).") == [("figure", "13-45")]
    assert labels("as shown in Fig. 4-12, the valve") == [("figure", "4-12")]
    assert labels("Values are listed in Table 7-1.") == [("table", "7-1")]
    assert labels("refer to figure 3-07a") == [("figure", "3-7A")]


def test_lists_and_ranges():
    assert labels("See Figures 4-12 and 4-13.") == [("figure", "4-12"), ("figure", "4-13")]
    assert labels("Figures 4-12, 4-13, and 4-15") == [("figure", "4-12"), ("figure", "4-13"), ("figure", "4-15")]
    assert labels("Figures 4-12 through 4-14") == [("figure", "4-12"), ("figure", "4-13"), ("figure", "4-14")]


def test_non_refs():
    assert labels("Torque to 20-25 in-lb.") == []
    assert labels("Chapter 4 covers brakes.") == []


def test_normalize_and_caption():
    assert normalize_label("04-012") == "4-12"
    assert parse_caption("Figure 13-45. Typical brake assembly.") == ("figure", "13-45", "Typical brake assembly.")
    assert parse_caption("Table 2-1: Torque values") == ("table", "2-1", "Torque values")
    assert parse_caption("The brake assembly is shown") is None


def test_resolution_with_table_as_figure_fallback():
    r = RefResolver()
    r.add("31B", "figure", "13-45", "31B-p0101-figure-001")
    r.add("31B", "figure", "7-12", "31B-p0050-figure-002")  # a table published as a figure
    refs = find_refs("See Figure 13-45 and Table 7-12; also Figure 9-9.")
    ok, missing = r.resolve_all("31B", refs)
    assert [(ref.label, eid) for ref, eid in ok] == [("13-45", "31B-p0101-figure-001"), ("7-12", "31B-p0050-figure-002")]
    assert [m.label for m in missing] == ["9-9"]
    assert r.resolve("30B", refs[0]) is None  # labels are per document


def test_subfigure_panel_falls_back_to_figure():
    r = RefResolver()
    r.add("31B", "figure", "9-16", "fig-a")
    r.add("31B", "figure", "4-1E", "fig-e")
    assert r.resolve("31B", find_refs("see Figure 9-16B")[0]) == "fig-a"
    assert r.resolve("31B", find_refs("see Figure 4-1E")[0]) == "fig-e"  # exact panel wins
    assert r.resolve("31B", find_refs("see Figure 9-17")[0]) is None
