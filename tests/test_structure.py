"""Structure rules on synthetic Docling items (no GPU, no PDF)."""

from __future__ import annotations

import itertools
from typing import Any

from mmrag.common.text import clean_text, normalize_fractions
from mmrag.parsing.outline import Chapter
from mmrag.parsing.structure import build_document, is_imperative

CH = [Chapter(4, "Aircraft Metal Structural Repair", 1, 20)]
BODY = {"font": "TimesNewRomanPSMT", "size": 10.0, "color": "#000000", "bold": False, "italic": False, "n_fonts": 1}
H1 = {**BODY, "font": "Arial-BoldMT", "size": 11.0, "color": "#ef4144", "bold": True}
H2 = {**BODY, "font": "Helvetica-Bold", "size": 10.0, "bold": True}
_ref = itertools.count()


def raw(label: str, text: str = "", page: int = 1, bbox: tuple = (54, 100, 290, 120), **kw: Any) -> dict:
    n = next(_ref)
    item = {"doc_id": "31B", "page": page, "bbox": list(bbox), "label": label, "text": text,
            "order": n, "self_ref": f"#/x/{n}", "tree_level": 1}
    if label in ("text", "section_header", "list_item", "caption"):
        item["style"] = kw.pop("style", BODY)
    item.update(kw)
    return item


def build(items: list[dict]) -> list:
    els, _ = build_document("31B", items, CH, {1: "4-1", 2: "4-2"})
    return els


def test_headings_and_section_paths():
    els = build([
        raw("section_header", "Forming Tools", style=H1),
        raw("text", "Sheet metal forming dates back to the blacksmith."),
        raw("section_header", "Bar Folding Machine", style=H2),
        raw("text", "The bar folder is designed for bending edges."),
        raw("section_header", "Brakes", style=H1),
        raw("text", "A brake forms bends."),
    ])
    paths = {e.text[:12]: e.section_path for e in els}
    ch = "Ch 4: Aircraft Metal Structural Repair"
    assert paths["The bar fold"] == [ch, "Forming Tools", "Bar Folding Machine"]
    assert paths["A brake form"] == [ch, "Brakes"]
    assert paths["Bar Folding "] == [ch, "Forming Tools"]  # a heading's path is its parents
    levels = [e.meta["level"] for e in els if e.type == "section_heading"]
    assert levels == [1, 2, 1]


def test_procedure_with_advisories_and_plain_list():
    els = build([
        raw("text", "Drill bushing types:"),
        raw("list_item", "1. Tube-hand-held in an existing hole", marker="1."),
        raw("list_item", "2. Commercial-twist lock", marker="2."),
        raw("section_header", "Hole Drilling", style=H2),
        raw("text", "CAUTION"),
        raw("text", "Wear eye protection when drilling."),
        raw("list_item", "1. Measure and lay out the drill locations.", marker="1."),
        raw("text", "Note: The chisel edge does not cut."),
        raw("list_item", "2. Use a sharp prick punch to mark the holes.", marker="2."),
        raw("list_item", "3. Enlarge each pilot drilled hole to final size.", marker="3."),
        raw("text", "Warning: Do not exceed the rated speed."),
        raw("section_header", "Chip Chasers", style=H2),
        raw("text", "Note: Chip chasers are made of steel."),
    ])
    steps = [e for e in els if e.type == "procedure_step"]
    assert [s.step_number for s in steps] == [1, 2, 3]
    assert len({s.procedure_id for s in steps}) == 1
    pid = steps[0].procedure_id
    warns = {e.text.split(":")[0].split()[0]: e for e in els if e.type == "warning"}
    assert warns["CAUTION"].text == "CAUTION Wear eye protection when drilling."  # bare label merged
    assert warns["CAUTION"].procedure_id == pid and warns["CAUTION"].meta["advisory_position"] == "before"
    assert warns["Note"].procedure_id is None  # the later note under another heading
    assert [w.meta.get("advisory_position") for w in els if w.type == "warning" and w.procedure_id] == \
        ["before", "within", "after"]
    lst = [e for e in els if e.meta.get("list_number")]
    assert [e.type for e in lst] == ["paragraph", "paragraph"]  # types of bushings: not a procedure


def test_continuation_merge_across_pages():
    els = build([
        raw("list_item", "1. Remove the cotter pin.", marker="1."),
        raw("list_item", "2. Place the drill point at the center of the crossed lines,", marker="2."),
        raw("picture", page=2, bbox=(54, 40, 540, 300), image_file="x.png"),
        raw("text", "perpendicular to the surface, and start drilling slowly.", page=2),
        raw("text", "This paragraph starts a new idea.", page=2),
    ])
    step2 = [e for e in els if e.type == "procedure_step"][1]
    assert step2.text.endswith("perpendicular to the surface, and start drilling slowly.")
    assert step2.meta["continued"][0]["page"] == 2
    assert sum(e.type == "paragraph" for e in els) == 1


def test_captions_link_to_element_above():
    # two stacked tables; captions sit under each table (FAA layout)
    t1 = raw("table", bbox=(54, 40, 540, 200), caption_refs=[], image_file="t1.png",
             table={"grid": [["Wire Size", "Amps"], ["22", "5"], ["20", "7.5"]], "header_rows": 1})
    c1 = raw("caption", "Figure 4-83. Current-carrying capacity of copper wire.", bbox=(54, 208, 300, 216))
    t2 = raw("table", bbox=(54, 230, 540, 330), image_file="t2.png",
             table={"grid": [["Characteristic", "Copper", "Aluminum"], ["Tensile strength", "55,000", "25,000"]],
                    "header_rows": 1})
    c2 = raw("caption", "Figure 4-84. Characteristics of copper and aluminum.", bbox=(54, 338, 300, 346))
    t2["caption_refs"] = [c1["self_ref"]]  # Docling's (wrong) link to the caption above
    els = build([t1, c1, t2, c2])
    tabs = [e for e in els if e.type == "table"]
    assert [t.table_label for t in tabs] == ["Figure 4-83", "Figure 4-84"]
    caps = {e.id: e for e in els if e.type == "caption"}
    assert caps[tabs[1].caption_id].text.startswith("Figure 4-84")
    rows = [e for e in els if e.type == "table_row"]
    assert rows[0].text == "Figure 4-83 (Current-carrying capacity of copper wire): Wire Size: 22; Amps: 5"
    assert rows[0].table_id == tabs[0].id and rows[0].id == f"{tabs[0].id}-row-01"
    assert tabs[1].text.startswith("Figure 4-84. Characteristics of copper and aluminum.\n| Characteristic |")


def test_ids_unique_and_deterministic():
    items = [raw("text", f"Paragraph {i}.") for i in range(3)] + [raw("text", "Next page.", page=2)]
    a = [e.id for e in build(items)]
    b = [e.id for e in build(items)]
    assert a == b and len(set(a)) == len(a)
    assert a == ["31B-p0001-para-001", "31B-p0001-para-002", "31B-p0001-para-003", "31B-p0002-para-001"]
    assert build(items)[0].meta["printed_page"] == "4-1"


def test_imperative_heuristic():
    assert is_imperative("1. Measure and lay out the drill locations")
    assert is_imperative("3. Do not exceed 20 in-lb.")
    assert not is_imperative("1. A maximum takeoff weight of not more than 1,320 pounds")
    assert not is_imperative("2. Commercial-twist lock")
    # conditional openers count only when an instruction follows the comma
    assert is_imperative("4. If the rivet head does not come loose, insert a drift punch into the hole")
    assert not is_imperative("3. If the source maintains a constant voltage, any variation in the load")
    # definitions and statements are not instructions (32B p213, 31B p438, 30B p395)
    assert not is_imperative("2. Wire group-two or more wires in the same location")
    assert not is_imperative("4. Charge rate (higher charge rates generally yield greater capacity).")
    assert not is_imperative("3. Clean cracks are usually easy to detect.")
    assert is_imperative("1. Remove the cap (if installed).")
    assert is_imperative("1. Use self-locking nuts.")


def test_fraction_normalization():
    assert normalize_fractions("1¹⁄8") == "1-1/8"
    assert normalize_fractions("³⁄₁₆ inch") == "3/16 inch"
    assert normalize_fractions("small drill bit ( 1 /16-inch recommended)") == "small drill bit ( 1/16-inch recommended)"
    assert normalize_fractions("1⅛ in") == "1-1/8 in"
    assert normalize_fractions("20–30 in-lb") == "20-30 in-lb"
    assert normalize_fractions("Figure 4-83 — copper") == "Figure 4-83 — copper"  # em dash kept
    assert clean_text("self­feeding  drills") == "selffeeding drills"


def test_header_row_that_is_data():
    from mmrag.parsing.structure import _header_is_data

    body = [["· Turbine fuel", "6.7 lb/gal"], ["· Lubricating oil", "7.5 lb/gal"], ["· Water", "8.35 lb/gal"]]
    assert _header_is_data(["· Avgas", "6 lb/gal"], body)  # 30B p227: a bulleted list, not a table header
    assert not _header_is_data(["Tube OD (in.)", "Aluminum Alloy"], [["1/8", "9-1/2"], ["3/16", "12"]])
    assert not _header_is_data(["2000", "Black"], [["2001", "Green"], ["2002", "Red"]])  # bare numbers
