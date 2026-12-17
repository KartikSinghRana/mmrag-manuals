"""Parse quality report over the element store.

    python -m scripts.parse_report          # writes results/parse_report.md and .json

Reports element counts per type and document; figures/tables with and without
captions; procedures, steps and advisories (and how many advisories attach to a
procedure); cross-references detected vs resolved to a figure/table element;
pages without elements; failed parse chunks.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mmrag.common.env import setup


def build_report() -> dict[str, Any]:
    from mmrag.common import config
    from mmrag.graph.refs import RefResolver, find_refs
    from mmrag.parsing.store import ElementStore, parsed_dir

    store = ElementStore()
    pages = json.loads((parsed_dir() / "pages.json").read_text(encoding="utf-8"))
    rep: dict[str, Any] = {"documents": {}, "totals": {}}

    resolver = RefResolver()
    labels: dict[str, Counter] = defaultdict(Counter)
    for e in store.elements:
        if e.type in ("figure", "table") and e.figure_label:
            kind = "figure" if e.figure_label.startswith("Figure") else "table"
            resolver.add(e.doc_id, kind, e.figure_label.split(" ", 1)[1], e.id)
            labels[e.doc_id][e.figure_label] += 1
    for e in store.elements:  # a labelled caption with no figure (e.g. a full-page text exhibit)
        if e.type == "caption" and e.meta.get("label") and "caption_of" not in e.meta:
            kind = "figure" if e.meta["label"].startswith("Figure") else "table"
            resolver.add(e.doc_id, kind, e.meta["label"].split(" ", 1)[1], e.id)

    totals: Counter = Counter()
    for doc_id in sorted(pages):
        els = [e for e in store.elements if e.doc_id == doc_id]
        by_type = Counter(e.type for e in els)
        figs = [e for e in els if e.type == "figure"]
        tabs = [e for e in els if e.type == "table"]
        caps = [e for e in els if e.type == "caption"]
        warns = [e for e in els if e.type == "warning"]
        steps = [e for e in els if e.type == "procedure_step"]
        detected, resolved, unresolved = 0, 0, Counter()
        for e in els:
            if e.type not in ("paragraph", "procedure_step", "warning"):  # row text starts with its own label
                continue
            for ref in find_refs(e.text):
                detected += 1
                if resolver.resolve(doc_id, ref):
                    resolved += 1
                else:
                    unresolved[f"{ref.kind} {ref.label}"] += 1
        sel_pages = pages[doc_id]["pages"]
        with_elements = {e.page for e in els}
        empty = [p for p in sel_pages if p not in with_elements]
        d = {
            "pages": len(sel_pages),
            "elements": len(els),
            "by_type": dict(sorted(by_type.items())),
            "figures": len(figs),
            "figures_with_caption": sum(1 for f in figs if f.caption_id),
            "figures_with_label": sum(1 for f in figs if f.figure_label),
            "tables": len(tabs),
            "tables_with_caption": sum(1 for t in tabs if t.caption_id),
            "table_rows": by_type.get("table_row", 0),
            "captions": len(caps),
            "captions_unlinked": sum(1 for c in caps if "caption_of" not in c.meta),
            "duplicate_figure_labels": sorted(k for k, v in labels[doc_id].items() if v > 1),
            "procedures": len({s.procedure_id for s in steps}),
            "procedure_steps": len(steps),
            "advisories": dict(Counter(w.severity for w in warns)),
            "advisories_total": len(warns),
            "advisories_in_procedures": sum(1 for w in warns if w.procedure_id),
            "refs_detected": detected,
            "refs_resolved": resolved,
            "refs_resolved_pct": round(100 * resolved / detected, 1) if detected else None,
            "refs_unresolved_top": unresolved.most_common(10),
            "pages_without_elements": empty,
            "printed_page_labels": len(pages[doc_id].get("printed_page", {})),
            "parse_seconds": round(sum(c.get("seconds") or 0 for c in pages[doc_id]["chunks"]), 1),
        }
        rep["documents"][doc_id] = d
        for k in ("pages", "elements", "figures", "figures_with_caption", "tables", "tables_with_caption",
                  "table_rows", "captions", "captions_unlinked", "procedures", "procedure_steps",
                  "advisories_total", "advisories_in_procedures", "refs_detected", "refs_resolved"):
            totals[k] += d[k]
    totals_d = dict(totals)
    if totals_d.get("refs_detected"):
        totals_d["refs_resolved_pct"] = round(100 * totals_d["refs_resolved"] / totals_d["refs_detected"], 1)
    rep["totals"] = totals_d
    failed_dir = config.path("work/parse/failed")
    rep["failed_chunks"] = sorted(p.stem for p in failed_dir.glob("*.json")) if failed_dir.exists() else []
    return rep


def to_markdown(rep: dict[str, Any]) -> str:
    docs = rep["documents"]
    ids = list(docs)
    rows = [
        ("Pages", "pages"), ("Elements", "elements"), ("Figures", "figures"),
        ("  with caption", "figures_with_caption"), ("Tables", "tables"), ("  with caption", "tables_with_caption"),
        ("Table rows", "table_rows"), ("Captions", "captions"), ("  not linked", "captions_unlinked"),
        ("Procedures", "procedures"), ("Procedure steps", "procedure_steps"),
        ("Advisories (NOTE/CAUTION/WARNING)", "advisories_total"), ("  attached to a procedure", "advisories_in_procedures"),
        ("Figure/table refs detected", "refs_detected"), ("  resolved", "refs_resolved"),
        ("  resolved %", "refs_resolved_pct"), ("Printed page labels", "printed_page_labels"),
        ("Docling seconds", "parse_seconds"),
    ]
    out = ["# Parse report", "", "Generated by `python -m scripts.parse_report` from `data/parsed/`.", ""]
    out.append("| | " + " | ".join(ids) + " | Total |")
    out.append("|---|" + "---|" * (len(ids) + 1))
    for name, key in rows:
        vals = [str(docs[d].get(key, "")) for d in ids]
        out.append(f"| {name} | " + " | ".join(vals) + f" | {rep['totals'].get(key, '')} |")
    out += ["", "## Element types", ""]
    types = sorted({t for d in docs.values() for t in d["by_type"]})
    out.append("| Type | " + " | ".join(ids) + " |")
    out.append("|---|" + "---|" * len(ids))
    for t in types:
        out.append(f"| {t} | " + " | ".join(str(docs[d]['by_type'].get(t, 0)) for d in ids) + " |")
    out += ["", "## Advisories by severity", ""]
    for d in ids:
        out.append(f"- {d}: {docs[d]['advisories']}")
    out += ["", "## Unresolved references (top 10 per document)", ""]
    for d in ids:
        out.append(f"- {d}: " + (", ".join(f"{k} ×{v}" for k, v in docs[d]["refs_unresolved_top"]) or "none"))
    out += ["", "## Problems", ""]
    for d in ids:
        out.append(f"- {d}: pages without elements {docs[d]['pages_without_elements'] or 'none'}; "
                   f"labels used by more than one element (multi-page \"continued\" figures) "
                   f"{docs[d]['duplicate_figure_labels'] or 'none'}")
    out.append(f"- failed parse chunks: {rep['failed_chunks'] or 'none'}")
    return "\n".join(out) + "\n"


def main() -> int:
    setup()
    from mmrag.common import config

    rep = build_report()
    res = config.path("results")
    res.mkdir(exist_ok=True)
    (res / "parse_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = to_markdown(rep)
    Path(res / "parse_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
