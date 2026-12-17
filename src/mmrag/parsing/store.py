"""The typed element store: data/parsed/elements.jsonl plus a SQLite mirror.

`build_store` runs the rule-based structure step over the parse job's raw
items. It is fast (seconds), so structure rules can be changed and re-applied
with `python -m scripts.build_store` without re-running Docling.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from functools import cached_property
from pathlib import Path
from typing import Any

import pymupdf

from mmrag.common import config
from mmrag.common.schemas import Element
from mmrag.parsing.docling_parse import split_merged_captions
from mmrag.parsing.outline import chapters as pdf_chapters

log = logging.getLogger(__name__)


def parsed_dir() -> Path:
    return config.path(config.load("parsing")["parsed_dir"])


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def build_store(results: Iterable[tuple[str, Any]], prune_crops: bool = True) -> dict[str, Any]:
    """Raw parse results (sorted by key) -> elements.jsonl, pages.json, elements.sqlite.

    prune_crops deletes crop PNGs no chunk refers to (after a selection change). Pass
    False while the parse job may still be writing crops (partial builds)."""
    from mmrag.parsing.stage import pdf_path
    from mmrag.parsing.structure import build_document

    out_dir = parsed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    chunk_info: dict[str, list[dict[str, Any]]] = defaultdict(list)
    page_facts: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for key, res in results:
        doc_id = res["doc_id"]
        raw_by_doc[doc_id].extend(sorted(res["items"], key=lambda r: r["order"]))
        chunk_info[doc_id].append({"key": key, "start": res["start"], "end": res["end"],
                                   "seconds": res.get("seconds"),
                                   "pages_without_items": res.get("pages_without_items", [])})
        for p, facts in res.get("pages", {}).items():
            page_facts[doc_id][int(p)] = facts

    all_elements: list[Element] = []
    pages: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    referenced_crops: set[str] = set()
    for doc_id in sorted(raw_by_doc):
        pdf = pymupdf.open(pdf_path(doc_id))
        try:
            chs = pdf_chapters(pdf)
            n_split = split_merged_captions(raw_by_doc[doc_id], pdf)
        finally:
            pdf.close()
        facts = page_facts[doc_id]
        selected = sorted({p for c in chunk_info[doc_id] for p in range(c["start"], c["end"] + 1)})
        printed = {p: f["printed"] for p, f in facts.items() if f.get("printed")}
        els, info = build_document(doc_id, raw_by_doc[doc_id], chs, printed)
        all_elements.extend(els)
        for r in raw_by_doc[doc_id]:
            if r.get("image_file"):
                referenced_crops.add(r["image_file"])
        pages[doc_id] = {
            "pages": selected,
            "page_size": {str(p): facts[p]["size"] for p in selected if p in facts},
            "printed_page": {str(p): v for p, v in sorted(printed.items())},
            "chapters": [{"number": c.number, "title": c.title, "start": c.start, "end": c.end}
                         for c in chs if any(c.start <= p <= c.end for p in selected)],
            "chunks": chunk_info[doc_id],
        }
        stats[doc_id] = {**info["stats"], "captions_split": n_split}

    lines = [el.model_dump_json(exclude_none=True) for el in all_elements]
    _atomic_write(out_dir / "elements.jsonl", "\n".join(lines) + "\n")
    _atomic_write(out_dir / "pages.json", json.dumps(pages, indent=1, ensure_ascii=False))
    counts = Counter(e.type for e in all_elements)
    summary = {"elements": len(all_elements), "by_type": dict(sorted(counts.items())), "per_doc": stats}
    _atomic_write(out_dir / "parse_stats.json", json.dumps(summary, indent=1))
    _write_sqlite(out_dir / "elements.sqlite", all_elements)
    # Remove crops no longer produced by any chunk (e.g. after a selection change).
    crops = out_dir / "crops"
    if prune_crops and crops.exists():
        for f in crops.glob("*.png"):
            if f.name not in referenced_crops:
                f.unlink()
    log.info("Element store: %d elements %s -> %s", len(all_elements), dict(counts), out_dir)
    return summary


def _write_sqlite(path: Path, elements: list[Element]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.execute(
            "CREATE TABLE elements (id TEXT PRIMARY KEY, doc_id TEXT, page INT, type TEXT, ord INT,"
            " section_path TEXT, text TEXT, severity TEXT, procedure_id TEXT, step_number INT,"
            " table_id TEXT, figure_label TEXT, table_label TEXT, image_path TEXT, caption_id TEXT, json TEXT)"
        )
        con.executemany(
            "INSERT INTO elements VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(e.id, e.doc_id, e.page, e.type, e.order, " > ".join(e.section_path), e.text, e.severity,
              e.procedure_id, e.step_number, e.table_id, e.figure_label, e.table_label, e.image_path,
              e.caption_id, e.model_dump_json(exclude_none=True)) for e in elements],
        )
        con.execute("CREATE INDEX idx_page ON elements(doc_id, page)")
        con.execute("CREATE INDEX idx_type ON elements(type)")
        con.commit()
    finally:
        con.close()
    os.replace(tmp, path)


def iter_elements(path: Path | None = None) -> Iterator[Element]:
    p = path or parsed_dir() / "elements.jsonl"
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield Element.model_validate_json(line)


def merge_descriptions(elements: list[Element], path: Path | None = None) -> int:
    """Fill Element.description for figures from figure_descriptions.jsonl (by crop file name)."""
    p = path or parsed_dir() / "figure_descriptions.jsonl"
    if not p.exists():
        return 0
    by_crop = {}
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                by_crop[r["crop"]] = r["description"]
    n = 0
    for e in elements:
        if e.type == "figure" and e.image_path:
            d = by_crop.get(Path(e.image_path).name)
            if d:
                e.description = d
                n += 1
    return n


class ElementStore:
    """In-memory view of elements.jsonl with the lookups later phases need."""

    def __init__(self, elements: list[Element] | None = None, path: Path | None = None,
                 descriptions: bool = True) -> None:
        self.elements = elements if elements is not None else list(iter_elements(path))
        self.by_id = {e.id: e for e in self.elements}
        if descriptions and elements is None:
            self.n_descriptions = merge_descriptions(self.elements)

    def __len__(self) -> int:
        return len(self.elements)

    def get(self, eid: str) -> Element:
        return self.by_id[eid]

    @cached_property
    def by_page(self) -> dict[tuple[str, int], list[Element]]:
        out: dict[tuple[str, int], list[Element]] = defaultdict(list)
        for e in self.elements:
            out[(e.doc_id, e.page)].append(e)
        return out

    def of_type(self, *types: str) -> list[Element]:
        return [e for e in self.elements if e.type in types]

    def pages_info(self) -> dict[str, Any]:
        return json.loads((parsed_dir() / "pages.json").read_text(encoding="utf-8"))
