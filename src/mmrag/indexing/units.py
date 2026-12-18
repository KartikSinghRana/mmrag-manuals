"""Retrieval units: which elements are searchable, and the text each one is searched by.

One unit per paragraph, procedure step, warning, table, table row and figure. Captions are
not separate units: a figure's unit text already starts with its caption, and a table's
text starts with its label. Section headings are not units either: their text is the
section prefix of every unit below them.

Unit text = "[<handbook>] <section path>" + newline + the element's content. The prefix
helps both BM25 and the dense model with questions that name a system or a handbook.
For a figure, the content is its caption, the labels printed inside it (PyMuPDF text) and
the VLM description. Descriptions are machine-written and may be wrong in details
(docs/PROGRESS.md 2026-12-18): they help *find* a figure but are never cited as evidence.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from mmrag.common import config

UNIT_TYPES = ("paragraph", "procedure_step", "warning", "table", "table_row", "figure")


@dataclass(frozen=True)
class Unit:
    id: str  # element id
    type: str
    text: str  # what BM25, the dense model and the reranker see

    @property
    def key(self) -> str:
        """Content hash: the embedding cache key (re-embed only when the text changes)."""
        return hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:20]


def handbook_names() -> dict[str, str]:
    out = {}
    for d in config.load("data")["documents"]:
        title = d.get("title", d["doc_id"])
        # "Aviation Maintenance Technician Handbook - Airframe (FAA-H-8083-31B)" -> "Airframe handbook"
        short = title.split(" - ", 1)[1].split(" (")[0] + " handbook" if " - " in title else title
        out[d["doc_id"]] = short
    return out


def _clip(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " …"


def unit_text(e: Any, names: dict[str, str], cfg: dict[str, Any]) -> str:
    prefix = f"[{names.get(e.doc_id, e.doc_id)}] " + " > ".join(e.section_path)
    if e.type == "figure":
        parts = [e.text or (e.figure_label or "Figure")]
        inner = (e.meta.get("inner_text") or "").strip()
        if inner:
            parts.append("Labels: " + _clip(inner, int(cfg["figure_labels_max_chars"])))
        if e.description and cfg.get("use_descriptions", True):
            parts.append("Description: " + _clip(e.description, int(cfg["figure_description_max_chars"])))
        body = "\n".join(parts)
    else:
        body = e.text
    return f"{prefix}\n{body}".strip()


def build_units(store: Any) -> list[Unit]:
    """All retrieval units in reading order (doc, order)."""
    cfg = config.load("retrieval")["units"]
    names = handbook_names()
    els = sorted((e for e in store.elements if e.type in UNIT_TYPES), key=lambda e: (e.doc_id, e.order))
    return [Unit(e.id, e.type, unit_text(e, names, cfg)) for e in els if (e.text or e.type == "figure")]
