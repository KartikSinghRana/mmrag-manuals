"""Cross-reference detection and resolution ("see Figure 4-12", "Table 7-1").

Labels are chapter-numbered ("13-45"), possibly with a letter suffix ("13-45A")
or a list/range ("Figures 4-12 and 4-13", "Figures 4-12 through 4-14").
Resolution maps (doc_id, kind, label) to the element id of the figure/table.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Kind = Literal["figure", "table"]

_LABEL = r"\d{1,2}-\d{1,3}[A-Za-z]?"
_REF = re.compile(
    rf"\b(?P<word>Figures?|Figs?\.|Tables?)\s+(?P<first>{_LABEL})"
    rf"(?P<rest>(?:(?:\s*(?:,|and|&|or|through|thru|to|–|—|-)\s*)+(?:{_LABEL}))*)",
    re.IGNORECASE,
)
_LABEL_RE = re.compile(_LABEL)
_RANGE_WORD = re.compile(r"\b(?:through|thru|to)\b|[–—]", re.IGNORECASE)


@dataclass(frozen=True)
class Ref:
    kind: Kind
    label: str  # normalized, e.g. "13-45" or "13-45A"
    start: int
    end: int


def normalize_label(label: str) -> str:
    m = re.fullmatch(r"(\d{1,2})-(\d{1,3})([A-Za-z]?)", label.strip())
    if not m:
        return label.strip()
    return f"{int(m.group(1))}-{int(m.group(2))}{m.group(3).upper()}"


def _expand(first: str, rest: str) -> list[str]:
    labels = [normalize_label(first)]
    if not rest:
        return labels
    parts = re.split(rf"({_LABEL})", rest)
    # parts: [sep, label, sep, label, ...]
    prev = labels[0]
    for i in range(1, len(parts), 2):
        sep, lab = parts[i - 1], normalize_label(parts[i])
        if _RANGE_WORD.search(sep):
            pc, pn = prev.split("-")
            lc, ln = lab.split("-")
            pn_i, ln_i = int(re.sub(r"\D", "", pn)), int(re.sub(r"\D", "", ln))
            if pc == lc and 0 < ln_i - pn_i <= 30:
                labels += [f"{lc}-{k}" for k in range(pn_i + 1, ln_i)]
        labels.append(lab)
        prev = lab
    return labels


def find_refs(text: str) -> list[Ref]:
    """All figure/table references in `text`, in order (duplicates kept)."""
    out: list[Ref] = []
    for m in _REF.finditer(text):
        word = m.group("word").lower()
        kind: Kind = "table" if word.startswith("tab") else "figure"
        for lab in _expand(m.group("first"), m.group("rest") or ""):
            out.append(Ref(kind, lab, m.start(), m.end()))
    return out


_CAPTION = re.compile(rf"^\s*(?P<word>Figure|Fig\.|Table)\s+(?P<label>{_LABEL})\s*[.:]?\s*(?P<title>.*)$",
                      re.IGNORECASE | re.DOTALL)


def parse_caption(text: str) -> tuple[Kind, str, str] | None:
    """'Figure 13-45. Brake assembly' -> ('figure', '13-45', 'Brake assembly')."""
    m = _CAPTION.match(text)
    if not m:
        return None
    kind: Kind = "table" if m.group("word").lower().startswith("tab") else "figure"
    return kind, normalize_label(m.group("label")), m.group("title").strip()


class RefResolver:
    """Maps (doc_id, kind, label) -> element id."""

    def __init__(self) -> None:
        self._index: dict[tuple[str, str, str], str] = {}

    def add(self, doc_id: str, kind: Kind, label: str, element_id: str) -> None:
        self._index.setdefault((doc_id, kind, normalize_label(label)), element_id)

    def resolve(self, doc_id: str, ref: Ref) -> str | None:
        labels = [ref.label]
        if ref.label[-1:].isalpha():  # "Figure 9-17A" is panel A of Figure 9-17
            labels.append(ref.label[:-1])
        kinds = [ref.kind] + (["figure"] if ref.kind == "table" else [])
        # FAA handbooks number tables as figures ("Figure 9-20" is a table).
        for label in labels:
            for kind in kinds:
                hit = self._index.get((doc_id, kind, label))
                if hit is not None:
                    return hit
        return None

    def resolve_all(self, doc_id: str, refs: Iterable[Ref]) -> tuple[list[tuple[Ref, str]], list[Ref]]:
        ok, missing = [], []
        for r in refs:
            eid = self.resolve(doc_id, r)
            (ok.append((r, eid)) if eid else missing.append(r))
        return ok, missing

    def __len__(self) -> int:
        return len(self._index)


def build_resolver(elements: Iterable[object]) -> RefResolver:
    """A resolver over every labelled figure and table, plus labelled captions with no figure
    (e.g. a full-page text exhibit). Shared by the parse report and the graph builder."""
    els = list(elements)
    resolver = RefResolver()
    for e in els:
        if e.type in ("figure", "table") and e.figure_label:  # type: ignore[attr-defined]
            kind: Kind = "figure" if e.figure_label.startswith("Figure") else "table"  # type: ignore[attr-defined]
            resolver.add(e.doc_id, kind, e.figure_label.split(" ", 1)[1], e.id)  # type: ignore[attr-defined]
    for e in els:
        meta = getattr(e, "meta", {})
        if e.type == "caption" and meta.get("label") and "caption_of" not in meta:  # type: ignore[attr-defined]
            kind = "figure" if meta["label"].startswith("Figure") else "table"
            resolver.add(e.doc_id, kind, meta["label"].split(" ", 1)[1], e.id)  # type: ignore[attr-defined]
    return resolver
