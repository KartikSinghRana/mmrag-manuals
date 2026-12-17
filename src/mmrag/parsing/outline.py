"""Chapters and sections from the PDF outline (bookmarks).

FAA handbooks mark each chapter with two outline entries on the same page:
"Chapter 4" then the chapter title. The General handbook's outline is flat
(every entry at level 1), the Airframe/Powerplant outlines are nested. Both
cases are handled: chapters come from the "Chapter N" entries; sections are
the remaining entries, with nesting taken from the outline level when the
outline is nested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

RE_CHAPTER = re.compile(r"^\s*Chapter\s+(\d+)\s*$", re.IGNORECASE)
BACK_MATTER = {"glossary", "index", "appendix", "acronyms", "acronyms and abbreviations"}


@dataclass(frozen=True)
class Chapter:
    number: int | None  # None for front/back matter
    title: str
    start: int  # 1-based page, inclusive
    end: int  # inclusive

    @property
    def label(self) -> str:
        return f"Ch {self.number}: {self.title}" if self.number is not None else self.title

    @property
    def pages(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class OutlineEntry:
    level: int
    title: str
    page: int  # 1-based


def _clean(title: str) -> str:
    return re.sub(r"\s+", " ", title.replace(" ", " ").replace("\xa0", " ")).strip()


def outline(doc: pymupdf.Document) -> list[OutlineEntry]:
    return [OutlineEntry(lvl, _clean(t), p) for lvl, t, p in doc.get_toc(simple=True) if p > 0 and _clean(t)]


def chapters(doc: pymupdf.Document) -> list[Chapter]:
    """Chapter page ranges (plus front and back matter), covering every page once."""
    toc = outline(doc)
    starts: list[tuple[int | None, str, int]] = []
    for i, e in enumerate(toc):
        m = RE_CHAPTER.match(e.title)
        if m:
            nxt = toc[i + 1] if i + 1 < len(toc) else None
            title = nxt.title if nxt is not None and nxt.page == e.page and not RE_CHAPTER.match(nxt.title) else ""
            starts.append((int(m.group(1)), title, e.page))
    if not starts:  # no "Chapter N" entries: top-level outline entries
        top = min((e.level for e in toc), default=1)
        starts = [(None, e.title, e.page) for e in toc if e.level == top]
    else:
        last = starts[-1][2]
        for e in toc:
            if e.page > last and e.title.lower() in BACK_MATTER and e.level == min(x.level for x in toc):
                starts.append((None, e.title, e.page))
                last = e.page
    if not starts:
        return [Chapter(None, "(whole document)", 1, doc.page_count)]
    if starts[0][2] > 1:
        starts.insert(0, (None, "Front matter", 1))
    out: list[Chapter] = []
    for i, (num, title, start) in enumerate(starts):
        end = (starts[i + 1][2] - 1) if i + 1 < len(starts) else doc.page_count
        if end >= start:
            out.append(Chapter(num, title, start, end))
    return out


def chapter_of(chapters_: list[Chapter], page: int) -> Chapter | None:
    for c in chapters_:
        if c.start <= page <= c.end:
            return c
    return None
