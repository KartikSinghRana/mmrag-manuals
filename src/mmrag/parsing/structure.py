"""Turn Docling raw items into typed Elements (rules only, no models).

Passes (rules and thresholds in configs/parsing.yaml):
1. type each raw item, keeping a heading stack for section paths:
   - page headers/footers are dropped (printed page labels come from PyMuPDF)
   - headings: Docling section headers, plus one-line text in a heading font; level from font style
   - captions: Docling captions or text starting "Figure x-y."
   - advisories (`warning`): text starting "Note:"/"Caution:"/"Warning:" or an upper-case label;
     a bare label line ("CAUTION") is merged with the text after it
   - numbered items ("1.", "2)") are candidate steps
   - tables: one `table` element (markdown) plus one `table_row` per data row, each row
     carrying the column headers and the table caption
2. merge continuations: a paragraph that starts in lower case continues the previous
   paragraph/step/advisory when that one has no end punctuation (column and page breaks)
3. link captions to figures/tables (Docling's caption link, else nearest caption on the page)
4. group numbered runs (1, 2, 3, ... in one section) and keep them as procedures only if
   most items start with an imperative verb; other runs become plain list paragraphs.
   Advisories between steps, just before step 1 or just after the last step attach to it.
5. assign deterministic ids: {doc}-p{page:04d}-{type}-{n:03d}
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mmrag.common import config
from mmrag.common.schemas import BBox, Element
from mmrag.common.text import clean_text
from mmrag.graph.refs import parse_caption
from mmrag.parsing.outline import Chapter, chapter_of

SHORT = {"section_heading": "hd", "paragraph": "para", "procedure_step": "step", "warning": "warn",
         "table": "tab", "figure": "fig", "caption": "cap"}
RE_FIG_REF_ONLY = re.compile(r"^\s*\[?\s*(Figures?|Fig\.)\s+\d", re.IGNORECASE)
RE_CAPTION_START = re.compile(r"^\s*(Figure|Table)\s+\d{1,2}-\d{1,3}[A-Za-z]?\s*[.:]")
RE_CAPTION_ANYWHERE = re.compile(r"(Figure|Table)\s+\d{1,2}-\d{1,3}[A-Za-z]?\s*[.:]")
RE_CAPTION_TEXT = re.compile(r"(?:Figure|Table)\s+\d{1,2}-\d{1,3}[A-Za-z]?\.\s+[^|]{3,120}")
RE_END_PUNCT = re.compile(r"[.!?:;)\]\"”']\s*$")
MIN_FIGURE_AREA = 40 * 40  # pt^2; smaller pictures are decorations (bullets, logos)
SKIPPABLE = {"figure", "caption", "table", "table_row"}  # may sit between a text block and its continuation

_VERBS_FILE = Path(__file__).with_name("imperative_verbs.txt")


def _load_verbs() -> frozenset[str]:
    words = []
    for line in _VERBS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip().lower()
        if line:
            words.extend(line.split())
    return frozenset(words)


IMPERATIVE = _load_verbs()


@dataclass
class _Ctx:
    doc_id: str
    chapters: list[Chapter]
    cfg: dict[str, Any]
    advisory: re.Pattern[str] = field(init=False)
    step: re.Pattern[str] = field(init=False)

    def __post_init__(self) -> None:
        self.advisory = re.compile(self.cfg["advisory_regex"])
        self.step = re.compile(self.cfg["step_regex"])


def heading_level(style: dict[str, Any] | None, cfg: dict[str, Any]) -> int | None:
    """Level from font style, or None if the style is not a heading style."""
    if not style:
        return None
    for rule in cfg["heading_styles"]:
        if style["font"] != rule["font"]:
            continue
        if style["size"] < rule.get("min_size", 0) or style["size"] > rule.get("max_size", 1e9):
            continue
        return int(rule["level"])
    return None


def _is_heading(raw: dict[str, Any], text: str, ctx: _Ctx) -> tuple[bool, int]:
    if not text or RE_FIG_REF_ONLY.match(text) or ctx.advisory.match(text) or RE_CAPTION_START.match(text):
        return False, 0
    lvl = heading_level(raw.get("style"), ctx.cfg)
    if raw["label"] in ("section_header", "title"):
        return True, lvl if lvl is not None else int(ctx.cfg.get("default_heading_level", 2))
    if raw["label"] in ("text", "paragraph") and lvl is not None:
        short = len(text) <= int(ctx.cfg.get("max_heading_chars", 90))
        if short and not RE_END_PUNCT.search(text) and raw.get("style", {}).get("n_fonts", 1) <= 2:
            return True, lvl
    return False, 0


def _severity(text: str, ctx: _Ctx) -> str | None:
    m = ctx.advisory.match(text)
    if not m:
        return None
    return (m.group(1) or m.group(2)).upper()


def _step_number(raw: dict[str, Any], text: str, ctx: _Ctx) -> int | None:
    if raw["label"] == "list_item":
        mm = re.match(r"^\(?(\d{1,2})[.)]?$", (raw.get("marker") or "").strip())
        if mm:
            return int(mm.group(1))
    m = ctx.step.match(text)
    if m and raw["label"] in ("list_item", "text", "paragraph"):
        return int(m.group(1))
    return None


def _first_word(step_text: str) -> str:
    body = re.sub(r"^\s*\(?\d{1,2}[.)]\s*", "", step_text)
    m = re.match(r"[A-Za-z][A-Za-z'-]*", body)
    return m.group(0).lower().split("-")[0] if m else ""


CONDITIONAL = frozenset("if when after before while once with using during for".split())
NOT_IMPERATIVE_EARLY = frozenset("is are was were must should can may will shall has have does".split())
RE_TERM_DEFINITION = re.compile(
    r"^\s*\(?\d{1,2}[.)]\s*(?:"
    r"[A-Z][a-z]+(?: [a-z]+){0,2}[-–—]\s*(?:any|a|an|the|one|two|three|wires?|that|which)\b"  # "Wire group-two or more"
    r"|[A-Z][a-z]+(?: [a-z]+)? \()")  # "Charge rate (higher ...)"


def is_imperative(step_text: str) -> bool:
    """Does a numbered item read as an instruction ("Remove the cotter pin.")?

    - "If/When ..., <verb> ..." counts only if an imperative verb follows the comma;
    - "Term-definition" or "Term (explanation)" items are not instructions;
    - a copula or modal in the first four words ("Wires must ...", "Clean cracks are ...")
      marks a statement, not an instruction.
    """
    body = re.sub(r"^\s*\(?\d{1,2}[.)]\s*", "", step_text)
    words = re.findall(r"[A-Za-z'-]+", body.lower())
    if not words:
        return False
    first = words[0].split("-")[0]
    if first in CONDITIONAL:
        head, _, rest = body.partition(",")
        nxt = re.findall(r"[A-Za-z'-]+", rest.lower())
        return bool(rest) and bool(nxt) and nxt[0] in IMPERATIVE
    if RE_TERM_DEFINITION.match(step_text) or any(w in NOT_IMPERATIVE_EARLY for w in words[1:4]):
        return False
    return first in IMPERATIVE


def _headers(grid: list[list[str]], header_rows: int) -> list[str]:
    """Column headers: join multi-row header cells top to bottom, dropping repeats from spans."""
    n_cols = max(len(r) for r in grid)
    heads: list[str] = []
    for c in range(n_cols):
        parts: list[str] = []
        for r in range(header_rows):
            cell = grid[r][c] if c < len(grid[r]) else ""
            if cell and (not parts or parts[-1] != cell):
                parts.append(cell)
        heads.append(" / ".join(parts) if parts else f"Column {c + 1}")
    return heads


def _table_markdown(caption: str, heads: list[str], rows: list[list[str]]) -> str:
    def esc(s: str) -> str:
        return s.replace("|", "\\|").replace("\n", " ")

    lines = [caption] if caption else []
    lines.append("| " + " | ".join(esc(h) for h in heads) + " |")
    lines.append("|" + "---|" * len(heads))
    lines.extend("| " + " | ".join(esc(c) for c in r) + " |" for r in rows)
    return "\n".join(lines)


def _area(b: BBox) -> float:
    return max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)


def _inter(a: BBox, b: BBox) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def _h_overlap(a: BBox, b: BBox) -> float:
    """Horizontal overlap of a and b as a share of a's width."""
    w = max(a.x1 - a.x0, 1e-6)
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) / w


_BULLET = re.compile(r"^\s*([·•▪*–-])\s")


def _cell_shape(cell: str) -> str:
    """'6.7 lb/gal' -> 'N lb/gal'; bare numbers have no unit shape."""
    shape = re.sub(r"\d+(?:[.,]\d+)*", "N", cell.strip().lower())
    return shape if re.search(r"[a-z]", shape) and "N" in shape else ""


def _header_is_data(head: list[str], body: list[list[str]]) -> bool:
    """Docling sometimes marks the first line of a bulleted two-column list as the header
    ("· Avgas | 6 lb/gal"). Such a row repeats the body's bullet or value-with-unit shape."""
    if not body:
        return False
    for c, h in enumerate(head):
        col = [r[c] for r in body if c < len(r) and r[c]]
        if not h or len(col) < 2:
            continue
        hb = _BULLET.match(h)
        if hb and sum(1 for v in col if (m := _BULLET.match(v)) and m.group(1) == hb.group(1)) * 2 >= len(col):
            return True
        hs = _cell_shape(h)
        if hs and sum(1 for v in col if _cell_shape(v) == hs) * 2 >= len(col):
            return True
    return False


def _row_text(label: str, title: str, heads: list[str], row: list[str], group: str) -> str:
    pairs = [f"{h}: {v}" if h else v for h, v in zip(heads, row) if v]
    prefix = f"{label} ({title})" if label and title else (label or title or "Table")
    if group:
        prefix += f" [{group}]"
    return f"{prefix}: " + "; ".join(pairs)


class _Builder:
    def __init__(self, doc_id: str, chapters: list[Chapter]) -> None:
        self.ctx = _Ctx(doc_id, chapters, config.load("parsing"))
        self.doc_id = doc_id
        self.els: list[Element] = []
        self.by_ref: dict[str, Element] = {}
        self.stats: Counter = Counter()
        self._n = 0
        self._caption_text: dict[str, str] = {}

    # ---- pass 1 -------------------------------------------------------------------------
    def _new(self, raw: dict[str, Any], etype: str, section_path: list[str], **kw: Any) -> Element:
        self._n += 1
        b = raw["bbox"]
        meta: dict[str, Any] = {"docling_label": raw["label"]}
        if raw.get("extra_prov"):
            meta["extra_prov"] = raw["extra_prov"]
        el = Element(id=f"tmp-{self._n:06d}", doc_id=self.doc_id, page=int(raw["page"]),
                     bbox=BBox(x0=b[0], y0=b[1], x1=b[2], y1=b[3]), type=etype,
                     section_path=list(section_path), order=0, meta=meta, **kw)
        self.els.append(el)
        self.by_ref[raw["self_ref"]] = el
        return el

    def type_items(self, raw_items: list[dict[str, Any]]) -> None:
        ctx = self.ctx
        stack: list[tuple[int, str]] = []
        current: Chapter | None = None
        skip_next = False
        for i, raw in enumerate(raw_items):
            if skip_next:
                skip_next = False
                continue
            label, page = raw["label"], int(raw["page"])
            ch = chapter_of(ctx.chapters, page)
            if ch is not current:
                current, stack = ch, []
            path = ([ch.label] if ch else []) + [t for _, t in stack]
            if label in ("page_footer", "page_header", "document_index"):
                self.stats["dropped_furniture"] += 1
                continue
            text = clean_text(raw.get("text", "") or "")
            if label in ("picture", "chart"):
                b = raw["bbox"]
                if (b[2] - b[0]) * (b[3] - b[1]) < MIN_FIGURE_AREA or not raw.get("image_file"):
                    self.stats["dropped_small_picture"] += 1
                    continue
                el = self._new(raw, "figure", path, text="", image_path=f"crops/{raw['image_file']}")
                el.meta["caption_refs"] = raw.get("caption_refs", [])
                if raw.get("inner_text"):
                    el.meta["inner_text"] = clean_text(raw["inner_text"])
                continue
            if label == "table":
                self._table(raw, path)
                continue
            if not text:
                continue
            if label == "caption":  # drop a short stray prefix ("65 Figure 10-37. ...") from the picture
                m = RE_CAPTION_ANYWHERE.search(text[:20])
                if m and m.start() > 0:
                    text = text[m.start():]
            if label == "caption" or RE_CAPTION_START.match(text):
                el = self._new(raw, "caption", path, text=text)
                cap = parse_caption(text)
                if cap:
                    el.meta["label"] = f"{'Figure' if cap[0] == 'figure' else 'Table'} {cap[1]}"
                continue
            is_h, lvl = _is_heading(raw, text, ctx)
            if is_h:
                chapter_title = ch is not None and ch.title and (
                    text.lower().startswith(ch.title.lower()) or re.fullmatch(r"Chapter\s+\d+", text, re.I))
                if chapter_title:
                    el = self._new(raw, "section_heading", path, text=text)
                    el.meta["level"] = 0
                    continue
                stack = [(lv, t) for lv, t in stack if lv < lvl]
                el = self._new(raw, "section_heading", ([ch.label] if ch else []) + [t for _, t in stack], text=text)
                el.meta["level"] = lvl
                stack.append((lvl, text))
                continue
            sev = _severity(text, ctx)
            if sev:
                body = text
                nxt = raw_items[i + 1] if i + 1 < len(raw_items) else None
                if len(text) <= 12 and nxt and nxt["page"] == page and nxt["label"] in ("text", "paragraph", "list_item"):
                    body = f"{text} {clean_text(nxt['text'])}"
                    skip_next = True
                self._new(raw, "warning", path, text=body, severity=sev)
                continue
            n = _step_number(raw, text, ctx)
            if n is not None:
                body = text if re.match(rf"^\s*\(?{n}[.)]", text) else f"{n}. {text}"
                self._new(raw, "procedure_step", path, text=body, step_number=n)
                continue
            el = self._new(raw, "paragraph", path, text=text)
            if label == "list_item":
                el.meta["list_item"] = True

    def _table(self, raw: dict[str, Any], path: list[str]) -> None:
        tab = raw.get("table") or {}
        grid = [[clean_text(c) for c in row] for row in tab.get("grid", [])]
        if not grid or not any(any(c for c in r) for r in grid):
            self.stats["dropped_empty_table"] += 1
            return
        hr = min(max(int(tab.get("header_rows", 0)), 1), max(len(grid) - 1, 1))
        # a header row whose cells are all the same text is a title spanning the table
        # ("Weight and Balance Data / Aircraft Serial #..."), not part of each column header
        title_rows = [r for r in range(hr) if len(grid[r]) > 2 and grid[r][0] and len(set(grid[r])) == 1]
        head_grid = [row for r, row in enumerate(grid[:hr]) if r not in title_rows] or grid[:1]
        heads = _headers(head_grid, len(head_grid))
        if hr == 1 and not title_rows and _header_is_data(grid[0], grid[1:]):
            heads, hr = [""] * len(heads), 0
            self.stats["header_row_was_data"] += 1
        rows = [r + [""] * (len(heads) - len(r)) for r in grid[hr:]]
        tel = self._new(raw, "table", path, text="", headers=heads,
                        image_path=f"crops/{raw['image_file']}" if raw.get("image_file") else None)
        tel.meta.update({"n_rows": len(rows), "n_cols": len(heads), "caption_refs": raw.get("caption_refs", [])})
        tel.meta["_rows"] = rows
        if title_rows:
            tel.meta["table_title"] = " ".join(grid[r][0] for r in title_rows)

    def _emit_rows(self) -> None:
        """Row elements go right after their table (after caption linking fixed the label)."""
        out: list[Element] = []
        for el in self.els:
            out.append(el)
            if el.type != "table":
                continue
            rows = el.meta.pop("_rows")
            heads = el.headers or []
            cap_text = self._caption_text.get(el.id, "")
            cap = parse_caption(cap_text)
            title = cap[2].rstrip(".") if cap else ""
            el.text = _table_markdown("\n".join(x for x in (cap_text, el.meta.get("table_title", "")) if x),
                                      heads, rows)
            group, ri = "", 0
            for row in rows:
                filled = [c for c in row if c]
                if not filled:
                    continue
                if len(heads) > 2 and len(filled) == 1 and row[0] and not re.match(r"^[\d./ -]", row[0]):
                    group = row[0]  # a section row inside the table, e.g. "Aluminum alloy"
                    continue
                ri += 1
                self._n += 1
                out.append(Element(
                    id=f"tmp-{self._n:06d}", doc_id=el.doc_id, page=el.page, bbox=el.bbox, type="table_row",
                    section_path=el.section_path, order=0, table_id=el.id, table_label=el.table_label,
                    row_index=ri, headers=heads,
                    text=_row_text(el.table_label or "", title, heads, row, group),
                    meta={"cells": row, "group": group} if group else {"cells": row},
                ))
                self.stats["table_row"] += 1
        self.els = out

    def resolve_overlaps(self) -> None:
        """Docling sometimes emits a picture and a table for the same region (30B p267, 31B p829).

        IoU >= 0.9: one object; keep the table (structured), carry over the picture's caption
        links, inner text and crop. A table lying inside a larger figure (a composite exhibit
        such as the TCDS in 30B Figure 10-1) is kept and marked part of that figure; it takes
        the figure's caption after linking.
        """
        figs = [e for e in self.els if e.type == "figure"]
        drop: set[int] = set()
        for t in (e for e in self.els if e.type == "table"):
            for f in figs:
                if f.page != t.page or id(f) in drop or not (f.bbox and t.bbox):
                    continue
                i = _inter(t.bbox, f.bbox)
                if i <= 0:
                    continue
                iou = i / (_area(t.bbox) + _area(f.bbox) - i)
                if iou >= 0.9:
                    t.meta["caption_refs"] = t.meta.get("caption_refs", []) + f.meta.get("caption_refs", [])
                    if f.meta.get("inner_text"):
                        t.meta["inner_text"] = f.meta["inner_text"]
                    t.meta["picture_crop"] = f.image_path
                    if not t.image_path:
                        t.image_path = f.image_path
                    for r, e in list(self.by_ref.items()):
                        if e is f:
                            self.by_ref[r] = t
                    drop.add(id(f))
                    self.stats["picture_table_duplicates_merged"] += 1
                elif i / max(_area(t.bbox), 1e-6) >= 0.9:
                    t.meta["_part_of"] = f
                    self.stats["tables_inside_figures"] += 1
        self.els = [e for e in self.els if id(e) not in drop]

    # ---- pass 2 -------------------------------------------------------------------------
    def merge_continuations(self) -> None:
        keep: list[Element] = []
        last_text: Element | None = None
        for el in self.els:
            if el.type == "paragraph" and last_text is not None and el.text[:1].islower() \
                    and not RE_END_PUNCT.search(last_text.text) and 0 <= el.page - last_text.page <= 2:
                sep = "" if last_text.text.endswith("-") else " "
                last_text.text = f"{last_text.text}{sep}{el.text}"
                cont = last_text.meta.setdefault("continued", [])
                cont.append({"page": el.page, "bbox": [el.bbox.x0, el.bbox.y0, el.bbox.x1, el.bbox.y1]}
                            if el.bbox else {"page": el.page})
                for r, e in list(self.by_ref.items()):
                    if e is el:
                        self.by_ref[r] = last_text
                self.stats["merged_continuations"] += 1
                continue
            keep.append(el)
            if el.type in ("paragraph", "procedure_step", "warning"):
                last_text = el
            elif el.type not in SKIPPABLE:
                last_text = None
        self.els = keep

    # ---- pass 3 -------------------------------------------------------------------------
    def link_captions(self) -> None:
        """Pair figures/tables with captions in three rounds.

        1. the caption directly below (FAA layout: captions sit under their figure),
           closest pairs first;
        2. Docling's own caption link;
        3. the nearest unused caption on the same page (below preferred).
        Docling alone is not enough: on stacked tables it links each caption to the
        table that follows it (seen on 32B p210).
        """
        captions = [e for e in self.els if e.type == "caption"]
        targets = [e for e in self.els if e.type in ("figure", "table")]
        by_tmp = {c.id: c for c in captions}
        pairs: dict[str, str] = {}
        used: set[str] = set()

        cands = []
        for t in targets:
            for c in captions:
                if c.page != t.page or c.bbox is None or t.bbox is None:
                    continue
                gap = c.bbox.y0 - t.bbox.y1
                if -8 <= gap <= 45 and _h_overlap(c.bbox, t.bbox) >= 0.5:
                    cands.append((gap, t.id, c.id))
        for _gap, tid, cid in sorted(cands):
            if tid not in pairs and cid not in used:
                pairs[tid] = cid
                used.add(cid)
                self.stats["caption_linked_below"] += 1
        for t in targets:
            if t.id in pairs:
                continue
            for ref in t.meta.get("caption_refs", []):
                c = self.by_ref.get(ref)
                if c is not None and c.type == "caption" and c.id not in used:
                    pairs[t.id] = c.id
                    used.add(c.id)
                    self.stats["caption_linked_docling"] += 1
                    break
        for t in targets:
            if t.id in pairs or t.bbox is None:
                continue

            def dist(c: Element, t: Element = t) -> float:
                assert c.bbox is not None and t.bbox is not None
                below = c.bbox.y0 - t.bbox.y1
                return below if below >= -5 else 1000 + abs(below)

            same = [c for c in captions if c.page == t.page and c.id not in used and c.bbox]
            if same:
                best = min(same, key=dist)
                pairs[t.id] = best.id
                used.add(best.id)
                self.stats["caption_linked_nearest"] += 1

        self._caption_text: dict[str, str] = {}
        for t in targets:
            t.meta.pop("caption_refs", None)
            cid = pairs.get(t.id)
            if cid is None:
                # round 4: a caption drawn inside the figure (rotated full-page charts), read
                # from the figure's own text
                m = RE_CAPTION_TEXT.search(t.meta.get("inner_text", ""))
                if m:
                    cap = parse_caption(m.group(0))
                    if cap:
                        lab = f"{'Figure' if cap[0] == 'figure' else 'Table'} {cap[1]}"
                        t.figure_label = lab
                        t.text = t.text or m.group(0).strip()
                        if t.type == "table":
                            t.table_label = lab
                        t.meta["caption_from_inner_text"] = True
                        self.stats["caption_from_inner_text"] += 1
                        continue
                self.stats[f"{t.type}_without_caption"] += 1
                continue
            cap_el = by_tmp[cid]
            t.caption_id = cid  # temporary id, remapped in assign_ids
            cap_el.meta["caption_of"] = t.id
            self._caption_text[t.id] = cap_el.text
            lab = cap_el.meta.get("label")
            if t.type == "figure":
                t.figure_label = lab
                t.text = cap_el.text
            else:
                t.table_label = t.figure_label = lab
        for t in targets:
            parent = t.meta.pop("_part_of", None)
            if parent is not None:
                t.meta["part_of_figure"] = parent.id  # temporary id, remapped in assign_ids
                if not t.caption_id and parent.caption_id:
                    t.caption_id = parent.caption_id
                    t.table_label = t.figure_label = parent.figure_label
                    self._caption_text[t.id] = self._caption_text.get(parent.id, "")
                    self.stats["table_caption_from_parent_figure"] += 1

    # ---- pass 4 -------------------------------------------------------------------------
    def group_procedures(self) -> None:
        seq = [e for e in self.els if e.type != "table_row"]
        runs: list[list[int]] = []  # indices into seq of numbered items, per run
        cur: list[int] = []
        expected, section = 0, None
        for i, el in enumerate(seq):
            if el.type == "section_heading":
                if cur:
                    runs.append(cur)
                cur, expected, section = [], 0, None
                continue
            if el.type != "procedure_step":
                continue
            n, sec = el.step_number or 0, tuple(el.section_path)
            if cur and n == expected and sec == section:
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = [i]
            expected, section = n + 1, sec
        if cur:
            runs.append(cur)

        proc_n = 0
        for run in runs:
            steps = [seq[i] for i in run]
            imper = sum(is_imperative(s.text) for s in steps)
            if steps[0].step_number == 1 and len(steps) >= 2 and imper / len(steps) >= 0.5:
                proc_n += 1
                pid = f"{self.doc_id}-proc-{proc_n:04d}"
                for s in steps:
                    s.procedure_id = pid
                self._attach_advisories(seq, run, pid)
                self.stats["procedures"] += 1
                self.stats["procedure_steps"] += len(steps)
            else:
                for s in steps:  # a numbered list that is not a procedure
                    s.type = "paragraph"
                    s.meta["list_number"] = s.step_number
                    s.step_number = None
                self.stats["numbered_lists_not_procedures"] += 1

    def _attach_advisories(self, seq: list[Element], run: list[int], pid: str) -> None:
        first, last = run[0], run[-1]
        sec = tuple(seq[first].section_path)
        for j in range(first + 1, last):  # between steps
            if seq[j].type == "warning":
                seq[j].procedure_id, seq[j].meta["advisory_position"] = pid, "within"
        j, gap = first - 1, 0  # before step 1: allow one intro paragraph and figures in between
        while j >= 0 and gap <= 1 and seq[j].type != "section_heading":
            if seq[j].type == "warning" and tuple(seq[j].section_path) == sec and seq[j].procedure_id is None:
                seq[j].procedure_id, seq[j].meta["advisory_position"] = pid, "before"
            elif seq[j].type in ("paragraph", "procedure_step"):
                gap += 1
            j -= 1
        j = last + 1  # right after the last step (figures/captions may intervene)
        while j < len(seq) and seq[j].type in ("figure", "caption", "warning", "table"):
            if seq[j].type == "warning" and seq[j].procedure_id is None:
                seq[j].procedure_id, seq[j].meta["advisory_position"] = pid, "after"
            j += 1

    # ---- pass 5 -------------------------------------------------------------------------
    def assign_ids(self) -> None:
        counters: Counter = Counter()
        remap: dict[str, str] = {}
        row_counts: Counter = Counter()
        for order, el in enumerate(self.els):
            el.order = order
            if el.type == "table_row":
                tid = remap[el.table_id] if el.table_id in remap else el.table_id
                row_counts[tid] += 1
                new = f"{tid}-row-{row_counts[tid]:02d}"
                el.table_id = tid
            else:
                counters[(el.page, el.type)] += 1
                new = f"{self.doc_id}-p{el.page:04d}-{SHORT[el.type]}-{counters[(el.page, el.type)]:03d}"
            remap[el.id] = new
            el.id = new
        first_with_label: dict[str, str] = {}
        for el in self.els:  # "Figure 10-1 ... (continued)" parts point at the first part
            if el.type in ("figure", "table") and el.figure_label:
                if el.figure_label in first_with_label:
                    el.meta["continuation_of"] = first_with_label[el.figure_label]
                else:
                    first_with_label[el.figure_label] = el.id
        for el in self.els:
            if el.caption_id:
                el.caption_id = remap.get(el.caption_id, el.caption_id)
            for k in ("caption_of", "part_of_figure"):
                if k in el.meta:
                    el.meta[k] = remap.get(el.meta[k], el.meta[k])


def build_document(doc_id: str, raw_items: list[dict[str, Any]], chapters: list[Chapter],
                   printed_pages: dict[int, str] | None = None) -> tuple[list[Element], dict[str, Any]]:
    """Typed elements for one document in reading order, plus stats."""
    b = _Builder(doc_id, chapters)
    b.type_items(raw_items)
    b.resolve_overlaps()
    b.merge_continuations()
    b.link_captions()
    b._emit_rows()
    b.group_procedures()
    b.assign_ids()
    for el in b.els:
        if printed_pages and printed_pages.get(el.page):
            el.meta["printed_page"] = printed_pages[el.page]
    counts = Counter(e.type for e in b.els)
    b.stats.update({f"n_{k}": v for k, v in counts.items()})
    b.stats["warnings_in_procedures"] = sum(1 for e in b.els if e.type == "warning" and e.procedure_id)
    return b.els, {"stats": dict(sorted(b.stats.items()))}
