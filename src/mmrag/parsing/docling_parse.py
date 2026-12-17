"""Run Docling on a page range and return plain-JSON "raw items".

A raw item is one Docling layout element with: page, top-left bbox (PDF
points), Docling label, text, list marker, the dominant font style of its
spans (from PyMuPDF, used for heading levels), table grid, and the path of
a saved PNG crop for pictures and tables. Structure building
(`mmrag.parsing.structure`) turns raw items into typed Elements.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf

from mmrag.common import config

log = logging.getLogger(__name__)

KEEP_LABELS = {
    "caption", "chart", "footnote", "formula", "list_item", "page_footer", "page_header", "picture",
    "section_header", "table", "text", "title", "paragraph", "code", "reference", "document_index",
}


@lru_cache(maxsize=1)
def converter() -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    try:
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    except ImportError:  # older layout
        from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions

    cfg = config.load("parsing")["docling"]
    opts = PdfPipelineOptions()
    opts.do_ocr = bool(cfg.get("do_ocr", False))
    opts.do_table_structure = True
    opts.table_structure_options.mode = (
        TableFormerMode.ACCURATE if cfg.get("table_mode", "accurate") == "accurate" else TableFormerMode.FAST
    )
    opts.generate_picture_images = True
    opts.generate_table_images = True
    opts.images_scale = float(cfg.get("images_scale", 2.0))
    device = AcceleratorDevice.CUDA if cfg.get("device", "cuda") == "cuda" else AcceleratorDevice.CPU
    opts.accelerator_options = AcceleratorOptions(device=device, num_threads=int(cfg.get("num_threads", 8)))
    log.info("Docling converter: OCR=%s, tables=%s, images_scale=%s, device=%s",
             opts.do_ocr, cfg.get("table_mode"), opts.images_scale, device)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _span_style(page: pymupdf.Page, rect: pymupdf.Rect) -> dict[str, Any] | None:
    """Dominant (font, size, color, bold, italic) of the text spans inside `rect`, weighted by length."""
    votes: Counter = Counter()
    clip = rect + (-1, -1, 1, 1)
    for b in page.get_text("dict", clip=clip)["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                t = s["text"].strip()
                if not t:
                    continue
                key = (s["font"], round(float(s["size"]), 1), int(s["color"]), int(s["flags"]))
                votes[key] += len(t)
    if not votes:
        return None
    (font, size, color, flags), _ = votes.most_common(1)[0]
    return {"font": font, "size": size, "color": f"#{color:06x}", "bold": bool(flags & 16),
            "italic": bool(flags & 2), "n_fonts": len(votes)}


def _table_grid(item: Any) -> dict[str, Any]:
    data = item.data
    grid = [[(c.text or "").strip() for c in row] for row in data.grid]
    header_rows = 0
    for row in data.grid:
        if row and all(c.column_header for c in row if (c.text or "").strip()) and any(
                (c.text or "").strip() for c in row):
            header_rows += 1
        else:
            break
    return {"n_rows": data.num_rows, "n_cols": data.num_cols, "grid": grid, "header_rows": header_rows}


RE_PRINTED = re.compile(r"^\s*(\d{1,2}-\d{1,3}|[ivxlc]{1,6})\s*$")


def printed_label(page: pymupdf.Page) -> str | None:
    """The printed page number ("9-12") from the bottom margin, if any."""
    h = page.rect.height
    for b in page.get_text("blocks"):
        if b[1] > 0.88 * h and RE_PRINTED.match(b[4]):
            return b[4].strip()
    return None


def inner_text(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """Text drawn inside a figure (labels, part numbers), which Docling leaves out."""
    words = page.get_text("words", clip=rect)
    words.sort(key=lambda w: (w[5], w[6], w[7]))  # block, line, word order
    out: list[str] = []
    for blk in sorted({w[5] for w in words}):
        out.append(" ".join(w[4] for w in words if w[5] == blk))
    return " | ".join(t for t in out if t.strip())


def parse_range(pdf_path: Path, doc_id: str, start: int, end: int,
                crops_dir: Path) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Parse pages start..end (1-based, inclusive) of `pdf_path` into raw items plus per-page facts."""
    res = converter().convert(pdf_path, page_range=(start, end), raises_on_error=True)
    ddoc = res.document
    pdf = pymupdf.open(pdf_path)
    crops_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    pic_counter: Counter = Counter()
    try:
        for order, (item, level) in enumerate(ddoc.iterate_items()):
            lab = getattr(item, "label", "")
            label = lab.value if hasattr(lab, "value") else str(lab)
            if label not in KEEP_LABELS or not getattr(item, "prov", None):
                continue
            prov = item.prov[0]
            page_no = int(prov.page_no)
            page_h = ddoc.pages[page_no].size.height
            bb = prov.bbox.to_top_left_origin(page_h)
            bbox = [round(bb.l, 1), round(bb.t, 1), round(bb.r, 1), round(bb.b, 1)]
            raw: dict[str, Any] = {
                "doc_id": doc_id, "page": page_no, "bbox": bbox, "label": label,
                "text": (getattr(item, "text", "") or "").strip(), "order": order,
                "self_ref": item.self_ref, "tree_level": level,
            }
            if len(item.prov) > 1:  # element continues on another page / region
                raw["extra_prov"] = []
                for p in item.prov[1:]:
                    b2 = p.bbox.to_top_left_origin(ddoc.pages[p.page_no].size.height)
                    raw["extra_prov"].append({"page": int(p.page_no),
                                              "bbox": [round(b2.l, 1), round(b2.t, 1), round(b2.r, 1), round(b2.b, 1)]})
            if label == "list_item":
                raw["enumerated"] = bool(getattr(item, "enumerated", False))
                raw["marker"] = getattr(item, "marker", "") or ""
            if label in ("text", "section_header", "title", "list_item", "caption", "paragraph"):
                style = _span_style(pdf[page_no - 1], pymupdf.Rect(*bbox))
                if style:
                    raw["style"] = style
            if label in ("picture", "chart", "table"):
                raw["caption_refs"] = [c.cref for c in getattr(item, "captions", [])]
                try:
                    raw["caption_text"] = item.caption_text(ddoc) or ""
                except Exception:  # noqa: BLE001
                    raw["caption_text"] = ""
                kind = "table" if label == "table" else "pic"
                pic_counter[(page_no, kind)] += 1
                name = f"{doc_id}-p{page_no:04d}-{kind}-{pic_counter[(page_no, kind)]:02d}.png"
                if label != "table":
                    raw["inner_text"] = inner_text(pdf[page_no - 1], pymupdf.Rect(*bbox))
                img = item.get_image(ddoc)
                if img is not None:
                    path = crops_dir / name
                    img.save(path)
                    raw["image_file"] = name
                    raw["image_size"] = list(img.size)
            if label == "table":
                raw["table"] = _table_grid(item)
            items.append(raw)
        pages = {p: {"printed": printed_label(pdf[p - 1]),
                     "size": [round(pdf[p - 1].rect.width, 1), round(pdf[p - 1].rect.height, 1)]}
                 for p in range(start, end + 1)}
    finally:
        pdf.close()
    return items, pages


RE_CAPTION_LABEL = re.compile(r"(?:Figure|Table)\s+\d{1,2}-\d{1,3}[A-Za-z]?\s*[.:]")


def split_merged_captions(items: list[dict[str, Any]], pdf: pymupdf.Document) -> int:
    """Split captions Docling merged across the two columns ("Figure 4-150. ... Figure 4-151. ...").

    Docling joins side-by-side captions into one item and interleaves their lines. When a
    caption holds two labels and spans the column gutter, it is replaced by two caption
    items, one per column, whose text is read again with PyMuPDF from each half.
    Returns the number of captions split. Item order and self_refs stay stable.
    """
    out: list[dict[str, Any]] = []
    n = 0
    for it in items:
        if it["label"] == "caption" and len(RE_CAPTION_LABEL.findall(it.get("text", ""))) == 2:
            page = pdf[it["page"] - 1]
            mid = page.rect.width / 2
            x0, y0, x1, y1 = it["bbox"]
            if x0 < mid - 20 and x1 > mid + 20:
                halves = [(x0, y0, mid, y1), (mid, y0, x1, y1)]
                texts = [" ".join(page.get_text("text", clip=pymupdf.Rect(*h) + (-1, -1, 1, 1)).split())
                         for h in halves]
                if all(RE_CAPTION_LABEL.match(t) for t in texts):
                    for k, (h, t) in enumerate(zip(halves, texts)):
                        part = dict(it, bbox=[round(v, 1) for v in h], text=t)
                        part["self_ref"] = it["self_ref"] if k == 0 else f"{it['self_ref']}#split{k}"
                        part["split_from"] = it["self_ref"]
                        out.append(part)
                    n += 1
                    continue
        out.append(it)
    items[:] = out
    return n
