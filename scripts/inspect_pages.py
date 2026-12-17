"""Render pages next to the same page with element boxes drawn on top, for manual inspection.

    python -m scripts.inspect_pages --random 12            # 12 random selected pages (fixed seed)
    python -m scripts.inspect_pages --pages 31B:181 32B:210

PNGs go to data/parsed/inspection/ (not committed). Box colours by element type;
each box is labelled with its type, the last part of its id, and, for steps,
the procedure and step number. Write findings to docs/PARSE_INSPECTION.md.
"""

from __future__ import annotations

import argparse
import random

from mmrag.common.env import setup

COLORS = {
    "section_heading": (220, 30, 30), "paragraph": (40, 90, 220), "procedure_step": (0, 160, 60),
    "warning": (255, 140, 0), "table": (150, 40, 200), "figure": (0, 170, 190), "caption": (120, 120, 120),
}


def main(argv: list[str] | None = None) -> int:
    setup()
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont

    from mmrag.common import config
    from mmrag.parsing.stage import pdf_path
    from mmrag.parsing.store import ElementStore

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--random", type=int, default=0, help="number of random pages")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pages", nargs="*", default=[], help="DOC:PAGE ...")
    ap.add_argument("--dpi", type=int, default=90)
    args = ap.parse_args(argv)

    store = ElementStore()
    info = store.pages_info()
    targets = [(p.split(":")[0], int(p.split(":")[1])) for p in args.pages]
    if args.random:
        allp = [(d, p) for d in sorted(info) for p in info[d]["pages"]]
        targets += random.Random(args.seed).sample(allp, args.random)
    out = config.path("data/parsed/inspection")
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()

    for doc_id, page in targets:
        pdf = pymupdf.open(pdf_path(doc_id))
        pix = pdf[page - 1].get_pixmap(dpi=args.dpi)
        pdf.close()
        base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        over = base.copy()
        draw = ImageDraw.Draw(over, "RGBA")
        s = args.dpi / 72.0
        els = [e for e in store.by_page.get((doc_id, page), []) if e.type != "table_row"]
        for e in els:
            boxes = [(e.page, e.bbox)] if e.bbox else []
            for c in e.meta.get("continued", []) + e.meta.get("extra_prov", []):
                if c.get("bbox") and c["page"] == page:
                    boxes.append((page, type("B", (), dict(zip(("x0", "y0", "x1", "y1"), c["bbox"])))))
            col = COLORS.get(e.type, (0, 0, 0))
            for _p, b in boxes:
                rect = [b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s]
                draw.rectangle(rect, outline=col + (255,), width=2, fill=col + (28,))
                tag = f"{e.type}:{e.id.rsplit('-', 2)[-2]}-{e.id.rsplit('-', 1)[-1]}"
                if e.step_number:
                    tag += f" #{e.step_number} {e.procedure_id[-4:] if e.procedure_id else ''}"
                if e.severity:
                    tag += f" {e.severity}" + (" ->proc" if e.procedure_id else "")
                if e.type == "section_heading":
                    tag += f" L{e.meta.get('level')}"
                if e.figure_label:
                    tag += f" {e.figure_label}"
                draw.text((rect[0] + 2, rect[1] + 1), tag, fill=col + (255,), font=font)
        canvas = Image.new("RGB", (base.width * 2 + 10, base.height), "white")
        canvas.paste(base, (0, 0))
        canvas.paste(over, (base.width + 10, 0))
        path = out / f"{doc_id}-p{page:04d}.png"
        canvas.save(path)
        print(f"{path}  ({len(els)} elements; section: {' > '.join(els[0].section_path) if els else '-'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
