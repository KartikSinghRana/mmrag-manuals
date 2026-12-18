"""Cached resources and small helpers for the Streamlit demo (kept out of the page script)."""

from __future__ import annotations

import io
from typing import Any

import streamlit as st

from mmrag.common.env import setup

setup()


@st.cache_resource(show_spinner="Loading indexes, graph and models (first run only)")
def pipeline() -> Any:
    from mmrag.pipeline import Pipeline

    p = Pipeline()
    _ = p.store, p.retriever, p.graph  # load everything once, before the first question
    return p


def answer(question: str, cfg: str, verify: bool | None) -> Any:
    return pipeline().answer(question, cfg, verify)


def element(eid: str) -> dict[str, Any] | None:
    try:
        return pipeline().store.get(eid).model_dump()
    except KeyError:
        return None


def crop_path(e: dict[str, Any]) -> str:
    from mmrag.common import config

    return str(config.path(config.load("parsing")["parsed_dir"]) / e["image_path"])


def boxes(e: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    """All boxes of an element on its own page (a paragraph can continue in another column)."""
    out = []
    if e.get("bbox"):
        b = e["bbox"]
        out.append((b["x0"], b["y0"], b["x1"], b["y1"]))
    for c in e.get("meta", {}).get("continued", []) + e.get("meta", {}).get("extra_prov", []):
        if c.get("bbox") and c.get("page") == e["page"]:
            out.append(tuple(c["bbox"]))
    return out


@st.cache_data(max_entries=64, show_spinner=False)
def page_png(doc_id: str, page: int, rects: tuple[tuple[float, float, float, float], ...], dpi: int = 110) -> bytes:
    import pymupdf
    from PIL import Image, ImageDraw

    from mmrag.parsing.stage import pdf_path

    with pymupdf.open(pdf_path(doc_id)) as pdf:
        pix = pdf[page - 1].get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    draw = ImageDraw.Draw(img, "RGBA")
    s = dpi / 72.0
    for x0, y0, x1, y1 in rects:
        draw.rectangle([x0 * s - 3, y0 * s - 3, x1 * s + 3, y1 * s + 3], outline=(236, 70, 71, 255), width=3,
                       fill=(236, 70, 71, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def verifier_note(trace: list[dict[str, Any]]) -> str:
    step = next((s for s in trace if s["node"] == "verify"), None)
    if step is None or "rounds" not in step["detail"]:
        return ""
    d = step["detail"]
    first = d["rounds"][0]
    parts = ["Verifier: passed first time" if first["passed"] else f"Verifier: failed ({first['feedback'][:160]})"]
    if d.get("repairs"):
        parts.append(f"{d['repairs']} repair round(s)" + (", then abstained" if d.get("abstained_by_verifier") else ", then passed"))
    if d.get("advisories_appended"):
        parts.append(f"appended {len(d['advisories_appended'])} graph-linked advisory(ies)")
    return "; ".join(parts) + "."


def summarize_step(step: dict[str, Any]) -> str:
    n, d = step["node"], step["detail"]
    if n == "analyze":
        return (f"Kind **{d.get('kind', '?')}**, safety-relevant: **{d.get('safety_relevant', '?')}**. "
                f"Sub-queries: {', '.join(map(str, d.get('sub_queries', []))) or 'none'}.")
    if n == "route":
        return "Tools: " + ", ".join(f"`{c.get('tool', c) if isinstance(c, dict) else c}`" for c in d.get("calls", []))
    if n == "retrieve":
        hits = d.get("hits")
        if hits:
            return f"{len(hits)} hybrid hits; top: `{hits[0]['id']}`."
        if "graph_added" in d:
            return (f"Graph expansion from {len(d.get('graph_seeds', []))} seeds added {len(d['graph_added'])} "
                    f"elements and reached {len(d.get('advisories_reached', []))} advisories.")
        return ""
    if n == "graph_expand":
        return (f"Added {len(d.get('added', []))} elements (pool {d.get('pool', '?')}); "
                f"advisories used: {len(d.get('advisories_used', []))}.")
    if n == "sufficiency":
        return f"Sufficient: **{d.get('sufficient')}**" + (f". Next query: {d['next_query']}" if d.get("next_query") else ".")
    if n == "generate":
        return f"{len(d.get('context_ids', []))} context items, {len(d.get('images', []))} images attached."
    if n == "verify":
        return verifier_note([step])
    return ""
