"""The one prompt template every config uses, and the context budget.

Each excerpt is shown as

    [E:<element id>] <handbook>, page <printed page>, <section> (<kind>)
    <text>

Advisories go into their own block after the excerpts, in every config, so that the
only difference between configs is which elements are in the context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mmrag.common import config

KIND = {"paragraph": "text", "procedure_step": "procedure step", "warning": "advisory", "table": "table",
        "table_row": "table row", "figure": "figure"}


@dataclass
class ContextItem:
    id: str
    type: str
    text: str  # what the generator reads
    header: str
    image_path: str | None = None  # absolute path of the crop, for figures


@dataclass
class Context:
    items: list[ContextItem] = field(default_factory=list)  # ranked content
    advisories: list[ContextItem] = field(default_factory=list)
    images: list[str] = field(default_factory=list)  # ids of figures whose crops are attached

    @property
    def ids(self) -> list[str]:
        return [i.id for i in self.items] + [a.id for a in self.advisories]

    @property
    def chars(self) -> int:
        return sum(len(i.text) for i in self.items + self.advisories)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


class ContextBuilder:
    """Turns element ids into prompt excerpts within the budget in configs/pipeline.yaml."""

    def __init__(self, store: Any, cfg: dict[str, Any] | None = None) -> None:
        from mmrag.indexing.units import handbook_names

        self.store = store
        self.cfg = cfg or config.load("pipeline")["context"]
        self.names = handbook_names()
        self.crops = config.path(config.load("parsing")["parsed_dir"])

    def item(self, eid: str) -> ContextItem:
        e = self.store.get(eid)
        printed = e.meta.get("printed_page", str(e.page))
        sec = " > ".join(e.section_path[-2:]) if e.section_path else ""
        header = f"[E:{e.id}] {self.names.get(e.doc_id, e.doc_id)}, page {printed}, {sec} ({KIND.get(e.type, e.type)})"
        if e.type == "figure":
            parts = [e.text or (e.figure_label or "Figure (no caption)")]
            if e.meta.get("inner_text"):
                parts.append("Labels printed in the figure: " + " ".join(e.meta["inner_text"].split()))
            if e.description and self.cfg.get("include_figure_descriptions", True):
                parts.append("Machine-written description of the figure (may contain errors): " + e.description)
            text = "\n".join(parts)
        else:
            text = e.text
        img = str(self.crops / e.image_path) if (e.type == "figure" and e.image_path) else None
        return ContextItem(e.id, e.type, _clip(text, int(self.cfg["item_max_chars"])), header, img)

    def build(self, ranked_ids: list[str], advisory_ids: list[str] | None = None,
              max_items: int | None = None) -> Context:
        """`ranked_ids`: content in rank order (advisories among them go to the advisory
        block). `advisory_ids`: extra advisories that must be included (graph)."""
        max_items = int(max_items or self.cfg["max_items"])
        budget = int(self.cfg["max_chars"])
        ctx = Context()
        seen: set[str] = set()
        must = [self.item(a) for a in (advisory_ids or []) if a not in seen]
        reserved = sum(len(a.text) for a in must)
        used = 0
        for eid in ranked_ids:
            if eid in seen or len(ctx.items) + len(ctx.advisories) >= max_items:
                continue
            it = self.item(eid)
            if used + len(it.text) + reserved > budget and (ctx.items or ctx.advisories):
                break
            seen.add(eid)
            used += len(it.text)
            (ctx.advisories if it.type == "warning" else ctx.items).append(it)
        for a in must:
            if a.id not in seen:
                seen.add(a.id)
                ctx.advisories.append(a)
        n_img = int(self.cfg.get("max_images", 0))
        ctx.images = [i.id for i in ctx.items if i.image_path][:n_img]
        return ctx


def render(question: str, ctx: Context) -> str:
    img_no = {fid: n for n, fid in enumerate(ctx.images, start=1)}

    def block(i: ContextItem) -> str:
        head = i.header + (f" [shown as image {img_no[i.id]}]" if i.id in img_no else "")
        return f"{head}\n{i.text}"

    excerpts = "\n\n".join(block(i) for i in ctx.items) or "(none)"
    adv = "\n\n".join(block(a) for a in ctx.advisories) or "(none)"
    return (f"Manual excerpts:\n\n{excerpts}\n\nSafety advisories from the same manuals:\n\n{adv}\n\n"
            f"Question: {question}\n\nAnswer with citations, then the Advisories section:")
