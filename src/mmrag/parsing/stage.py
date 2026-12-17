"""The resumable `parse` job: Docling over the selected pages, in page chunks.

Item key: "<doc_id>:<start>-<end>" (1-based, inclusive, zero-padded). Chunks sit
on a fixed global grid (pages 1-10, 11-20, ... for chunk_pages=10) intersected
with the selection, so widening or narrowing the selection only adds or drops
chunks: parsed chunks are kept. The selection is therefore not part of the
fingerprint; the Docling settings and extractor version are.

Each item result is the list of raw items for those pages; figure/table crops
go to data/parsed/crops/ under deterministic names (a re-run overwrites them).
`assemble` builds the typed element store (mmrag.parsing.store).
"""

from __future__ import annotations

import importlib.metadata as md
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mmrag.common import config
from mmrag.jobs.stage import Stage, StageContext

log = logging.getLogger(__name__)

EXTRACTOR_VERSION = 2  # bump when docling_parse.py output changes


def selection() -> dict[str, list[tuple[int, int]]]:
    sel = config.load("data").get("selection") or {}
    out: dict[str, list[tuple[int, int]]] = {}
    for doc_id, spec in sel.items():
        ranges = spec["ranges"] if isinstance(spec, dict) else spec
        out[str(doc_id)] = [(int(r[0]), int(r[1])) for r in ranges]
    return out


def pdf_path(doc_id: str) -> Path:
    cfg = config.load("data")
    for d in cfg["documents"]:
        if d["doc_id"] == doc_id:
            return config.path(cfg["raw_dir"]) / d["filename"]
    raise KeyError(f"Unknown doc_id {doc_id!r} in configs/data.yaml")


def chunk_keys(sel: dict[str, list[tuple[int, int]]], chunk: int) -> list[str]:
    keys: list[str] = []
    for doc_id, ranges in sel.items():
        pages = sorted({p for s, e in ranges for p in range(s, e + 1)})
        by_cell: dict[int, list[int]] = {}
        for p in pages:
            by_cell.setdefault((p - 1) // chunk, []).append(p)
        for cell in sorted(by_cell):
            ps = by_cell[cell]
            # split a grid cell if the selection has a gap inside it
            run = [ps[0]]
            for p in ps[1:] + [None]:  # type: ignore[list-item]
                if p is not None and p == run[-1] + 1:
                    run.append(p)
                    continue
                keys.append(f"{doc_id}:{run[0]:04d}-{run[-1]:04d}")
                if p is not None:
                    run = [p]
    return sorted(keys)


def parse_key(key: str) -> tuple[str, int, int]:
    doc_id, rng = key.split(":")
    s, e = rng.split("-")
    return doc_id, int(s), int(e)


def crops_dir() -> Path:
    return config.path(config.load("parsing")["parsed_dir"]) / "crops"


class ParseStage(Stage):
    name = "parse"
    max_attempts = 2

    def __init__(self) -> None:
        self.cfg = config.load("parsing")

    def fingerprint(self) -> dict[str, Any]:
        return {
            "docling": self.cfg["docling"],
            "chunk_pages": self.cfg["chunk_pages"],
            "extractor_version": EXTRACTOR_VERSION,
            "docling_version": md.version("docling"),
        }

    def list_items(self) -> list[str]:
        sel = selection()
        if not sel:
            raise RuntimeError("configs/data.yaml has an empty 'selection': choose pages first (Phase 1).")
        return chunk_keys(sel, int(self.cfg["chunk_pages"]))

    def setup(self, ctx: StageContext) -> None:
        from mmrag.parsing.docling_parse import converter

        for name in ("docling", "docling_core", "docling_ibm_models", "transformers"):
            logging.getLogger(name).setLevel(logging.WARNING)  # keep job logs readable
        t = time.time()
        converter()  # build pipeline (models load on first convert)
        log.info("Docling converter ready in %.1fs", time.time() - t)

    def teardown(self) -> None:
        from mmrag.parsing import docling_parse

        docling_parse.converter.cache_clear()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def process(self, key: str) -> Any:
        from mmrag.parsing.docling_parse import parse_range

        doc_id, s, e = parse_key(key)
        t = time.time()
        items, pages = parse_range(pdf_path(doc_id), doc_id, s, e, crops_dir())
        pages_seen = sorted({it["page"] for it in items})
        missing = [p for p in range(s, e + 1) if p not in pages_seen]
        return {"key": key, "doc_id": doc_id, "start": s, "end": e, "items": items,
                "pages": {str(p): v for p, v in pages.items()},
                "pages_without_items": missing, "seconds": round(time.time() - t, 2)}

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        from mmrag.parsing.store import build_store

        build_store(results)


def make() -> ParseStage:
    return ParseStage()
