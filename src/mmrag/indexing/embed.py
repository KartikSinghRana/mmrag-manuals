"""Resumable embedding stages and the index files they assemble.

  python -m scripts.jobs run embed_text     # bge-m3 over all retrieval units -> dense + BM25 index
  python -m scripts.jobs run embed_images   # SigLIP over all figure crops    -> image index

embed_text keys are content hashes of the unit text (`Unit.key`): when a figure
description arrives or a parse rule changes a text, only that text is embedded again.
Each vector is its own checkpoint file, while the GPU still encodes a batch at a time
(DECISIONS D-008). Re-running a finished stage only re-assembles the index files.

Index layout (configs/retrieval.yaml index_dir):
  units.jsonl          id, type, key, text of every unit (BM25 and reranker text)
  text_dense/          vectors.npy + ids.json   (FAISS IndexFlatIP is built on load)
  bm25/                bm25s files + ids.json
  figure_image/        vectors.npy + ids.json   (ids are figure element ids)
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from mmrag.common import config
from mmrag.jobs.stage import Stage, StageContext

log = logging.getLogger(__name__)


def index_dir() -> Path:
    return config.path(config.load("retrieval")["index_dir"])


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class EmbedTextStage(Stage):
    name = "embed_text"
    item_format = "npy"

    def __init__(self) -> None:
        self.cfg = config.load("models")["text_embedder"]
        self.batch_size = int(self.cfg.get("batch_size", 32))
        self._units: list[Any] | None = None
        self._text_by_key: dict[str, str] = {}

    def fingerprint(self) -> dict[str, Any]:
        return {k: self.cfg.get(k) for k in ("model_id", "dtype", "max_length", "normalize")}

    def units(self) -> list[Any]:
        if self._units is None:
            from mmrag.indexing.units import build_units
            from mmrag.parsing.store import ElementStore

            store = ElementStore()
            log.info("Element store: %d elements, %d figure descriptions merged", len(store), store.n_descriptions)
            self._units = build_units(store)
            self._text_by_key = {u.key: u.text for u in self._units}
        return self._units

    def list_items(self) -> list[str]:
        self.units()
        return sorted(self._text_by_key)

    def teardown(self) -> None:
        from mmrag.common import models

        models.unload("text_embedder")

    def process_batch(self, keys: list[str]) -> list[Any]:
        from mmrag.indexing.encoders import encode_texts

        vecs = encode_texts([self._text_by_key[k] for k in keys], batch_size=self.batch_size)
        return [v for v in vecs]

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        from mmrag.indexing.bm25 import BM25Index
        from mmrag.indexing.vector_index import VectorIndex

        by_key = dict(results)
        units = self.units()
        out = index_dir()
        _write_jsonl(out / "units.jsonl", [{"id": u.id, "type": u.type, "key": u.key, "text": u.text} for u in units])
        mat = np.stack([by_key[u.key] for u in units]).astype(np.float32)
        VectorIndex([u.id for u in units], mat).save(out / "text_dense")
        BM25Index.build([u.id for u in units], [u.text for u in units]).save(out / "bm25")
        log.info("Text index: %d units, dim %d, written to %s", len(units), mat.shape[1], out)


class EmbedImagesStage(Stage):
    name = "embed_images"
    item_format = "npy"

    def __init__(self) -> None:
        self.cfg = config.load("models")["image_embedder"]
        self.batch_size = int(self.cfg.get("batch_size", 16))
        self._figs: dict[str, Any] = {}

    def fingerprint(self) -> dict[str, Any]:
        return {k: self.cfg.get(k) for k in ("model_id", "dtype")}

    def figures(self) -> dict[str, Any]:
        if not self._figs:
            from mmrag.parsing.store import iter_elements

            for e in iter_elements():
                if e.type == "figure" and e.image_path:
                    self._figs[Path(e.image_path).stem] = e
        return self._figs

    def list_items(self) -> list[str]:
        return sorted(self.figures())

    def teardown(self) -> None:
        from mmrag.common import models

        models.unload("image_embedder")

    def process_batch(self, keys: list[str]) -> list[Any]:
        from PIL import Image

        from mmrag.indexing.encoders import encode_images

        root = config.path(config.load("parsing")["parsed_dir"])
        images = []
        for k in keys:
            with Image.open(root / self.figures()[k].image_path) as im:
                im.load()
                images.append(im.convert("RGB"))
        return [v for v in encode_images(images)]

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        from mmrag.indexing.vector_index import VectorIndex

        figs = self.figures()
        ids, vecs = [], []
        for key, vec in results:
            ids.append(figs[key].id)
            vecs.append(vec)
        VectorIndex(ids, np.stack(vecs).astype(np.float32)).save(index_dir() / "figure_image")
        log.info("Image index: %d figures written to %s", len(ids), index_dir() / "figure_image")


def make_text() -> EmbedTextStage:
    return EmbedTextStage()


def make_images() -> EmbedImagesStage:
    return EmbedImagesStage()
