"""The resumable `describe_figures` job: one dense VLM description per figure crop.

Item key: the crop file stem ("31B-p0181-pic-02"), which comes from the extractor and
does not change when structure rules are re-run. The prompt gives the VLM the caption,
the section, and the text printed inside the figure, and asks for a factual description
of what is visible. Results are written to data/parsed/figure_descriptions.jsonl;
`ElementStore` merges them into figure elements (`Element.description`) on load.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image

from mmrag.common import config
from mmrag.jobs.stage import Stage, StageContext

log = logging.getLogger(__name__)


def descriptions_path() -> Path:
    return config.path(config.load("parsing")["parsed_dir"]) / "figure_descriptions.jsonl"


class DescribeFiguresStage(Stage):
    name = "describe_figures"

    def __init__(self) -> None:
        self.cfg = config.load("parsing")["describe"]
        self._vlm: Any = None
        self._figs: dict[str, Any] = {}

    def fingerprint(self) -> dict[str, Any]:
        m = config.load("models")["vlm"]
        backend = m["backend"]
        return {
            "backend": backend,
            "model": m[backend].get("model") or m[backend].get("model_id"),
            "image_max_pixels": m["image_max_pixels"],
            "temperature": m["generation"]["temperature"],
            "prompt_version": self.cfg["prompt_version"],
            "system": self.cfg["system"],
            "prompt": self.cfg["prompt"],
            "max_new_tokens": self.cfg["max_new_tokens"],
        }

    def _load_figures(self) -> dict[str, Any]:
        if not self._figs:
            from mmrag.parsing.store import iter_elements

            for e in iter_elements():
                if e.type == "figure" and e.image_path:
                    self._figs[Path(e.image_path).stem] = e
        return self._figs

    def list_items(self) -> list[str]:
        return sorted(self._load_figures())

    def setup(self, ctx: StageContext) -> None:
        from mmrag.common import models

        self._vlm = models.vlm()
        t = time.time()  # warm-up: the first image request after a load is slow (DECISIONS D-010)
        self._vlm.generate("What colour is this square? One word.", images=[Image.new("RGB", (64, 64), "red")],
                           max_new_tokens=5)
        log.info("VLM warm-up took %.1fs", time.time() - t)

    def teardown(self) -> None:
        from mmrag.common import models

        models.unload("vlm")

    def build_prompt(self, el: Any) -> str:
        inner = (el.meta.get("inner_text") or "").strip()
        if len(inner) > 1200:
            inner = inner[:1200] + " …"
        return self.cfg["prompt"].format(
            caption=el.text or "(no caption)",
            section=" > ".join(el.section_path) or "(unknown)",
            inner_text=inner or "(none)",
        )

    def process(self, key: str) -> Any:
        el = self._load_figures()[key]
        img_path = config.path(config.load("parsing")["parsed_dir"]) / el.image_path
        with Image.open(img_path) as im:
            im.load()
            r = self._vlm.generate(self.build_prompt(el), images=[im], system=self.cfg["system"],
                                   max_new_tokens=int(self.cfg["max_new_tokens"]))
        text = r.text.strip()
        if not text:
            raise RuntimeError("empty description")
        return {"crop": Path(el.image_path).name, "description": text,
                "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "seconds": round(r.latency_s, 2), "model": self._vlm.name,
                "prompt_version": self.cfg["prompt_version"]}

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        path = descriptions_path()
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        n = 0
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            for _key, res in results:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                n += 1
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        log.info("Wrote %d figure descriptions to %s", n, path)


def make() -> DescribeFiguresStage:
    return DescribeFiguresStage()
