"""Resumable evaluation stages: one item per question.

    python -m scripts.jobs run eval:A:dev       # config A on the dev split
    python -m scripts.jobs run eval:B:test      # config B on the test split

Each item stores the full AnswerResult (with trace) and the per-question metrics
(eval/metrics.py). When all items are done, the stage writes
results/raw/eval_<config>_<split>.jsonl; `python -m eval.report` aggregates them.
The fingerprint covers every config file that changes answers and the questions of the
split, so changing a prompt or a retrieval setting asks for --rebuild.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mmrag.common import config
from mmrag.jobs.stage import Stage, StageContext

log = logging.getLogger(__name__)


def load_qa(split: str) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in config.path("eval/qa.jsonl").read_text(encoding="utf-8").splitlines() if x]
    return [r for r in rows if split == "all" or r["split"] == split]


def raw_path(kind: str, cfg: str, split: str) -> Path:
    return config.path("results/raw") / f"{kind}_{cfg}_{split}.jsonl"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class EvalStage(Stage):
    max_attempts = 2

    def __init__(self, cfg_name: str, split: str) -> None:
        if cfg_name not in ("A", "B", "C", "D"):
            raise ValueError(f"unknown config {cfg_name}")
        if split not in ("dev", "test", "all"):
            raise ValueError(f"unknown split {split}")
        self.cfg_name, self.split = cfg_name, split
        self.qa = {q["id"]: q for q in load_qa(split)}
        self.pipe: Any = None

    def fingerprint(self) -> dict[str, Any]:
        qs = hashlib.sha1(json.dumps([[q["id"], q["question"]] for q in self.qa.values()]).encode()).hexdigest()[:12]
        names = ("pipeline", "retrieval", "graph") + (("agent", "verify") if self.cfg_name in ("C", "D") else ())
        files = {n: config.load(n) for n in names}
        m = config.load("models")
        return {"config": self.cfg_name, "questions": qs, **files,
                "vlm": {k: m["vlm"][k] for k in ("backend", "image_max_pixels", "generation")},
                "vlm_model": m["vlm"][m["vlm"]["backend"]].get("model") or m["vlm"][m["vlm"]["backend"]].get("model_id"),
                "embedders": {k: m[k]["model_id"] for k in ("text_embedder", "image_embedder", "reranker")}}

    def list_items(self) -> list[str]:
        return sorted(self.qa)

    def setup(self, ctx: StageContext) -> None:
        from mmrag.pipeline import Pipeline

        self.pipe = Pipeline()
        self.pipe.answer("Warm-up: what is a torque wrench?", "A")  # loads every model once

    def teardown(self) -> None:
        from mmrag.common import models

        models.unload_all()

    def process(self, key: str) -> Any:
        from eval.metrics import question_metrics

        q = self.qa[key]
        r = self.pipe.answer(q["question"], self.cfg_name).model_dump()
        m = question_metrics(q, r, lambda wid: self.pipe.store.get(wid).text)
        return {"qid": key, "type": q["type"], "config": self.cfg_name, "result": r, "metrics": m}

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        rows = [res for _, res in results]
        path = raw_path("eval", self.cfg_name, self.split)
        write_jsonl(path, rows)
        log.info("Wrote %d answers to %s", len(rows), path)


def make(cfg_name: str, split: str = "dev") -> EvalStage:
    return EvalStage(cfg_name, split)
