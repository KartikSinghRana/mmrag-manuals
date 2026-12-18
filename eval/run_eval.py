"""Resumable evaluation stages: one item per question.

    python -m scripts.jobs run eval:A:dev       # config A on the dev split
    python -m scripts.jobs run eval:B:test      # config B on the test split
    python -m scripts.jobs run eval:C-noverify:test   # post-hoc ablation: agent with the verifier off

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
        base, _, variant = cfg_name.partition("-")
        if base not in ("A", "B", "C", "D") or variant not in ("", "noverify") or (variant and base in ("A", "B")):
            raise ValueError(f"unknown config {cfg_name} (A-D, or C-noverify / D-noverify)")
        self.base, self.variant = base, variant
        self.verify = False if variant == "noverify" else None
        if split not in ("dev", "test", "all"):
            raise ValueError(f"unknown split {split}")
        self.cfg_name, self.split = cfg_name, split
        self.qa = {q["id"]: q for q in load_qa(split)}
        self.pipe: Any = None

    def fingerprint(self) -> dict[str, Any]:
        qs = hashlib.sha1(json.dumps([[q["id"], q["question"]] for q in self.qa.values()]).encode()).hexdigest()[:12]
        names = ("pipeline", "retrieval", "graph") + (("agent", "verify") if self.base in ("C", "D") else ())
        files = {n: config.load(n) for n in names}
        m = config.load("models")
        extra = {"variant": self.variant} if self.variant else {}
        return {"config": self.base, **extra, "questions": qs, **files,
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
        r = self.pipe.answer(q["question"], self.base, self.verify).model_dump()
        m = question_metrics(q, r, lambda wid: self.pipe.store.get(wid).text)
        return {"qid": key, "type": q["type"], "config": self.cfg_name, "result": r, "metrics": m}

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        """Metrics are recomputed here from the stored answers, so re-running a finished stage
        re-scores it with the current eval/metrics.py without generating anything again."""
        from eval.metrics import question_metrics
        from mmrag.parsing.store import ElementStore

        store = ElementStore()
        rows = []
        for _, res in results:
            q = self.qa[res["qid"]]
            rows.append({**res, "metrics": question_metrics(q, res["result"], lambda wid: store.get(wid).text)})
        path = raw_path("eval", self.cfg_name, self.split)
        write_jsonl(path, rows)
        log.info("Wrote %d answers to %s", len(rows), path)


def make(cfg_name: str, split: str = "dev") -> EvalStage:
    return EvalStage(cfg_name, split)
