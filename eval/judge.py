"""LLM judge: correctness (vs the gold answer) and faithfulness (vs the excerpts the
generator was given), each 0/1/2, temperature 0. One resumable stage per eval run:

    python -m scripts.jobs run judge:A:dev      # needs results/raw/eval_A_dev.jsonl

Rule-based cases (no LLM call):
  - unanswerable question, system abstained:    correctness 2, faithfulness n/a
  - unanswerable question, system answered:     correctness 0, faithfulness judged
  - answerable question, system abstained:      correctness 0, faithfulness n/a
The judge is the same Qwen3-VL-8B model as the generator (same family): its scores may
favour the generator's style. This is reported with the results, and judge-human
agreement is measured on the REVIEW_ME sample (eval/judge_agreement.py).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Any

from mmrag.common import config
from mmrag.jobs.stage import Stage, StageContext

log = logging.getLogger(__name__)

PROMPT_VERSION = 1
SYSTEM = "You are a strict grader of answers about aircraft maintenance. You reply with JSON only."
RUBRIC = """Grade the SYSTEM ANSWER to the QUESTION.

CORRECTNESS, compared with the REFERENCE ANSWER:
2 = contains the key facts of the reference answer and nothing that contradicts it (extra correct detail is fine)
1 = partly correct: some key facts are missing or slightly wrong, but nothing major is contradicted
0 = wrong, contradicts the reference answer, or does not answer the question

FAITHFULNESS, compared only with the EVIDENCE EXCERPTS (not with the reference answer):
2 = every factual claim in the system answer is stated in the evidence excerpts
1 = mostly supported; one minor claim is not in the excerpts
0 = a key claim is not in the excerpts or contradicts them

QUESTION: {question}

REFERENCE ANSWER: {gold}

EVIDENCE EXCERPTS:
{evidence}

SYSTEM ANSWER: {answer}

Reply with JSON only: {{"correctness": 0|1|2, "faithfulness": 0|1|2, "rationale": "<one sentence>"}}"""


def parse_judgement(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in judge reply: {text[:200]!r}")
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        # The rationale may contain an unescaped quote (an inch mark: 3/8" tube). The scores come
        # first and are plain digits, so read them by pattern and keep the rest as the rationale.
        d = {}
        for k in ("correctness", "faithfulness"):
            km = re.search(rf'"{k}"\s*:\s*"?([0-9])', m.group(0))
            if not km:
                raise
            d[k] = km.group(1)
        rm = re.search(r'"rationale"\s*:\s*"(.*)"\s*\}\s*$', m.group(0), re.S)
        d["rationale"] = rm.group(1) if rm else ""
    out = {}
    for k in ("correctness", "faithfulness"):
        v = int(d[k])
        if v not in (0, 1, 2):
            raise ValueError(f"{k}={v} outside 0..2")
        out[k] = v
    out["rationale"] = str(d.get("rationale", ""))[:500]
    return out


class Judge:
    def __init__(self, vlm: Any | None = None, store: Any | None = None) -> None:
        self._vlm, self._store = vlm, store
        self.cfg = config.load("pipeline")

    @property
    def vlm(self) -> Any:
        if self._vlm is None:
            from mmrag.common import models

            self._vlm = models.vlm()
        return self._vlm

    @property
    def store(self) -> Any:
        if self._store is None:
            from mmrag.parsing.store import ElementStore

            self._store = ElementStore()
        return self._store

    def evidence(self, context_ids: list[str]) -> str:
        from mmrag.generation.prompt import ContextBuilder

        cb = ContextBuilder(self.store, self.cfg["context"])
        return "\n\n".join(f"{it.header}\n{it.text}" for it in (cb.item(i) for i in context_ids)) or "(none)"

    def score(self, q: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
        unans = q["type"] == "unanswerable"
        if r["abstained"]:
            return {"correctness": 2 if unans else 0, "faithfulness": None, "rationale": "abstained (rule)",
                    "method": "rule"}
        prompt = RUBRIC.format(question=q["question"], gold=q["gold_answer"], evidence=self.evidence(r["context_ids"]),
                               answer=r["answer"])
        last: Exception | None = None
        for _ in range(2):
            reply = self.vlm.generate(prompt, system=SYSTEM, max_new_tokens=200)
            try:
                j = parse_judgement(reply.text)
                break
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                last = exc
        else:
            raise RuntimeError(f"judge reply unparseable twice: {last}")
        if unans:
            j["correctness"], j["rationale"] = 0, "answered an unanswerable question (rule); " + j["rationale"]
        j["method"] = "llm"
        j["judge_prompt_tokens"], j["judge_completion_tokens"] = reply.prompt_tokens, reply.completion_tokens
        return j


class JudgeStage(Stage):
    max_attempts = 2

    def __init__(self, cfg_name: str, split: str) -> None:
        from eval.run_eval import load_qa, raw_path

        self.cfg_name, self.split = cfg_name, split
        self.src = raw_path("eval", cfg_name, split)
        self.qa = {q["id"]: q for q in load_qa(split)}
        self._rows: dict[str, Any] | None = None
        self.judge: Judge | None = None

    def rows(self) -> dict[str, Any]:
        if self._rows is None:
            if not self.src.exists():
                raise FileNotFoundError(f"{self.src} missing: run eval:{self.cfg_name}:{self.split} first")
            self._rows = {r["qid"]: r for r in map(json.loads, self.src.read_text(encoding="utf-8").splitlines()) if r}
        return self._rows

    def fingerprint(self) -> dict[str, Any]:
        import hashlib

        m = config.load("models")["vlm"]
        answers = hashlib.sha1(json.dumps(sorted((k, v["result"]["answer"]) for k, v in self.rows().items())).encode())
        return {"prompt_version": PROMPT_VERSION, "rubric": RUBRIC, "system": SYSTEM, "answers": answers.hexdigest()[:12],
                "vlm": m[m["backend"]].get("model") or m[m["backend"]].get("model_id")}

    def list_items(self) -> list[str]:
        return sorted(self.rows())

    def setup(self, ctx: StageContext) -> None:
        self.judge = Judge()

    def teardown(self) -> None:
        from mmrag.common import models

        models.unload_all()

    def process(self, key: str) -> Any:
        assert self.judge is not None
        return {"qid": key, "config": self.cfg_name, **self.judge.score(self.qa[key], self.rows()[key]["result"])}

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        from eval.run_eval import raw_path, write_jsonl

        rows = [r for _, r in results]
        write_jsonl(raw_path("judge", self.cfg_name, self.split), rows)
        log.info("Wrote %d judgements", len(rows))


def make(cfg_name: str, split: str = "dev") -> JudgeStage:
    return JudgeStage(cfg_name, split)
