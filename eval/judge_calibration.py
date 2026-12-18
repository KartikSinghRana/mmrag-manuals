"""Judge calibration file: the LLM judge's scores on the 25 REVIEW_ME questions, with empty
columns for a human's scores.

    python -m eval.judge_calibration              # config D answers (falls back to B)
    python -m eval.judge_calibration --config B

Reads the answers from results/raw/eval_<config>_{dev,test}.jsonl (the 25 sampled questions
span both splits) and the judge scores from judge_<config>_{dev,test}.jsonl; questions that
have no judge score yet are judged here. Writes eval/judge_calibration.jsonl, one row per
question:
  qid, config, type, question, gold_answer, answer, answer_hash, cited_evidence,
  judge_correctness, judge_faithfulness, judge_rationale,
  human_correctness (null), human_faithfulness (null), human_notes ("")
Fill in human_correctness / human_faithfulness (0, 1 or 2; faithfulness null for an
abstention) using the same rubric (eval/judge.py, RUBRIC), then run
`python -m eval.judge_agreement`. Re-running this script keeps every human score whose
(qid, config, answer_hash) is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any

from mmrag.common.env import setup


def _rows(path: Any) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {r["qid"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common import config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="D by default; B if D has no answers")
    a = ap.parse_args(argv)
    raw = config.path("results/raw")
    ids = json.loads(config.path("eval/review_sample.json").read_text(encoding="utf-8"))["ids"]
    qa = {r["id"]: r for r in map(json.loads, config.path("eval/qa.jsonl").read_text(encoding="utf-8").splitlines()) if r}

    def answers(cfg: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for split in ("dev", "test"):
            out.update(_rows(raw / f"eval_{cfg}_{split}.jsonl"))
        return out

    cfg = a.config or ("D" if all(i in answers("D") for i in ids) else "B")
    ans = answers(cfg)
    missing = [i for i in ids if i not in ans]
    if missing:
        raise SystemExit(f"No config {cfg} answers for {missing}. Run eval:{cfg}:dev and eval:{cfg}:test first.")
    judged: dict[str, dict[str, Any]] = {}
    for split in ("dev", "test"):
        judged.update(_rows(raw / f"judge_{cfg}_{split}.jsonl"))

    out_path = config.path("eval/judge_calibration.jsonl")
    old = {(r["qid"], r["config"], r["answer_hash"]): r for r in _rows(out_path).values()} if out_path.exists() else {}
    from mmrag.parsing.store import ElementStore

    store = ElementStore()
    judge = None
    rows = []
    for qid in ids:
        q, res = qa[qid], ans[qid]["result"]
        h = hashlib.sha1(res["answer"].encode("utf-8")).hexdigest()[:12]
        j = judged.get(qid)
        if j is None:
            from eval.judge import Judge

            judge = judge or Judge()
            j = judge.score(q, res)
        cited = []
        for c in res["citations"]:
            e = store.get(c["element_id"])
            ev = {"id": e.id, "page": f"{e.doc_id} p{e.page}", "text": " ".join(e.text.split())[:600]}
            if e.meta.get("inner_text"):  # labels printed inside a figure (often where the values are)
                ev["figure_labels"] = " ".join(e.meta["inner_text"].split())[:400]
            if e.image_path:
                ev["image"] = f"{config.load('parsing')['parsed_dir']}/{e.image_path}"
            cited.append(ev)
        prev = old.get((qid, cfg, h), {})
        rows.append({
            "qid": qid, "config": cfg, "type": q["type"], "question": q["question"], "gold_answer": q["gold_answer"],
            "answer": res["answer"], "answer_hash": h, "cited_evidence": cited,
            "judge_correctness": j["correctness"], "judge_faithfulness": j["faithfulness"],
            "judge_rationale": j.get("rationale", ""),
            "human_correctness": prev.get("human_correctness"), "human_faithfulness": prev.get("human_faithfulness"),
            "human_notes": prev.get("human_notes", ""),
        })
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    kept = sum(1 for r in rows if r["human_correctness"] is not None)
    print(f"wrote {out_path}: {len(rows)} rows for config {cfg}; {kept} human scores kept")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
