"""Collect failure cases with condensed traces, as raw material for results/failure_analysis.md.

    python -m eval.failures --split test

A case fails a config when any of these holds: an answerable question was abstained on, an
unanswerable one was answered, no gold evidence in the top 10, not all evidence groups in the top 10,
gold figure not cited, numeric EM 0, a required advisory missing, judge correctness < 2,
or judge faithfulness < 2.
Writes results/failures_<split>.md (readable) and results/failures_<split>.json (everything).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any

from mmrag.common import config
from mmrag.common.env import setup


def flags(m: dict[str, Any], j: dict[str, Any] | None) -> list[str]:
    out = []
    if m["unanswerable"] and not m["abstained"]:
        out.append("answered an unanswerable question")
    if not m["unanswerable"] and m["abstained"]:
        out.append("abstained on an answerable question")
    for key, label in [("recall@10", "no gold evidence in top 10"), ("figure_acc", "gold figure not cited"),
                       ("numeric_em", "numeric value missing")]:
        if m.get(key) == 0:
            out.append(label)
    if m.get("all@10") is not None and m["all@10"] < 1 and m.get("recall@10") != 0:
        out.append("some evidence groups missing from top 10")
    if m.get("warning_recall") is not None and m["warning_recall"] < 1:
        out.append(f"advisory recall {m['warning_recall']:.2f}")
    if j:
        if j.get("correctness") is not None and j["correctness"] < 2:
            out.append(f"judge correctness {j['correctness']}/2")
        if j.get("faithfulness") is not None and j["faithfulness"] < 2:
            out.append(f"judge faithfulness {j['faithfulness']}/2")
    return out


def trace_line(step: dict[str, Any]) -> str:
    n, d = step["node"], step["detail"]
    if n == "analyze":
        return f"analyze: kind={d.get('kind')} safety={d.get('safety_relevant')} sub={d.get('sub_queries')}"
    if n == "route":
        tools = Counter(c[0] if isinstance(c, (list, tuple)) else str(c.get("tool", c)) for c in d.get("calls", []))
        return "route: " + ", ".join(f"{t} x{k}" for t, k in tools.items())
    if n == "retrieve":
        if "hits" in d:
            return "retrieve: " + ", ".join(h["id"] for h in d["hits"][:8])
        queries = list(dict.fromkeys(c["query"][:80] for c in d.get("calls", [])))
        line = f"retrieve: {len(d.get('calls', []))} tool calls; queries={queries}"
        if "graph_added" in d:
            line += f"; graph_added={d['graph_added']}; advisories_reached={d.get('advisories_reached')}"
        return line
    if n == "graph_expand":
        return f"graph_expand: added={len(d.get('added', []))} advisories_used={d.get('advisories_used')}"
    if n == "sufficiency":
        return f"sufficiency: {d.get('sufficient')} next={d.get('next_query')!r}"
    if n == "generate":
        return f"generate: ctx={len(d.get('context_ids', []))} images={d.get('images')}"
    if n == "verify":
        r0 = d.get("rounds", [{}])[0]
        return (f"verify: first_pass={r0.get('passed')} repairs={d.get('repairs')} "
                f"forced_abstain={d.get('abstained_by_verifier')} appended={d.get('advisories_appended')} "
                f"feedback={r0.get('feedback', '')[:200]!r}")
    return f"{n}: {json.dumps(d)[:200]}"


def main(argv: list[str] | None = None) -> int:
    setup()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    a = ap.parse_args(argv)
    qa = {r["id"]: r for r in map(json.loads, open(config.path("eval/qa.jsonl"), encoding="utf-8"))}
    raw = config.path("results/raw")
    cases: dict[str, dict[str, Any]] = {}
    for cfg in "ABCD":
        ev = raw / f"eval_{cfg}_{a.split}.jsonl"
        if not ev.exists():
            continue
        judge = {}
        jf = raw / f"judge_{cfg}_{a.split}.jsonl"
        if jf.exists():
            judge = {r["qid"]: r for r in map(json.loads, open(jf, encoding="utf-8"))}
        for r in map(json.loads, open(ev, encoding="utf-8")):
            f = flags(r["metrics"], judge.get(r["qid"]))
            if not f:
                continue
            q = qa[r["qid"]]
            c = cases.setdefault(r["qid"], {"qid": r["qid"], "type": q["type"], "question": q["question"],
                                            "gold_answer": q["gold_answer"], "gold_evidence_ids": q["gold_evidence_ids"],
                                            "required_warning_ids": q.get("required_warning_ids", []),
                                            "gold_figure_ids": q.get("gold_figure_ids", []), "configs": {}})
            res = r["result"]
            c["configs"][cfg] = {
                "flags": f, "answer": res["answer"], "cited": [x["element_id"] for x in res["citations"]],
                "context_ids": res["context_ids"],
                "gold_in_context": [i for i in res["context_ids"] if i in set(q["gold_evidence_ids"])],
                "judge": judge.get(r["qid"], {}).get("rationale"), "trace": [trace_line(s) for s in res["trace"]],
            }
    order = sorted(cases.values(), key=lambda c: (-len(c["configs"]), c["qid"]))
    out_json = config.path(f"results/failures_{a.split}.json")
    out_json.write_text(json.dumps(order, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Failure cases ({a.split} split)", "",
             f"Generated by `python -m eval.failures --split {a.split}` from results/raw/. "
             f"{len(order)} questions fail at least one check in at least one config; sorted by how many configs fail.", ""]
    for c in order:
        lines += [f"## {c['qid']} ({c['type']}): fails in {', '.join(sorted(c['configs']))}", "",
                  f"**Q:** {c['question']}", "", f"**Gold:** {c['gold_answer']}", "",
                  f"Gold evidence: {', '.join(c['gold_evidence_ids']) or '-'}; required advisories: "
                  f"{', '.join(c['required_warning_ids']) or '-'}; gold figures: {', '.join(c['gold_figure_ids']) or '-'}", ""]
        for cfg, d in sorted(c["configs"].items()):
            lines += [f"**{cfg}**: {'; '.join(d['flags'])}", "", "```text", d["answer"][:900], "```",
                      f"Cited: {', '.join(d['cited']) or '-'}  ", f"Gold in context: {', '.join(d['gold_in_context']) or 'none'}  "]
            if d["judge"]:
                lines.append(f"Judge: {d['judge']}  ")
            lines += ["Trace:", "", *[f"- {t}" for t in d["trace"]], ""]
    config.path(f"results/failures_{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(order)} failing questions -> results/failures_{a.split}.md / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
