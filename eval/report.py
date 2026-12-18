"""Aggregate eval (+ judge) results into tables with bootstrap 95% CIs.

    python -m eval.report                 # every split that has results
    python -m eval.report --split test

Reads results/raw/eval_<config>_<split>.jsonl and, if present, judge_<config>_<split>.jsonl.
Writes results/results.csv (one row per split x config x metric) and results/results_table.md.
Judge scores are rescaled to 0..1 (score / 2); correct_rate = share of answers the judge
scored 2. Every number here comes from those files.
"""

from __future__ import annotations

import argparse
import csv
import json
from typing import Any

from mmrag.common.env import setup

CONFIGS = ["A", "B", "C", "D"]
NAMES = {"A": "A standard RAG", "B": "B graph RAG", "C": "C agent", "D": "D agent + graph",
         "C-noverify": "C, verifier off", "D-noverify": "D, verifier off"}
# Post-hoc ablation (run after the main results were fixed; not used to change any setting):
# the agent configs with the verifier switched off, compared with the same configs verifier on.
ABLATION = [("C", "C-noverify"), ("D", "D-noverify")]
# Paired comparisons for the ablation: the verifier's effect, then the agent without verifier against single-pass RAG.
ABL_PAIRS = [("C-noverify", "C"), ("D-noverify", "D"), ("C-noverify", "A"), ("D-noverify", "B")]
ABL_SHOW = ["numeric_em", "figure_acc", "warning_recall", "judge_correctness", "correct_rate", "judge_faithfulness",
            "abstention_precision", "abstention_recall", "latency_p50", "llm_calls"]
SHOW = [("recall@5", "Recall@5"), ("recall@10", "Recall@10"), ("all@10", "All evidence@10"),
        ("figure_acc", "Figure accuracy"), ("numeric_em", "Numeric EM"), ("warning_recall", "Warning recall"),
        ("judge_correctness", "Judge correctness (0-1)"), ("correct_rate", "Judge: fully correct"),
        ("judge_faithfulness", "Judge faithfulness (0-1)"), ("abstention_precision", "Abstention precision"),
        ("abstention_recall", "Abstention recall"), ("latency_p50", "Latency p50 (s)"),
        ("latency_p95", "Latency p95 (s)"), ("llm_calls", "LLM calls / question"),
        ("prompt_tokens", "Prompt tokens / question"), ("completion_tokens", "Completion tokens / question"),
        ("context_items", "Context items"), ("advisories_cited", "Advisories cited / answer")]
DIFFS = [("B", "A"), ("D", "C"), ("C", "A"), ("D", "B")]
DIFF_METRICS = ["recall@10", "all@10", "figure_acc", "numeric_em", "warning_recall", "judge_correctness",
                "judge_faithfulness"]


def load(cfg: str, split: str) -> dict[str, dict[str, Any]] | None:
    from mmrag.common import config

    p = config.path("results/raw") / f"eval_{cfg}_{split}.jsonl"
    if not p.exists():
        return None
    rows = {r["qid"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}
    jp = config.path("results/raw") / f"judge_{cfg}_{split}.jsonl"
    if jp.exists():
        for j in map(json.loads, jp.read_text(encoding="utf-8").splitlines()):
            if j and j["qid"] in rows:
                m = rows[j["qid"]]["metrics"]
                m["judge_correctness"] = j["correctness"] / 2
                m["correct_rate"] = float(j["correctness"] == 2)
                m["judge_faithfulness"] = None if j["faithfulness"] is None else j["faithfulness"] / 2
    return rows


def verifier_effect(on: dict[str, dict[str, Any]], off: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Per-question comparison of a config with its verifier-off variant (same questions, same retrieval)."""
    t = dict.fromkeys(("better", "worse", "same", "false_abstain", "true_abstain", "ctx_differs", "untouched",
                       "untouched_identical"), 0)
    for q in on.keys() & off.keys():
        m_on, m_off = on[q]["metrics"], off[q]["metrics"]
        a, b = m_on.get("judge_correctness"), m_off.get("judge_correctness")
        if a is not None and b is not None:
            t["better" if a > b else "worse" if a < b else "same"] += 1
        if m_on["abstained"] and not m_off["abstained"]:
            t["true_abstain" if m_on["unanswerable"] else "false_abstain"] += 1
        # The agent's LLM-written sub-queries are not reproducible run to run, so a rerun can see other context.
        r_on, r_off = on[q]["result"], off[q]["result"]
        t["ctx_differs"] += r_on["context_ids"] != r_off["context_ids"]
        v = next((st["detail"] for st in r_on["trace"] if st.get("node") == "verify"), None)
        if r_on["context_ids"] == r_off["context_ids"] and v and v["rounds"][0]["passed"] and not v["advisories_appended"]:
            t["untouched"] += 1  # same context, verifier passed the first answer and added nothing
            t["untouched_identical"] += r_on["answer"].strip() == r_off["answer"].strip()
    return t


def fmt(v: Any, ci: tuple[float, float] | None, key: str) -> str:
    if v is None:
        return "–"
    if key.startswith(("latency", "llm_calls", "prompt_tokens", "completion_tokens", "context_items", "advisories")):
        s = f"{v:.0f}" if "tokens" in key else f"{v:.2f}"
        return s if ci is None else f"{s} [{ci[0]:.0f}–{ci[1]:.0f}]" if "tokens" in key else f"{s} [{ci[0]:.2f}–{ci[1]:.2f}]"
    return f"{v:.3f}" if ci is None else f"{v:.3f} [{ci[0]:.2f}–{ci[1]:.2f}]"


def main(argv: list[str] | None = None) -> int:
    setup()
    from eval.metrics import aggregate, bootstrap, paired_diff
    from mmrag.common import config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test", "all"])
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    splits = [a.split] if a.split else ["test", "dev"]

    csv_rows: list[dict[str, Any]] = []
    L = ["# Results", "", "Generated by `python -m eval.report` from `results/raw/eval_*.jsonl` and `judge_*.jsonl`.",
         f"Means with bootstrap 95% CIs ({a.n_boot} resamples over questions, seed 20261218). "
         "Retrieval and answer metrics are over answerable questions that have the gold field; "
         "abstention precision/recall over all questions (unanswerable = positive class).",
         "The LLM judge is Qwen3-VL-8B, the same model family as the generator, so judge scores may be biased "
         "toward its own style; see `results/judge_agreement.md` for agreement with a human.", ""]
    for split in splits:
        data = {c: load(c, split) for c in CONFIGS}
        data = {c: d for c, d in data.items() if d}
        if not data:
            continue
        agg, ci = {}, {}
        for c, rows in data.items():
            ms = [r["metrics"] for r in rows.values()]
            agg[c], ci[c] = aggregate(ms), bootstrap(ms, n=a.n_boot)
            for key, _ in SHOW:
                lo, hi = ci[c].get(key, (None, None))
                csv_rows.append({"split": split, "config": c, "metric": key, "mean": agg[c].get(key),
                                 "ci_low": lo, "ci_high": hi, "n": agg[c].get(f"{key}_n", agg[c]["n"])})
        cs = list(data)
        L += [f"## {split} split ({agg[cs[0]]['n']} questions)", "",
              "| Metric | " + " | ".join(NAMES[c] for c in cs) + " |", "|---|" + "---|" * len(cs)]
        for key, label in SHOW:
            n = agg[cs[0]].get(f"{key}_n")
            L.append(f"| {label}{f' (n={n})' if n else ''} | " + " | ".join(fmt(agg[c].get(key), ci[c].get(key), key) for c in cs) + " |")
        types = sorted({r["type"] for r in data[cs[0]].values()})
        L += ["", "By question type (judge correctness 0–1 / warning recall / all evidence@10):", "",
              "| Type | " + " | ".join(NAMES[c] for c in cs) + " |", "|---|" + "---|" * len(cs)]
        for t in types:
            cells = []
            for c in cs:
                g = aggregate([r["metrics"] for r in data[c].values() if r["type"] == t])
                for key in ("judge_correctness", "warning_recall", "all@10", "abstention_recall"):
                    if g.get(key) is not None:
                        csv_rows.append({"split": split, "config": c, "metric": f"{key}|{t}", "mean": g[key],
                                         "ci_low": None, "ci_high": None, "n": g.get(f"{key}_n", g["n"])})
                parts = [fmt(g.get("judge_correctness"), None, "x"), fmt(g.get("warning_recall"), None, "x"),
                         fmt(g.get("all@10"), None, "x")]
                cells.append(" / ".join(parts))
            L.append(f"| {t} | " + " | ".join(cells) + " |")
        pairs = [(x, y) for x, y in DIFFS if x in data and y in data]
        if pairs:
            L += ["", "Paired differences (same questions), mean with bootstrap 95% CI; an interval that excludes 0 is a "
                  "difference this test set can detect:", "",
                  "| Metric | " + " | ".join(f"{x} − {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
            for key in DIFF_METRICS:
                cells = []
                for x, y in pairs:
                    d = paired_diff({q: r["metrics"] for q, r in data[y].items()},
                                    {q: r["metrics"] for q, r in data[x].items()}, key, n=a.n_boot)
                    cells.append("–" if d is None else f"{d['diff']:+.3f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] (n={d['n']})")
                    if d is not None:
                        csv_rows.append({"split": split, "config": f"{x}-{y}", "metric": key, "mean": d["diff"],
                                         "ci_low": d["ci"][0], "ci_high": d["ci"][1], "n": d["n"]})
                L.append(f"| {key} | " + " | ".join(cells) + " |")
        L.append("")
        abl = {v: load(v, split) for _, v in ABLATION}
        abl = {v: d for v, d in abl.items() if d}
        if abl:
            for v, rows in abl.items():
                ms = [r["metrics"] for r in rows.values()]
                agg[v], ci[v] = aggregate(ms), bootstrap(ms, n=a.n_boot)
                for key, _ in SHOW:
                    lo, hi = ci[v].get(key, (None, None))
                    csv_rows.append({"split": split, "config": v, "metric": key, "mean": agg[v].get(key),
                                     "ci_low": lo, "ci_high": hi, "n": agg[v].get(f"{key}_n", agg[v]["n"])})
            cols = [c for pair in ABLATION for c in pair if c in agg]
            label = dict(SHOW)
            L += [f"### Post-hoc ablation: verifier off ({split})", "",
                  "Run after the results above were fixed, to separate the agent from its verifier. "
                  "No setting was changed or selected from it.", "",
                  "| Metric | " + " | ".join(NAMES[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
            for key in ABL_SHOW:
                L.append(f"| {label[key]} | " + " | ".join(fmt(agg[c].get(key), ci[c].get(key), key) for c in cols) + " |")
            src = {**data, **abl}
            pairs = [(x, y) for x, y in ABL_PAIRS if x in src and y in src]
            L += ["", "| Metric | " + " | ".join(f"{x} − {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
            for key in DIFF_METRICS:
                cells = []
                for x, y in pairs:
                    d = paired_diff({q: r["metrics"] for q, r in src[y].items()},
                                    {q: r["metrics"] for q, r in src[x].items()}, key, n=a.n_boot)
                    cells.append("–" if d is None else f"{d['diff']:+.3f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] (n={d['n']})")
                    if d is not None:
                        csv_rows.append({"split": split, "config": f"{x}-vs-{y}", "metric": key, "mean": d["diff"],
                                         "ci_low": d["ci"][0], "ci_high": d["ci"][1], "n": d["n"]})
                L.append(f"| {key} | " + " | ".join(cells) + " |")
            L += ["", "What the verifier changed, question by question (judge correctness with the verifier on vs off):", "",
                  "| Config | Better with verifier | Worse with verifier | Unchanged | Abstained on an answerable question "
                  "(only with verifier) | Abstained on an unanswerable question (only with verifier) | Context differs "
                  "between the two runs |",
                  "|---|---|---|---|---|---|---|"]
            notes = []
            for b_, v in ABLATION:
                if v in abl and b_ in data:
                    t = verifier_effect(data[b_], abl[v])
                    L.append(f"| {b_} | {t['better']} | {t['worse']} | {t['same']} | {t['false_abstain']} | {t['true_abstain']} "
                             f"| {t['ctx_differs']} |")
                    notes.append(f"{b_} {t['untouched_identical']}/{t['untouched']}")
            L += ["", "The last column counts questions where the rerun's context list differs: the agent's analyze step "
                  "(an LLM call at temperature 0 through Ollama) does not write identical sub-queries on every run. "
                  "Where the context was identical and the verifier passed the first answer unchanged, the two runs' "
                  f"answers were identical in {', '.join(notes)} questions.", ""]
    out = config.path("results")
    with open(out / "results.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "config", "metric", "mean", "ci_low", "ci_high", "n"])
        w.writeheader()
        w.writerows(csv_rows)
    (out / "results_table.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
