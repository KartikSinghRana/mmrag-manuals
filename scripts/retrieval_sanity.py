"""Retrieval sanity check and tuning aid on the DEV split (never tune on test, D-007).

    python -m scripts.retrieval_sanity              # dev split -> results/retrieval_dev.md/.json
    python -m scripts.retrieval_sanity --show 3     # also print the top hits of 3 questions

For every answerable dev question it computes each signal once (dense, BM25, SigLIP image)
and then scores these variants from the same candidates:

  dense | bm25 | rrf(dense+bm25) | rrf(+image) | rrf(+image)+rerank (the configured pipeline)

Recall@k = at least one gold evidence id among the first k hits (docs/PLAN.md, evaluation
definitions). Figure@5 = the gold figure among the first 5 hits of `search_figures`, for
questions that have a gold figure. Per-question ranks go to results/raw/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from mmrag.common.env import setup


def first_rank(ids: list[str], gold: set[str]) -> int | None:
    for r, i in enumerate(ids, start=1):
        if i in gold:
            return r
    return None


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common import config
    from mmrag.retrieval.hybrid import HybridRetriever

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--allow-test", action="store_true", help="required for --split test/all (final reporting only)")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--out", default="results/retrieval_dev")
    a = ap.parse_args(argv)
    if a.split != "dev" and not a.allow_test:
        ap.error("retrieval tuning uses dev only; pass --allow-test for a final report")

    recs = [json.loads(line) for line in config.path("eval/qa.jsonl").read_text(encoding="utf-8").splitlines() if line]
    recs = [r for r in recs if (a.split == "all" or r["split"] == a.split) and r["type"] != "unanswerable"]
    r = HybridRetriever.from_disk(rerank=True)
    h = r.cfg["hybrid"]
    ks = {"dense": int(h["dense_k"]), "bm25": int(h["bm25_k"]), "image": int(h["image_k"])}
    variants = ["dense", "bm25", "rrf_text", "rrf_image", "rrf_image_rerank"]
    rows: list[dict[str, Any]] = []
    lat: list[float] = []
    for q in recs:
        gold = set(q["gold_evidence_ids"])
        t0 = time.perf_counter()
        sig = r.signals(q["question"], None, True, ks)
        ranked: dict[str, list[str]] = {"dense": [i for i, _ in sig["dense"]], "bm25": [i for i, _ in sig["bm25"]]}
        ranked["rrf_text"] = [x.id for x in r.fuse({k: sig[k] for k in ("dense", "bm25")}, h["weights"])]
        fused = r.fuse(sig, h["weights"])
        ranked["rrf_image"] = [x.id for x in fused]
        ranked["rrf_image_rerank"] = [x.id for x in r.rerank(q["question"], fused, int(h["rerank_k"]))]
        lat.append(time.perf_counter() - t0)
        row = {"id": q["id"], "type": q["type"], **{v: first_rank(ranked[v], gold) for v in variants}}
        for v in variants:  # every evidence group (quote / figure / warning) found in the top 10
            top = set(ranked[v][:10])
            row[v + "_all10"] = all(set(g) & top for g in q["gold_evidence_groups"])
        if q["gold_figure_ids"]:
            figs = [x.id for x in r.search_figures(q["question"], k=5)]
            row["figure_at5"] = bool(set(q["gold_figure_ids"]) & set(figs))
        rows.append(row)
        if a.show and len(rows) <= a.show:
            print(f"\n{q['id']}: {q['question']}\n  gold: {sorted(gold)}")
            for x in r.rerank(q["question"], fused, int(h["rerank_k"]))[:5]:
                print(f"  {x.score:7.3f} {x.id:32s} {x.ranks} {x.text.splitlines()[-1][:90]}")

    def recall(v: str, k: int, sub: list[dict[str, Any]]) -> float:
        return sum(1 for x in sub if x[v] is not None and x[v] <= k) / max(len(sub), 1)

    types = sorted({x["type"] for x in rows})
    summary: dict[str, Any] = {"split": a.split, "n": len(rows), "config": h,
                               "latency_s_median": round(statistics.median(lat), 3) if lat else None,
                               "variants": {}}
    for v in variants:
        summary["variants"][v] = {
            "recall@5": round(recall(v, 5, rows), 3), "recall@10": round(recall(v, 10, rows), 3),
            "all_evidence@10": round(sum(x[v + "_all10"] for x in rows) / max(len(rows), 1), 3),
            "by_type_all@10": {t: round(sum(x[v + "_all10"] for x in rows if x["type"] == t)
                                        / max(sum(1 for x in rows if x["type"] == t), 1), 3) for t in types},
            "by_type_recall@5": {t: round(recall(v, 5, [x for x in rows if x["type"] == t]), 3) for t in types},
        }
    figrows = [x for x in rows if "figure_at5" in x]
    summary["figure_search@5"] = {"n": len(figrows),
                                  "acc": round(sum(x["figure_at5"] for x in figrows) / max(len(figrows), 1), 3)}

    out = config.path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    raw = config.path("results/raw") / (Path(a.out).name + "_per_question.jsonl")
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    L = [f"# Retrieval sanity check ({a.split} split, {len(rows)} answerable questions)", "",
         "Generated by `python -m scripts.retrieval_sanity`. Recall@k: at least one gold evidence id in the first k hits.",
         "All variants are scored from the same candidate lists; `rrf_image_rerank` is the configured pipeline.", "",
         "All@10: every evidence group (each quote, gold figure and required advisory) is in the first 10 hits.", "",
         "| Variant | Recall@5 | Recall@10 | All@10 | " + " | ".join(f"{t} R@5 / All@10" for t in types) + " |",
         "|---|---|---|---|" + "---|" * len(types)]
    for v in variants:
        s = summary["variants"][v]
        L.append(f"| {v} | {s['recall@5']:.3f} | {s['recall@10']:.3f} | {s['all_evidence@10']:.3f} | "
                 + " | ".join(f"{s['by_type_recall@5'][t]:.2f} / {s['by_type_all@10'][t]:.2f}" for t in types) + " |")
    L += ["", f"Figure search: gold figure in the top 5 for {summary['figure_search@5']['acc']:.3f} "
              f"of {len(figrows)} questions with a gold figure.", "",
          f"Median time per question for all signals + rerank: {summary['latency_s_median']} s.", "",
          "Settings (configs/retrieval.yaml `hybrid`): " + json.dumps(h), ""]
    misses = [x for x in rows if x["rrf_image_rerank"] is None or x["rrf_image_rerank"] > 10]
    if misses:
        L += ["Missed at 10 by the configured pipeline: " + ", ".join(x["id"] for x in misses), ""]
    out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
