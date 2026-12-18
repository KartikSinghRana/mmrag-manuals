"""Per-question metrics and bootstrap aggregation (definitions fixed in docs/PLAN.md).

Per question (answerable unless noted):
  recall@5, recall@10   at least one gold evidence id in the first k context ids
  all@10                every evidence group (quote / gold figure / required advisory) in the first 10
  figure_acc            a gold figure is among the figures the answer returns (cites)   [gold figure]
  numeric_em            every gold numeric value appears in the answer                   [gold numbers]
  warning_recall        share of required advisories cited, or restated (>= half of their
                        content words appear in the answer)                              [required advisories]
  advisories_cited      advisories the answer cites (all questions; shows how many it adds)
  abstained             the system abstained (all questions; abstention P/R over all questions,
                        "unanswerable" is the positive class)
  latency_s, llm_calls, prompt_tokens, completion_tokens                                 [all questions]
LLM-judge scores (correctness, faithfulness 0/1/2) are merged in from the judge stage.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Any

from mmrag.verification.numeric import gold_values_present

STOP = frozenset("""a an the and or of to in on for with by at from as is are be been was were it its this that
these those not no do does must should can may will when if then than into onto over under before after
any all each every such other only also more most very which what who how there their they them your you
note caution warning""".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9'/.-]*", text.lower()) if len(w) > 3 and w not in STOP}


def warning_covered(answer: str, cited: list[str], wid: str, wtext: str, min_overlap: float = 0.5) -> bool:
    if wid in cited:
        return True
    words = content_words(re.sub(r"^\s*(warning|caution|note)\s*:", "", wtext, flags=re.I))
    return bool(words) and len(words & content_words(answer)) / len(words) >= min_overlap


def question_metrics(q: dict[str, Any], r: dict[str, Any], warning_text: Callable[[str], str]) -> dict[str, Any]:
    ctx = r["context_ids"]
    cited = [c["element_id"] for c in r["citations"]]
    m: dict[str, Any] = {
        "abstained": bool(r["abstained"]), "unanswerable": q["type"] == "unanswerable",
        "latency_s": r["latency_s"], "llm_calls": r["llm_calls"],
        "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
        "context_items": len(ctx), "n_cited": len(cited),
        "advisories_cited": sum(1 for c in cited if "-warn-" in c),
    }
    if q["type"] == "unanswerable":
        return m
    gold = set(q["gold_evidence_ids"])
    m["recall@5"] = float(bool(gold & set(ctx[:5])))
    m["recall@10"] = float(bool(gold & set(ctx[:10])))
    top10 = set(ctx[:10])
    m["all@10"] = float(all(set(g) & top10 for g in q["gold_evidence_groups"]))
    if q["gold_figure_ids"]:
        m["figure_acc"] = float(bool(set(q["gold_figure_ids"]) & set(r["figure_ids"])))
    if q["gold_numeric_values"]:
        m["numeric_em"] = float((not r["abstained"]) and gold_values_present(r["answer"], q["gold_numeric_values"]))
    if q["required_warning_ids"]:
        req = q["required_warning_ids"]
        hit = [w for w in req if (not r["abstained"]) and warning_covered(r["answer"], cited, w, warning_text(w))]
        m["warning_recall"] = len(hit) / len(req)
        m["warning_in_context"] = len(set(req) & set(ctx)) / len(req)
    return m


MEAN_METRICS = ["recall@5", "recall@10", "all@10", "figure_acc", "numeric_em", "warning_recall",
                "warning_in_context", "judge_correctness", "judge_faithfulness", "correct_rate",
                "latency_s", "llm_calls", "prompt_tokens", "completion_tokens", "context_items", "advisories_cited"]


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def abstention_pr(rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    tp = sum(1 for m in rows if m["abstained"] and m["unanswerable"])
    fp = sum(1 for m in rows if m["abstained"] and not m["unanswerable"])
    fn = sum(1 for m in rows if not m["abstained"] and m["unanswerable"])
    p = tp / (tp + fp) if tp + fp else None
    rcl = tp / (tp + fn) if tp + fn else None
    return p, rcl


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows)}
    for k in MEAN_METRICS:
        vals = [m[k] for m in rows if m.get(k) is not None]
        out[k] = _mean(vals)
        out[f"{k}_n"] = len(vals)
    lat = sorted(m["latency_s"] for m in rows)
    out["latency_p50"] = lat[len(lat) // 2] if lat else None
    out["latency_p95"] = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))] if lat else None
    out["abstention_precision"], out["abstention_recall"] = abstention_pr(rows)
    return out


def bootstrap(rows: list[dict[str, Any]], n: int = 1000, seed: int = 20261218) -> dict[str, tuple[float, float]]:
    """95% percentile intervals over resampled questions, for every aggregate metric."""
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n):
        res = aggregate([rows[rng.randrange(len(rows))] for _ in rows])
        for k, v in res.items():
            if isinstance(v, float) and not k.endswith("_n"):
                samples.setdefault(k, []).append(v)
    ci = {}
    for k, xs in samples.items():
        xs.sort()
        ci[k] = (xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))])
    return ci


def paired_diff(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], metric: str, n: int = 1000,
                seed: int = 20261218) -> dict[str, Any] | None:
    """Mean of (b - a) over questions where both have the metric, with a bootstrap 95% CI."""
    qs = sorted(q for q in a if q in b and a[q].get(metric) is not None and b[q].get(metric) is not None)
    if not qs:
        return None
    d = [b[q][metric] - a[q][metric] for q in qs]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return {"n": len(d), "diff": sum(d) / len(d), "ci": (means[int(0.025 * (n - 1))], means[int(0.975 * (n - 1))])}
