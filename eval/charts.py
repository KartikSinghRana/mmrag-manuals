"""Charts from results/results.csv (written by `python -m eval.report`).

    python -m eval.charts                # test split if present, else dev
    python -m eval.charts --split dev

Writes three PNGs to results/figures/:
  results_main.png     answer and retrieval quality per config, with bootstrap 95% CIs
  results_by_type.png  judge correctness per question type and config
  efficiency.png       latency (p50) and LLM calls per question, one panel each (no dual axis)
Colours: the validated default categorical slots 1-4 in fixed order (A, B, C, D), on white;
text in text inks, CI whiskers and grid in recessive grays.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Any

from mmrag.common.env import setup

SERIES = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}  # slots 1-4, light surface
NAMES = {"A": "A standard RAG", "B": "B graph RAG", "C": "C agent", "D": "D agent + graph"}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MAIN = [("recall@10", "Recall@10"), ("all@10", "All evidence\n@10"), ("figure_acc", "Figure\naccuracy"),
        ("numeric_em", "Numeric\nEM"), ("warning_recall", "Warning\nrecall"), ("judge_correctness", "Judge\ncorrectness"),
        ("judge_faithfulness", "Judge\nfaithfulness"), ("abstention_precision", "Abstention\nprecision"),
        ("abstention_recall", "Abstention\nrecall")]


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def grouped(ax: Any, groups: list[str], labels: list[str], configs: list[str], val: Any, ci: Any, ymax: float = 1.0) -> None:
    import numpy as np

    n = len(configs)
    width = 0.8 / n
    x = np.arange(len(groups))
    for k, c in enumerate(configs):
        xs = x - 0.4 + width * (k + 0.5)
        ys = [val(c, g) for g in groups]
        ax.bar(xs, [0 if y is None else y for y in ys], width, color=SERIES[c], edgecolor=SURFACE, linewidth=2,
               label=NAMES[c], zorder=2)
        for xi, g, y in zip(xs, groups, ys):
            lo_hi = ci(c, g)
            if y is not None and lo_hi is not None and lo_hi[0] is not None:
                ax.plot([xi, xi], lo_hi, color=TEXT2, linewidth=1, zorder=3)
            if y is None:
                ax.text(xi, 0.01, "n/a", ha="center", va="bottom", fontsize=6, color=TEXT2, rotation=90)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, ymax * 1.04)
    ax.set_yticks([i / 5 * ymax for i in range(6)])
    _style(ax)


def main(argv: list[str] | None = None) -> int:
    setup()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mmrag.common import config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"])
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(config.path("results/results.csv"), encoding="utf-8")))
    split = a.split or ("test" if any(r["split"] == "test" for r in rows) else "dev")
    data: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if r["split"] == split:
            data[(r["config"], r["metric"])] = r
    configs = [c for c in "ABCD" if any(k[0] == c for k in data)]

    def num(x: str) -> float | None:
        return float(x) if x not in ("", None) else None

    def val(c: str, m: str) -> float | None:
        r = data.get((c, m))
        return None if r is None else num(r["mean"])

    def ci(c: str, m: str) -> tuple[float | None, float | None] | None:
        r = data.get((c, m))
        return None if r is None else (num(r["ci_low"]), num(r["ci_high"]))

    out = config.path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2})

    # 1. main quality metrics
    fig, ax = plt.subplots(figsize=(12.5, 4.6), facecolor=SURFACE)
    grouped(ax, [m for m, _ in MAIN], [lab for _, lab in MAIN], configs, val, ci)
    ax.set_ylabel("Score (0-1)")
    ax.set_title(f"Answer and retrieval quality by configuration ({split} split; whiskers: bootstrap 95% CI)",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(ncols=len(configs), loc="upper left", bbox_to_anchor=(0, -0.16), frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "results_main.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 2. judge correctness by question type
    types = sorted({k[1].split("|", 1)[1] for k in data if k[1].startswith("judge_correctness|")})
    if types:
        n_by_type: dict[str, str] = defaultdict(str)
        for t in types:
            r = data.get((configs[0], f"judge_correctness|{t}"))
            n_by_type[t] = r["n"] if r else "?"
        fig, ax = plt.subplots(figsize=(10, 4.4), facecolor=SURFACE)
        grouped(ax, [f"judge_correctness|{t}" for t in types], [f"{t}\n(n={n_by_type[t]})" for t in types],
                configs, val, lambda c, m: None)
        ax.set_ylabel("Judge correctness (0-1)")
        ax.set_title(f"Judge correctness by question type ({split} split)", loc="left", fontsize=11, color=TEXT)
        ax.legend(ncols=len(configs), loc="upper left", bbox_to_anchor=(0, -0.16), frameon=False, labelcolor=TEXT)
        fig.tight_layout()
        fig.savefig(out / "results_by_type.png", dpi=150, facecolor=SURFACE)
        plt.close(fig)

    # 3. efficiency: two panels, each its own scale
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURFACE)
    for ax, (m, title, fmt) in zip(axes, [("latency_p50", "Latency p50 (s)", "{:.1f} s"),
                                          ("llm_calls", "LLM calls per question", "{:.1f}")]):
        ys = [val(c, m) or 0 for c in configs]
        ax.barh(range(len(configs)), ys, color=[SERIES[c] for c in configs], edgecolor=SURFACE, linewidth=2, height=0.6)
        ax.set_yticks(range(len(configs)), [NAMES[c] for c in configs])
        ax.invert_yaxis()
        for i, y in enumerate(ys):
            ax.text(y, i, " " + fmt.format(y), va="center", fontsize=9, color=TEXT)
        ax.set_xlim(0, max(ys) * 1.25 if max(ys) > 0 else 1)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=1)
    fig.suptitle(f"Cost per question ({split} split)", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "efficiency.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote results_main.png, results_by_type.png, efficiency.png to {out} ({split} split)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
