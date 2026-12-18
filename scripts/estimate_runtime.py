"""Measure seconds per item for job stages and estimate full-run time.

    python -m scripts.estimate_runtime --stage describe_figures --sample 8
    python -m scripts.estimate_runtime --from-runs parse     # from a finished/ongoing real run
    python -m scripts.estimate_runtime --table               # print the table for DATASET_CARD.md
    python -m scripts.estimate_runtime --write-card          # write it into data/DATASET_CARD.md

--sample runs N items of the stage in a scratch work dir under D:\\tmp (the real
results are not touched), times them after setup (model load is timed apart),
and multiplies by the stage's item count. --from-runs uses the item timestamps
of the real run. Results are merged into results/runtime_estimates.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from mmrag.common.env import setup


def _results_path() -> Path:
    from mmrag.common import config

    return config.path("results/runtime_estimates.json")


def _save(stage: str, entry: dict[str, Any]) -> None:
    p = _results_path()
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data[stage] = entry
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")


def sample(stage_name: str, n: int, seed: int = 1234) -> dict[str, Any]:
    import random

    from mmrag.jobs.registry import resolve
    from mmrag.jobs.stage import StageContext

    stage = resolve(stage_name)
    keys = stage.list_items()
    picked = sorted(random.Random(seed).sample(keys, min(n, len(keys))))
    scratch = Path(tempfile.mkdtemp(prefix=f"estimate-{stage_name.replace(':', '_')}-"))
    try:
        ctx = StageContext(stage_dir=scratch, items_dir=scratch / "items", repo_root=Path.cwd())
        ctx.items_dir.mkdir(parents=True)
        t0 = time.perf_counter()
        stage.setup(ctx)
        setup_s = time.perf_counter() - t0
        times = []
        bs = max(1, stage.batch_size)
        for i in range(0, len(picked), bs):
            batch = picked[i:i + bs]
            t = time.perf_counter()
            stage.process_batch(batch)
            times.extend([(time.perf_counter() - t) / len(batch)] * len(batch))
        stage.teardown()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    # the first item pays warm-up costs (CUDA kernels, first image in Ollama): report it apart
    steady = times[1:] if len(times) > 2 else times
    per = statistics.mean(steady)
    entry = {
        "method": f"sample of {len(picked)} items (seed {seed})",
        "items_total": len(keys),
        "setup_s": round(setup_s, 1),
        "first_item_s": round(times[0], 2),
        "s_per_item": round(per, 3),
        "s_per_item_p90": round(sorted(steady)[int(0.9 * (len(steady) - 1))], 3),
        "est_hours": round((setup_s + per * len(keys)) / 3600, 2),
        "measured": datetime.now().isoformat(timespec="seconds"),
    }
    _save(stage_name, entry)
    return entry


def from_runs(stage_name: str) -> dict[str, Any]:
    """Wall-clock time of the real runs (from runs.jsonl) divided by the items they processed."""
    from mmrag.jobs.registry import make_runner, resolve

    stage = resolve(stage_name)
    runner = make_runner(stage, show_progress=False)
    keys = stage.list_items()
    runs = [json.loads(line) for line in runner.runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    finished = [r for r in runs if r.get("end") and r.get("processed")]
    if not finished:
        raise SystemExit(f"{stage_name}: no finished run with processed items; nothing to measure.")
    secs = sum((datetime.fromisoformat(r["end"]) - datetime.fromisoformat(r["start"])).total_seconds()
               for r in finished)
    n = sum(int(r["processed"]) for r in finished)
    per = secs / n
    entry = {
        "method": f"real run(s): {secs / 60:.1f} min wall clock for {n} items, setup included",
        "items_total": len(keys),
        "items_done": sum(1 for k in keys if runner.is_done(k)),
        "s_per_item": round(per, 3),
        "est_hours": round(per * len(keys) / 3600, 2),
        "measured": datetime.now().isoformat(timespec="seconds"),
    }
    _save(stage_name, entry)
    return entry


def table() -> str:
    p = _results_path()
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    lines = ["| Stage | Items | s/item | Est. hours | How measured |", "|---|---|---|---|---|"]
    for name, e in sorted(data.items()):
        lines.append(f"| `{name}` | {e['items_total']} | {e['s_per_item']} | {e['est_hours']} | "
                     f"{e['method']}, {e['measured'][:10]} |")
    return "\n".join(lines)


START, END = "<!-- runtime-table:start -->", "<!-- runtime-table:end -->"


def write_card(path: Path | None = None) -> Path:
    """Replace the table between the markers in DATASET_CARD.md (or the placeholder line)."""
    from mmrag.common import config

    path = path or config.path("data/DATASET_CARD.md")
    text = path.read_text(encoding="utf-8")
    block = f"{START}\n{table()}\n{END}"
    if START in text and END in text:
        text = text[: text.index(START)] + block + text[text.index(END) + len(END):]
    elif "RUNTIME_TABLE_PLACEHOLDER" in text:
        text = text.replace("RUNTIME_TABLE_PLACEHOLDER", block)
    else:
        raise SystemExit(f"No runtime-table markers or placeholder in {path}")
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common.log import setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--from-runs", metavar="STAGE")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--write-card", action="store_true", help="write the table into data/DATASET_CARD.md")
    args = ap.parse_args(argv)
    setup_logging("WARNING")
    if args.stage and args.sample:
        print(json.dumps(sample(args.stage, args.sample), indent=1))
    if args.from_runs:
        print(json.dumps(from_runs(args.from_runs), indent=1))
    if args.write_card:
        print(f"wrote {write_card()}")
    if args.table or not (args.stage or args.from_runs or args.write_card):
        print(table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
