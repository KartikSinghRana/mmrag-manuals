"""Run the whole pipeline end to end; resumable (finished items and stages are skipped).

    python -m scripts.run_all                  # build + dev and test evaluation + report
    python -m scripts.run_all --build-only     # parse, describe, embed, graph
    python -m scripts.run_all --split test     # evaluate one split only
    python -m scripts.run_all --configs A B    # evaluate some configs only
    python -m scripts.run_all --no-ablation    # skip the post-hoc verifier-off runs (C-noverify, D-noverify)

Steps, in order:
  1. job stages from configs/jobs.yaml `pipeline` (parse -> element store, describe_figures,
     embed_text, embed_images): long, resumable (python -m scripts.jobs status shows progress)
  2. python -m scripts.build_graph                           (seconds)
  3. eval:<cfg>:<split> then judge:<cfg>:<split> stages      (long, resumable); cfg is A-D, then
     C-noverify and D-noverify for the post-hoc verifier ablation
  4. eval.report, eval.charts, eval.failures, eval.judge_calibration, eval.judge_agreement (seconds)

Stop at any time with Ctrl+C (once: finishes the current item) or `python -m scripts.jobs stop`;
run the same command again to resume. A stage that stops or leaves failed items ends the run,
so later steps never use partial inputs.
Needs: the PDFs in data/raw (python -m scripts.download_data) and Ollama serving the VLM.
"""

from __future__ import annotations

import argparse
import importlib
import sys

from mmrag.common.env import setup


def run_stage(name: str, no_progress: bool) -> bool:
    from mmrag.jobs import registry
    from mmrag.jobs.runner import FingerprintMismatch

    print(f"\n=== stage {name} ===", flush=True)
    runner = registry.make_runner(registry.resolve(name), show_progress=not no_progress)
    try:
        s = runner.run()
    except FingerprintMismatch as exc:
        print(f"ERROR: {exc}\nRe-run that stage alone with --rebuild: python -m scripts.jobs run {name} --rebuild",
              file=sys.stderr)
        return False
    if s.exit_reason == "completed":
        return True
    if s.exit_reason.startswith("stopped"):
        print(f"Stopped during {name}. Resume with: python -m scripts.run_all (same arguments)")
    else:
        print(f"{name} ended with {s.exit_reason} ({len(s.failed_keys)} failed items). "
              f"See {s.logfile}; retry with: python -m scripts.jobs run {name} --retry-failed", file=sys.stderr)
    return False


def run_module(mod: str, args: list[str]) -> bool:
    print(f"\n=== {mod} {' '.join(args)} ===", flush=True)
    rc = importlib.import_module(mod).main(args)
    if rc:
        print(f"{mod} exited with {rc}", file=sys.stderr)
    return rc == 0


ABLATION = ["C-noverify", "D-noverify"]


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common import config
    from mmrag.common.log import setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--split", choices=["dev", "test"], action="append",
                    help="evaluation split(s); default both")
    ap.add_argument("--configs", nargs="+", default=["A", "B", "C", "D"], choices=["A", "B", "C", "D"] + ABLATION)
    ap.add_argument("--no-ablation", action="store_true", help="skip the verifier-off runs (C-noverify, D-noverify)")
    ap.add_argument("--no-progress", action="store_true", help="log progress lines only (no bar)")
    a = ap.parse_args(argv)
    setup_logging()

    for name in config.load("jobs")["pipeline"]:
        if not run_stage(name, a.no_progress):
            return 1
    if not run_module("scripts.build_graph", []):
        return 1
    if a.build_only:
        return 0
    splits = a.split or ["dev", "test"]
    configs = list(a.configs)
    if not a.no_ablation:  # the ablation of each agent config that is evaluated
        configs += [v for v in ABLATION if v.split("-")[0] in configs and v not in configs]
    for split in splits:
        for kind in ("eval", "judge"):
            for cfg in configs:
                if not run_stage(f"{kind}:{cfg}:{split}", a.no_progress):
                    return 1
    if not run_module("eval.report", []):  # both splits into one results.csv / results_table.md
        return 1
    for split in splits:
        if not run_module("eval.failures", ["--split", split]):
            return 1
    final = "test" if "test" in splits else splits[0]
    ok = (run_module("eval.charts", ["--split", final]) and run_module("eval.judge_calibration", [])
          and run_module("eval.judge_agreement", []))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
