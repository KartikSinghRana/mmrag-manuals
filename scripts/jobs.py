"""Control long jobs.

  python -m scripts.jobs status                 # every stage: done/total, failed, last run
  python -m scripts.jobs run <stage>            # start or resume one stage
  python -m scripts.jobs run <stage> --rebuild  # discard old results first
  python -m scripts.jobs run <stage> --retry-failed
  python -m scripts.jobs stop                   # ask running jobs to stop between items
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from mmrag.common.env import setup

setup()

from mmrag.common.log import setup_logging  # noqa: E402
from mmrag.jobs import registry  # noqa: E402
from mmrag.jobs.runner import FingerprintMismatch, key_to_filename, stage_dirname  # noqa: E402


def _count_files(d: Path, suffix: str) -> int:
    if not d.exists():
        return 0
    return sum(1 for e in d.iterdir() if e.name.endswith(suffix) and not e.name.endswith(".tmp"))


def _last_run(stage_dir: Path) -> dict | None:
    runs = stage_dir / "runs.jsonl"
    if not runs.exists():
        return None
    last: dict | None = None
    for line in runs.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if last is None or rec.get("run_id") != last.get("run_id") or rec.get("end"):
            last = rec
    return last


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:
        return False


def stage_status(stage_dir: Path, name: str | None = None) -> dict:
    manifest = stage_dir / "manifest.json"
    info: dict = {"stage": name or stage_dir.name.replace("__", ":"), "total": None, "done": 0,
                  "failed": [], "last_run": None}
    if not manifest.exists():
        return info
    m = json.loads(manifest.read_text(encoding="utf-8"))
    info["stage"] = m.get("stage", info["stage"])
    ext = ".npy" if m.get("item_format") == "npy" else ".json"
    items = m.get("items", [])
    info["total"] = len(items)
    items_dir = stage_dir / "items"
    present = {e.name for e in items_dir.iterdir()} if items_dir.exists() else set()
    done_keys = {k for k in items if key_to_filename(k) + ext in present}
    info["done"] = len(done_keys)
    failed_dir = stage_dir / "failed"
    if failed_dir.exists():
        for p in sorted(failed_dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if rec.get("key") not in done_keys:
                info["failed"].append(rec)
    run = _last_run(stage_dir)
    if run is not None:
        if not run.get("end"):
            run["exit_reason"] = "running" if _pid_alive(run.get("pid")) else "interrupted (process ended without a clean exit)"
        info["last_run"] = run
    return info


def cmd_status(args: argparse.Namespace) -> int:
    work = Path(args.work_dir) if args.work_dir else registry.work_root()
    names: list[str] = []
    seen_dirs: set[str] = set()
    for name in registry.pipeline_order():
        names.append(name)
        seen_dirs.add(stage_dirname(name))
    if work.exists():
        for d in sorted(work.iterdir()):
            if d.is_dir() and d.name not in seen_dirs:
                names.append(d.name.replace("__", ":"))
                seen_dirs.add(d.name)
    if not names:
        print("No stages yet.")
    rows = []
    for name in names:
        st = stage_status(work / stage_dirname(name), name)
        total = "-" if st["total"] is None else str(st["total"])
        run = st["last_run"]
        if run:
            last = f"{run.get('start', '?')} -> {run.get('end') or '...'}  {run.get('exit_reason')}"
        else:
            last = "never run"
        rows.append((st["stage"], f"{st['done']}/{total}", str(len(st["failed"])), last, st["failed"]))
    w0 = max([len(r[0]) for r in rows] + [5])
    print(f"{'stage':<{w0}}  {'done/total':>12}  {'failed':>6}  last run")
    print("-" * (w0 + 70))
    for stage, dt, nf, last, failed in rows:
        print(f"{stage:<{w0}}  {dt:>12}  {nf:>6}  {last}")
        for rec in failed[:10]:
            print(f"{'':<{w0}}    failed: {rec.get('key')} (attempts {rec.get('attempts')}): {rec.get('error')}")
        if len(failed) > 10:
            print(f"{'':<{w0}}    ... and {len(failed) - 10} more in work/{stage_dirname(stage)}/failed/")
    stop = registry.stop_file()
    if stop.exists():
        age = datetime.now().timestamp() - stop.stat().st_mtime
        print(f"\nNote: a STOP file exists ({stop}, {age:.0f}s old). New runs ignore STOP files older than their start.")
    if not args.no_disk:
        print()
        from scripts.check_disk import report

        report(verbose=False)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    setup_logging()
    stage = registry.resolve(args.stage)
    runner = registry.make_runner(
        stage,
        work=Path(args.work_dir) if args.work_dir else None,
        stop=Path(args.stop_file) if args.stop_file else None,
        show_progress=not args.no_progress,
    )
    try:
        summary = runner.run(rebuild=args.rebuild, limit=args.limit, retry_failed=args.retry_failed)
    except FingerprintMismatch as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Stopped immediately (second Ctrl+C). Re-run the same command to resume.", file=sys.stderr)
        return 130
    if summary.exit_reason.startswith("stopped"):
        print(f"Stopped cleanly. Resume with: python -m scripts.jobs run {args.stage}")
    return 0 if summary.exit_reason in ("completed", "limit_reached") or summary.exit_reason.startswith("stopped") else 1


def cmd_stop(args: argparse.Namespace) -> int:
    stop = Path(args.stop_file) if args.stop_file else registry.stop_file()
    stop.write_text(f"stop requested {datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    print(f"Created {stop}. Running jobs will stop after their current item.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.jobs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", help="override configs/jobs.yaml work_dir (tests)")
    ap.add_argument("--stop-file", help="override the STOP file path (tests)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_status = sub.add_parser("status", help="show every stage's progress")
    p_status.add_argument("--no-disk", action="store_true", help="skip the C: disk check")
    p_status.set_defaults(func=cmd_status)
    p_run = sub.add_parser("run", help="start or resume one stage")
    p_run.add_argument("stage")
    p_run.add_argument("--rebuild", action="store_true", help="discard this stage's results first")
    p_run.add_argument("--retry-failed", action="store_true", help="reset attempt counters of failed items")
    p_run.add_argument("--limit", type=int, default=None, help="process at most N items this run")
    p_run.add_argument("--no-progress", action="store_true", help="no progress bar (log only)")
    p_run.set_defaults(func=cmd_run)
    p_stop = sub.add_parser("stop", help="create the STOP file")
    p_stop.set_defaults(func=cmd_stop)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
