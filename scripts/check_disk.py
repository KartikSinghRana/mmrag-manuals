"""Check that nothing large is landing on C:.

  python -m scripts.check_disk             # report against the baseline
  python -m scripts.check_disk --baseline  # (re)save the baseline (Phase 0)

  python -m scripts.check_disk --who       # also list large files written on C: since the baseline

The baseline (logs/disk_baseline.json) records C: free space and the size of
each C: folder this project's tools would write to by default. Some already held
other projects' files, so the check fails only on *growth* of those folders
(more than 200 MB). A drop in overall C: free space is reported as a note: other
apps (games' shader caches, updaters) write to C: too; use --who to attribute it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from mmrag.common.env import repo_root

WARN_GROWTH_BYTES = 200 * 1024**2
WARN_DROP_BYTES = 1024**3
INFO_ONLY = {"user TEMP (C:)"}  # other apps write here too; reported, not flagged


def c_cache_locations() -> dict[str, Path]:
    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
    roaming = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
    return {
        "uv cache (default)": local / "uv",
        "uv python (default)": roaming / "uv",
        "pip cache (default)": local / "pip" / "Cache",
        "HF cache (default)": home / ".cache" / "huggingface",
        "torch cache (default)": home / ".cache" / "torch",
        "triton cache (default)": home / ".triton",
        "Ollama models (default)": home / ".ollama",
        "EasyOCR models": home / ".EasyOCR",
        "CUDA JIT cache (default)": roaming / "NVIDIA" / "ComputeCache",
        "Ollama app data": local / "Ollama",
        "user TEMP (C:)": local / "Temp",
    }


def dir_size(path: Path) -> int:
    total = 0
    stack = [path]
    while stack:
        p = stack.pop()
        try:
            with os.scandir(p) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def baseline_path() -> Path:
    return repo_root() / "logs" / "disk_baseline.json"


def c_free() -> int:
    return shutil.disk_usage("C:\\").free


def current_sizes() -> dict[str, int]:
    return {label: (dir_size(p) if p.exists() else 0) for label, p in c_cache_locations().items()}


def save_baseline() -> dict:
    data = {"time": datetime.now().isoformat(timespec="seconds"), "c_free_bytes": c_free(),
            "dirs": current_sizes()}
    p = baseline_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _gb(n: float) -> str:
    return f"{n / 1024**3:.2f} GB"


def report(verbose: bool = True) -> list[str]:
    """Print the C: report; return warnings (growth of folders this project could write to)."""
    warnings: list[str] = []
    notes: list[str] = []
    free = c_free()
    base = json.loads(baseline_path().read_text(encoding="utf-8")) if baseline_path().exists() else None
    line = f"C: free {_gb(free)}"
    if base:
        drop = base["c_free_bytes"] - free
        line += f" (baseline {_gb(base['c_free_bytes'])} at {base['time']}; change {-drop / 1024**3:+.2f} GB)"
        if drop > WARN_DROP_BYTES:
            notes.append(f"C: free space dropped {_gb(drop)} since the baseline. If no folder below grew, "
                         "other software wrote it; run `python -m scripts.check_disk --who` to see what.")
    else:
        line += " (no baseline yet: run python -m scripts.check_disk --baseline)"
    print(line)
    base_dirs = (base or {}).get("dirs", {})
    for label, path in c_cache_locations().items():
        size = dir_size(path) if path.exists() else 0
        flag = ""
        if label not in base_dirs:
            state = f"{size / 1024**2:9.1f} MB (not in baseline)" if path.exists() else "   absent"
        else:
            growth = size - int(base_dirs[label])
            if growth > WARN_GROWTH_BYTES and label not in INFO_ONLY:
                flag = "  <-- GREW"
                warnings.append(f"{label} at {path} grew {growth / 1024**2:.0f} MB since the baseline.")
            state = f"{size / 1024**2:9.1f} MB (growth {growth / 1024**2:+.1f} MB)" if path.exists() else "   absent"
        if verbose or flag:
            print(f"  {label:<26} {state}  {path}{flag}")
    for n in notes:
        print("NOTE:", n)
    for w in warnings:
        print("WARNING:", w)
    if not warnings:
        print("Disk check OK: no folder this project could write to on C: has grown.")
    return warnings


def who(since_iso: str, min_mb: int = 50, top: int = 15) -> None:
    """List large files written on C: (user profile, ProgramData) since `since_iso`."""
    since = datetime.fromisoformat(since_iso).timestamp()
    roots = [Path.home(), Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))]
    hits: list[tuple[int, float, str]] = []
    for root in roots:
        stack = [root]
        while stack:
            p = stack.pop()
            try:
                with os.scandir(p) as it:
                    for e in it:
                        try:
                            if e.is_dir(follow_symlinks=False):
                                stack.append(Path(e.path))
                            else:
                                st = e.stat(follow_symlinks=False)
                                if st.st_mtime > since and st.st_size > min_mb * 1024**2:
                                    hits.append((st.st_size, st.st_mtime, e.path))
                        except OSError:
                            continue
            except OSError:
                continue
    hits.sort(reverse=True)
    print(f"\nLargest files written on C: since {since_iso} (> {min_mb} MB):")
    for size, mtime, path in hits[:top]:
        print(f"  {size / 1024**2:9.0f} MB  {datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M}  {path}")
    print(f"  total: {sum(h[0] for h in hits) / 1024**3:.2f} GB in {len(hits)} files")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="save the current state as the baseline")
    ap.add_argument("--who", action="store_true", help="list large files written on C: since the baseline")
    args = ap.parse_args()
    if args.baseline:
        data = save_baseline()
        print(f"Saved baseline: C: free {_gb(data['c_free_bytes'])} at {data['time']}")
    warnings = report(verbose=True)
    if args.who and baseline_path().exists():
        who(json.loads(baseline_path().read_text(encoding="utf-8"))["time"])
    return 1 if warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
