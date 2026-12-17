"""Fail if the repo would be too big to push comfortably to GitHub.

  python -m scripts.check_repo_size

Checks every file git would commit (tracked plus untracked-but-not-ignored):
no single file over 10 MB, and a total under 100 MB.
"""

from __future__ import annotations

import subprocess
import sys

from mmrag.common.env import repo_root

MAX_FILE = 10 * 1024**2
MAX_TOTAL = 100 * 1024**2


def candidate_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=repo_root(), capture_output=True, check=True,
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def main() -> int:
    root = repo_root()
    sizes = []
    for rel in candidate_files():
        p = root / rel
        if p.is_file():
            sizes.append((p.stat().st_size, rel))
    total = sum(s for s, _ in sizes)
    big = [(s, r) for s, r in sizes if s > MAX_FILE]
    print(f"{len(sizes)} files, {total / 1024**2:.1f} MB would be committed.")
    for s, r in sorted(sizes, reverse=True)[:5]:
        print(f"  {s / 1024**2:8.2f} MB  {r}")
    ok = True
    if big:
        ok = False
        for s, r in big:
            print(f"ERROR: {r} is {s / 1024**2:.1f} MB (limit {MAX_FILE // 1024**2} MB). Add it to .gitignore.")
    if total > MAX_TOTAL:
        ok = False
        print(f"ERROR: total {total / 1024**2:.1f} MB exceeds {MAX_TOTAL // 1024**2} MB.")
    print("Repo size OK." if ok else "Repo size check FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
