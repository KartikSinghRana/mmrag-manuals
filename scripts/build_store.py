"""Rebuild the element store from the parse job's saved chunks (no Docling run).

Use after changing structure rules (mmrag/parsing/structure.py or configs/parsing.yaml):

    python -m scripts.build_store            # all parsed chunks (also works mid-run)
"""

from __future__ import annotations

import argparse
import json
import sys

from mmrag.common.env import setup


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common.log import setup_logging
    from mmrag.jobs.registry import make_runner, resolve
    from mmrag.parsing.store import build_store

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-partial", action="store_true",
                    help="build from the chunks parsed so far even if the parse job is not finished")
    args = ap.parse_args(argv)
    setup_logging("INFO")

    stage = resolve("parse")
    runner = make_runner(stage, show_progress=False)
    keys = stage.list_items()
    done = [k for k in keys if runner.is_done(k)]
    if len(done) < len(keys) and not args.allow_partial:
        print(f"parse job has {len(done)}/{len(keys)} chunks; finish it "
              f"(python -m scripts.jobs run parse) or pass --allow-partial.", file=sys.stderr)
        return 1
    summary = build_store(runner.iter_results(done), prune_crops=len(done) == len(keys))
    print(json.dumps({"chunks": len(done), "of": len(keys), **summary}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
