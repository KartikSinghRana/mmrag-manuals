"""Build the procedure-aware graph from the element store (seconds; not a long job).

    python -m scripts.build_graph          # -> data/graph/nodes.jsonl, edges.jsonl

Rules and settings: src/mmrag/graph/build.py, configs/graph.yaml. Re-run after any change to
the element store (`python -m scripts.build_store`) or to the graph rules.
"""

from __future__ import annotations

import argparse
from collections import Counter

from mmrag.common.env import setup


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common import config
    from mmrag.common.log import setup_logging
    from mmrag.graph.build import build_graph
    from mmrag.graph.io import save
    from mmrag.parsing.store import ElementStore

    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    setup_logging("INFO")
    store = ElementStore()
    b = build_graph(store.elements, config.load("graph"))
    folder = save(b.nodes, b.edges)
    print(f"{len(b.nodes)} nodes, {len(b.edges)} edges -> {folder}")
    for t, n in sorted(Counter(e.type for e in b.edges).items()):
        print(f"  {t:12s} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
