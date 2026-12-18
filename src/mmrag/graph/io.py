"""Save/load the graph as JSONL (nodes.jsonl, edges.jsonl) and view it as NetworkX."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mmrag.common import config
from mmrag.common.schemas import Edge


def graph_dir() -> Path:
    return config.path(config.load("graph")["graph_dir"])


def _atomic(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(x + "\n" for x in lines))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def save(nodes: dict[str, dict[str, Any]], edges: list[Edge], folder: Path | None = None) -> Path:
    folder = folder or graph_dir()
    _atomic(folder / "nodes.jsonl", [json.dumps({"id": k, **v}, ensure_ascii=False) for k, v in sorted(nodes.items())])
    _atomic(folder / "edges.jsonl", [e.model_dump_json() for e in edges])
    return folder


def load(folder: Path | None = None) -> tuple[dict[str, dict[str, Any]], list[Edge]]:
    folder = folder or graph_dir()
    if not (folder / "edges.jsonl").exists():
        raise FileNotFoundError(f"No graph in {folder}. Run: python -m scripts.build_graph")
    nodes = {}
    for line in (folder / "nodes.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            d = json.loads(line)
            nodes[d.pop("id")] = d
    edges = [Edge.model_validate_json(x) for x in (folder / "edges.jsonl").read_text(encoding="utf-8").splitlines() if x]
    return nodes, edges


def to_networkx(nodes: dict[str, dict[str, Any]], edges: list[Edge]) -> Any:
    import networkx as nx

    g = nx.MultiDiGraph()
    for k, v in nodes.items():
        g.add_node(k, **v)
    for e in edges:
        g.add_edge(e.src, e.dst, key=e.type, type=e.type, **e.meta)
    return g
