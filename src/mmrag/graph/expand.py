"""graph_expand: grow a set of retrieved seed elements along the procedure-aware graph.

For each seed, in rank order:
  1. advisories (always, never cut by the budget): HAS_WARNING edges into the seed's
     element, its procedure and its section; the advisory a list item belongs to; and the
     list items of a seed advisory that ends in ":";
  2. procedure context: the whole procedure of a seed step if it is short, otherwise a
     window of steps around it (NEXT_STEP order);
  3. references: figures/tables the seed cites, the whole table of a seed row, and for a
     seed figure/table/row the paragraphs that cite it;
  4. entity bridges: elements in other sections that share a rare entity with the seed
     (MENTIONS/SPECIFIES, degree <= entity_max_degree), scored by summed 1/log(1+degree).

Steps 2-4 stop at `max_added` elements. Only retrievable element types are returned
(a caption maps to its figure; headings, sections and entities are never returned).
Every added id carries a reason "<rule> from <seed>" for the trace.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from mmrag.common.schemas import Edge

RETURNABLE = frozenset({"paragraph", "procedure_step", "warning", "table", "table_row", "figure"})


@dataclass
class Expansion:
    added: list[str] = field(default_factory=list)  # non-advisory elements, priority order
    warnings: list[str] = field(default_factory=list)  # advisories that must reach the generator
    reasons: dict[str, str] = field(default_factory=dict)


class GraphIndex:
    def __init__(self, nodes: dict[str, dict[str, Any]], edges: list[Edge]) -> None:
        self.nodes = nodes
        self.out: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.inn: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for e in edges:
            self.out[e.src][e.type].append(e.dst)
            self.inn[e.dst][e.type].append(e.src)
        self.degree = {n: len(self.inn[n].get("MENTIONS", [])) + len(self.inn[n].get("SPECIFIES", []))
                       for n, v in nodes.items() if v.get("kind") == "entity"}
        # procedure -> ordered steps
        self.steps: dict[str, list[str]] = {}
        for n, v in nodes.items():
            if v.get("kind") == "procedure":
                ss = list(self.inn[n].get("PART_OF", []))
                first = [s for s in ss if not self.inn[s].get("NEXT_STEP")]
                order: list[str] = []
                cur = first[0] if first else (ss[0] if ss else None)
                while cur is not None and cur not in order:
                    order.append(cur)
                    nxt = self.out[cur].get("NEXT_STEP", [])
                    cur = nxt[0] if nxt else None
                self.steps[n] = order

    @classmethod
    def load(cls) -> GraphIndex:
        from mmrag.graph.io import load

        return cls(*load())

    def type_of(self, nid: str) -> str:
        return self.nodes.get(nid, {}).get("type", self.nodes.get(nid, {}).get("kind", ""))

    def returnable(self, nid: str) -> str | None:
        t = self.type_of(nid)
        if t in RETURNABLE:
            return nid
        if t == "caption":
            tgt = self.out[nid].get("CAPTION_OF", [])
            return tgt[0] if tgt else None
        return None

    def section_of(self, nid: str) -> str | None:
        for p in self.out[nid].get("PART_OF", []):
            if p.startswith("sec:"):
                return p
            if p.startswith("proc:"):
                return self.section_of(p)
            if self.type_of(p) == "table":  # a row: its table's section
                return self.section_of(p)
        return None

    def procedure_of(self, nid: str) -> str | None:
        return next((p for p in self.out[nid].get("PART_OF", []) if p.startswith("proc:")), None)

    # ---- per-seed rules ------------------------------------------------------
    def advisories_for(self, seed: str, section: bool = True) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        sources = [(seed, "element")]
        proc = self.procedure_of(seed)
        if proc:
            sources.append((proc, "procedure"))
        sec = self.section_of(seed) if section else None
        if sec:
            sources.append((sec, "section"))
        for src, why in sources:
            for w in self.out[src].get("HAS_WARNING", []):
                out.append((w, f"{why} advisory"))
        if self.type_of(seed) == "warning":  # a lead-in advisory owns its list
            for item in self.inn[seed].get("PART_OF", []):
                out.append((item, "lead-in list item"))
        return out

    def procedure_context(self, seed: str, cfg: dict[str, Any]) -> list[str]:
        proc = self.procedure_of(seed)
        if not proc or self.type_of(seed) != "procedure_step":
            return []
        ss = self.steps.get(proc, [])
        if len(ss) <= int(cfg["procedure_max_steps"]):
            return [s for s in ss if s != seed]
        i = ss.index(seed) if seed in ss else 0
        w = int(cfg["step_window"])
        return [s for s in ss[max(0, i - w): i + w + 1] if s != seed]

    def reference_context(self, seed: str, cfg: dict[str, Any]) -> list[tuple[str, str]]:
        out = [(t, "cited by seed") for t in self.out[seed].get("REFERENCES", [])[: int(cfg["max_references"])]]
        if self.type_of(seed) == "table_row":  # the whole table: neighbouring rows answer range questions
            out += [(t, "table of seed row") for t in self.out[seed].get("PART_OF", []) if self.type_of(t) == "table"]
        targets = [seed]
        if self.type_of(seed) == "table_row":
            targets += [p for p in self.out[seed].get("PART_OF", []) if self.type_of(p) == "table"]
        referrers: list[str] = []
        for t in targets:
            referrers += self.inn[t].get("REFERENCES", [])
        out += [(r, "cites seed") for r in referrers[: int(cfg["max_referrers"])]]
        return out

    def entity_bridges(self, seed: str, cfg: dict[str, Any]) -> list[str]:
        ents = [e for e in self.out[seed].get("MENTIONS", []) + self.out[seed].get("SPECIFIES", [])
                if 1 < self.degree.get(e, 0) <= int(cfg["entity_max_degree"])]
        if not ents:
            return []
        sec = self.section_of(seed)
        score: dict[str, float] = defaultdict(float)
        for ent in ents:
            w = 1.0 / math.log(1 + self.degree[ent])
            for other in self.inn[ent].get("MENTIONS", []) + self.inn[ent].get("SPECIFIES", []):
                r = self.returnable(other)
                if r and r != seed and self.section_of(r) != sec:
                    score[r] += w
        ranked = sorted(score, key=lambda k: (-score[k], k))
        return ranked[: int(cfg["entity_bridge_per_seed"])]


def graph_expand(g: GraphIndex, seeds: list[str], cfg: dict[str, Any]) -> Expansion:
    exp = Expansion()
    seen = set(seeds)
    budget = int(cfg["max_added"])

    def add(nid: str | None, reason: str) -> None:
        r = g.returnable(nid) if nid else None
        if r is None or r in seen:
            return
        if g.type_of(r) == "warning":
            exp.warnings.append(r)
        elif len(exp.added) < budget:
            exp.added.append(r)
        else:
            return
        seen.add(r)
        exp.reasons[r] = reason

    for seed in seeds:
        for w, why in g.advisories_for(seed):
            add(w, f"{why} of {seed}")
    for seed in seeds:
        for s in g.procedure_context(seed, cfg):
            add(s, f"same procedure as {seed}")
        for t, why in g.reference_context(seed, cfg):
            add(t, f"{why} {seed}")
    for seed in seeds:
        for b in g.entity_bridges(seed, cfg):
            add(b, f"shares an entity with {seed}")
    # advisories of what was added (a cited table's caution, a bridged step's procedure);
    # not their whole section, which may be unrelated to the question
    for nid in list(exp.added):
        for w, why in g.advisories_for(nid, section=False):
            add(w, f"{why} of {nid}")
    return exp
