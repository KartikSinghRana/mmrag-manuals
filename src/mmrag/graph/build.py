"""Build the procedure-aware graph from the element store. One rule extractor per edge type.

Nodes: every element, plus section nodes ("sec:<doc>:<path>"), procedure nodes
("proc:<procedure_id>") and entity nodes ("ent:<name>").

Edges (src -> dst):
  PART_OF      element -> section; section -> parent section; step -> procedure;
               procedure -> section; row -> table; table -> enclosing figure;
               list paragraph -> the advisory whose lead-in ends with ":"
  NEXT_STEP    step n -> step n+1 of the same procedure
  HAS_WARNING  procedure/step/section/neighbouring content -> advisory
  REFERENCES   paragraph/step/advisory -> the figure or table it cites ("[Figure 9-20]")
  CAPTION_OF   caption -> figure/table
  SPECIFIES    table row -> entity it gives values for; table -> the procedure (if a step
               cites it) or else the section that cites it
  MENTIONS     paragraph/step/advisory/caption/figure -> entity

Every edge records `meta.rule` (which rule made it); all edges are rule-made (method "rule").
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from mmrag.common.schemas import Edge
from mmrag.graph.entities import TermVocabulary, element_entities
from mmrag.graph.refs import build_resolver, find_refs

log = logging.getLogger(__name__)

CONTENT = ("paragraph", "procedure_step", "table", "figure")  # what an advisory can cover


def sec_id(doc: str, path: list[str]) -> str:
    return f"sec:{doc}:{' > '.join(path)}"


class GraphBuilder:
    def __init__(self, elements: list[Any], cfg: dict[str, Any]) -> None:
        self.els = sorted(elements, key=lambda e: (e.doc_id, e.order))
        self.by_id = {e.id: e for e in self.els}
        self.cfg = cfg
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[Edge] = []
        self._seen: set[tuple[str, str, str]] = set()

    def node(self, nid: str, **attrs: Any) -> None:
        self.nodes.setdefault(nid, attrs)

    def edge(self, src: str, dst: str, etype: str, rule: str, **meta: Any) -> None:
        if src == dst or (src, dst, etype) in self._seen:
            return
        self._seen.add((src, dst, etype))
        self.edges.append(Edge(src=src, dst=dst, type=etype, meta={"rule": rule, **meta}))  # type: ignore[arg-type]

    # ---- rules ---------------------------------------------------------------
    def elements_and_sections(self) -> None:
        for e in self.els:
            self.node(e.id, kind="element", type=e.type, doc=e.doc_id, page=e.page)
            path = e.section_path
            for i in range(1, len(path) + 1):
                sid = sec_id(e.doc_id, path[:i])
                self.node(sid, kind="section", doc=e.doc_id, title=path[i - 1], level=i)
                if i > 1:
                    self.edge(sid, sec_id(e.doc_id, path[: i - 1]), "PART_OF", "section_parent")
            if path and e.type not in ("procedure_step", "table_row"):
                self.edge(e.id, sec_id(e.doc_id, path), "PART_OF", "element_in_section")

    def procedures(self) -> None:
        steps: dict[str, list[Any]] = defaultdict(list)
        for e in self.els:
            if e.type == "procedure_step" and e.procedure_id:
                steps[e.procedure_id].append(e)
        for pid, ss in steps.items():
            ss.sort(key=lambda e: e.order)
            proc = f"proc:{pid}"
            first = ss[0]
            self.node(proc, kind="procedure", doc=first.doc_id, page=first.page, n_steps=len(ss),
                      title=first.section_path[-1] if first.section_path else pid)
            if first.section_path:
                self.edge(proc, sec_id(first.doc_id, first.section_path), "PART_OF", "procedure_in_section")
            for a, b in zip(ss, ss[1:]):
                self.edge(a.id, b.id, "NEXT_STEP", "consecutive_steps")
            for s in ss:
                self.edge(s.id, proc, "PART_OF", "step_in_procedure")
        self._steps = steps

    def tables_and_captions(self) -> None:
        for e in self.els:
            if e.type == "table_row" and e.table_id:
                self.edge(e.id, e.table_id, "PART_OF", "row_in_table")
            if e.type == "table" and e.meta.get("part_of_figure"):
                self.edge(e.id, e.meta["part_of_figure"], "PART_OF", "table_in_figure")
            if e.type == "caption" and e.meta.get("caption_of") in self.by_id:
                self.edge(e.id, e.meta["caption_of"], "CAPTION_OF", "linked_caption")

    def references(self) -> None:
        resolver = build_resolver(self.els)
        self.unresolved: list[tuple[str, str]] = []
        for e in self.els:
            if e.type not in ("paragraph", "procedure_step", "warning"):
                continue
            for ref in find_refs(e.text):
                tgt = resolver.resolve(e.doc_id, ref)
                if tgt:
                    self.edge(e.id, tgt, "REFERENCES", "explicit_reference", label=f"{ref.kind} {ref.label}")
                else:
                    self.unresolved.append((e.id, f"{ref.kind} {ref.label}"))

    def warnings(self) -> None:
        c = self.cfg["has_warning"]
        by_section: dict[tuple[str, tuple[str, ...]], list[Any]] = defaultdict(list)
        for e in self.els:
            if e.type in CONTENT or e.type == "warning":
                by_section[(e.doc_id, tuple(e.section_path))].append(e)
        for e in self.els:
            if e.type != "warning":
                continue
            # 1. procedure the parser attached it to (between steps, just before or just after)
            if e.procedure_id and e.procedure_id in self._steps:
                ss = self._steps[e.procedure_id]
                self.edge(f"proc:{e.procedure_id}", e.id, "HAS_WARNING", "procedure_advisory",
                          position=e.meta.get("advisory_position"))
                # the step before it (a note on that step) and the step after it (an
                # advisory that precedes the step it protects); FAA text does both
                before = [s for s in ss if s.order < e.order]
                after = [s for s in ss if s.order > e.order]
                for anchor in ([before[-1]] if before else []) + ([after[0]] if after else []):
                    self.edge(anchor.id, e.id, "HAS_WARNING", "step_advisory")
            # 2. its section
            if e.section_path:
                self.edge(sec_id(e.doc_id, e.section_path), e.id, "HAS_WARNING", "section_advisory")
            # 3. neighbouring content in the same section (prose procedures)
            sec = [x for x in by_section[(e.doc_id, tuple(e.section_path))] if x.type != "warning"]
            prev = [x for x in sec if x.order < e.order][-int(c["window_before"]):] if c["window_before"] else []
            nxt = [x for x in sec if x.order > e.order][: int(c["window_after"])]
            for x in prev + nxt:
                self.edge(x.id, e.id, "HAS_WARNING", "neighbour_advisory")
            # 4. "accomplish the following before ...:" owns the list that follows
            if e.text.rstrip().endswith(":"):
                following = [x for x in self.els if x.doc_id == e.doc_id and x.order > e.order][: int(c["lead_in_max_items"]) + 1]
                for x in following:
                    if x.type != "paragraph" or x.section_path != e.section_path:
                        break
                    self.edge(x.id, e.id, "PART_OF", "advisory_lead_in")
                    self.edge(x.id, e.id, "HAS_WARNING", "advisory_lead_in")

    def entities(self) -> None:
        c = self.cfg["entities"]
        content = [e for e in self.els if e.type in ("paragraph", "procedure_step", "warning", "caption",
                                                     "figure", "table_row")]
        texts = [e.text + " " + (e.meta.get("inner_text") or "") for e in content]
        heads = [e.text for e in self.els if e.type == "section_heading"]
        self.vocab = TermVocabulary.from_headings(heads, texts, int(c["min_df"]), int(c["max_df"]),
                                                  int(c.get("max_words", 3)))
        for e in content:
            for ent in sorted(element_entities(e, self.vocab)):
                nid = f"ent:{ent}"
                self.node(nid, kind="entity", name=ent)
                if e.type == "table_row":
                    self.edge(e.id, nid, "SPECIFIES", "row_specifies_entity")
                else:
                    self.edge(e.id, nid, "MENTIONS", "entity_mention")
        # a cited table specifies values for the section that cites it, and for the
        # procedure when the citing element is a step
        for ed in list(self.edges):
            if ed.type != "REFERENCES":
                continue
            src, tgt = self.by_id[ed.src], self.by_id.get(ed.dst)
            if tgt is None or tgt.type != "table":
                continue
            if src.type == "procedure_step" and src.procedure_id:
                self.edge(tgt.id, f"proc:{src.procedure_id}", "SPECIFIES", "table_cited_by_procedure")
            elif src.section_path:
                self.edge(tgt.id, sec_id(src.doc_id, src.section_path), "SPECIFIES", "table_cited_in_section")

    def build(self) -> tuple[dict[str, dict[str, Any]], list[Edge]]:
        self.elements_and_sections()
        self.procedures()
        self.tables_and_captions()
        self.references()
        self.warnings()
        self.entities()
        log.info("Graph: %d nodes, %d edges", len(self.nodes), len(self.edges))
        return self.nodes, self.edges


def build_graph(elements: list[Any], cfg: dict[str, Any]) -> GraphBuilder:
    b = GraphBuilder(elements, cfg)
    b.build()
    return b
