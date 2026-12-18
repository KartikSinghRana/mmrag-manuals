"""Graph report: counts, coverage, unresolved references, 5 subgraph pictures.

    python -m scripts.graph_report      # -> results/graph_report.md/.json, results/figures/graph_*.png

Also a structural check on the DEV split: starting graph_expand from each question's gold
evidence (advisories removed), are the required advisories reached? This tests the graph
alone, independent of retrieval.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

from mmrag.common.env import setup

COLORS = {"procedure_step": "#4C72B0", "warning": "#C44E52", "paragraph": "#8C8C8C", "figure": "#55A868",
          "table": "#DD8452", "table_row": "#F0B27A", "caption": "#A1D99B", "section": "#CCCCCC",
          "procedure": "#1F3A93", "entity": "#8172B3", "section_heading": "#DDDDDD"}


def draw(g: Any, center: str, title: str, path: Any, store: Any, radius: int = 1, max_nodes: int = 24) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    und = g.to_undirected(as_view=True)
    keep = [center]
    for n in nx.single_source_shortest_path_length(und, center, cutoff=radius):
        if n != center and len(keep) < max_nodes:
            keep.append(n)
    sub = g.subgraph(keep)
    pos = nx.spring_layout(sub, seed=7, k=1.2)
    fig, ax = plt.subplots(figsize=(13, 9))
    kinds = [sub.nodes[n].get("type", sub.nodes[n].get("kind", "")) for n in sub]
    nx.draw_networkx_nodes(sub, pos, node_color=[COLORS.get(k, "#999999") for k in kinds],
                           node_size=[900 if n == center else 420 for n in sub], ax=ax)

    def label(n: str) -> str:
        if n.startswith("sec:"):
            return "§ " + n.split(" > ")[-1][:28]
        if n.startswith(("ent:", "proc:")):
            return n[:30]
        e = store.by_id.get(n)
        txt = (e.figure_label or e.text) if e is not None else n
        return f"{n.split('-', 2)[-1]}\n{' '.join(txt.split())[:30]}"

    nx.draw_networkx_labels(sub, pos, {n: label(n) for n in sub}, font_size=7, ax=ax)
    nx.draw_networkx_edges(sub, pos, ax=ax, arrows=True, arrowsize=12, edge_color="#666666", alpha=0.7)
    nx.draw_networkx_edge_labels(sub, pos, {(u, v): d["type"] for u, v, d in sub.edges(data=True)},
                                 font_size=6, ax=ax)
    present = sorted(set(kinds))
    for k in present:
        ax.scatter([], [], c=COLORS.get(k, "#999999"), label=k)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common import config
    from mmrag.graph.expand import GraphIndex, graph_expand
    from mmrag.graph.io import load, to_networkx
    from mmrag.parsing.store import ElementStore

    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    nodes, edges = load()
    store = ElementStore(descriptions=False)
    gi = GraphIndex(nodes, edges)
    cfg = config.load("graph")["expand"]
    rep: dict[str, Any] = {
        "nodes_by_kind": dict(Counter(v.get("kind") for v in nodes.values())),
        "edges_by_type": dict(sorted(Counter(e.type for e in edges).items())),
        "edges_by_rule": dict(sorted(Counter(f"{e.type}/{e.meta.get('rule')}" for e in edges).items())),
    }
    warns = [e for e in store.elements if e.type == "warning"]
    content_cov = sum(1 for w in warns if any(not s.startswith("sec:") for s in gi.inn[w.id].get("HAS_WARNING", [])))
    rep["advisories"] = {"total": len(warns), "linked_to_content": content_cov,
                         "linked_to_section_only": len(warns) - content_cov,
                         "in_numbered_procedure": sum(1 for w in warns if w.procedure_id)}
    procs = [n for n, v in nodes.items() if v.get("kind") == "procedure"]
    rep["procedures"] = {"total": len(procs),
                         "with_advisory": sum(1 for p in procs if gi.out[p].get("HAS_WARNING")),
                         "citing_a_table_or_figure": sum(1 for p in procs if any(gi.out[s].get("REFERENCES")
                                                                               for s in gi.steps.get(p, [])))}
    # unresolved references: anything find_refs saw that got no REFERENCES edge
    from mmrag.graph.refs import build_resolver, find_refs

    resolver = build_resolver(store.elements)
    unresolved = [(e.id, f"{r.kind} {r.label}") for e in store.elements if e.type in ("paragraph", "procedure_step", "warning")
                  for r in find_refs(e.text) if not resolver.resolve(e.doc_id, r)]
    rep["references"] = {"edges": rep["edges_by_type"].get("REFERENCES", 0), "unresolved": unresolved}
    ents = {n: gi.degree.get(n, 0) for n, v in nodes.items() if v.get("kind") == "entity"}
    docs_of: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        if e.type in ("MENTIONS", "SPECIFIES") and e.dst in ents:
            docs_of[e.dst].add(e.src[:3])
    bridge_ok = [n for n, d in ents.items() if 1 < d <= int(cfg["entity_max_degree"])]
    rep["entities"] = {"total": len(ents), "usable_as_bridge": len(bridge_ok),
                       "cross_document": sum(1 for n in ents if len(docs_of[n]) > 1),
                       "cross_document_bridges": sum(1 for n in bridge_ok if len(docs_of[n]) > 1),
                       "top_degree": Counter(ents).most_common(10)}

    # structural warning reachability on dev (gold evidence minus advisories as seeds)
    qa = [json.loads(x) for x in config.path("eval/qa.jsonl").read_text(encoding="utf-8").splitlines() if x]
    rows = []
    for q in qa:
        if q["split"] != "dev" or not q["required_warning_ids"]:
            continue
        seeds = [i for i in q["gold_evidence_ids"] if i not in set(q["required_warning_ids"])
                 and nodes.get(i, {}).get("type") != "warning"]
        exp = graph_expand(gi, seeds, cfg)
        got = set(exp.warnings) | set(seeds)
        req = set(q["required_warning_ids"])
        rows.append({"id": q["id"], "required": len(req), "reached": len(req & got),
                     "added": len(exp.added), "warnings_added": len(exp.warnings)})
    rep["dev_warning_reachability"] = {
        "questions": len(rows),
        "required": sum(r["required"] for r in rows), "reached": sum(r["reached"] for r in rows),
        "per_question": rows,
    }

    # five subgraphs, picked by rule
    g = to_networkx(nodes, edges)
    figs = config.path("results/figures")
    figs.mkdir(parents=True, exist_ok=True)
    picks: list[tuple[str, str, int]] = []
    with_adv = [p for p in procs if gi.out[p].get("HAS_WARNING")]
    if with_adv:
        p = max(with_adv, key=lambda p: (len(gi.steps.get(p, [])), p))
        picks.append((p, f"Procedure with an attached advisory: {p} ({nodes[p].get('title')})", 1))
    lead = sorted({e.dst for e in edges if e.meta.get("rule") == "advisory_lead_in"})
    if lead:
        picks.append((lead[0], f"Advisory that introduces a list: {lead[0]}", 1))
    cited = sorted({e.src for e in edges if e.meta.get("rule") in ("table_cited_by_procedure", "table_cited_in_section")})
    if cited:
        t = max(cited, key=lambda n: (len(gi.inn[n].get("REFERENCES", [])), n))
        picks.append((t, f"Most-cited table and what it specifies: {t}", 1))
    figs_ref = [n for n, v in nodes.items() if v.get("type") == "figure"]
    if figs_ref:
        f = max(figs_ref, key=lambda n: (len(gi.inn[n].get("REFERENCES", [])), n))
        picks.append((f, f"Most-cited figure: {f}", 1))
    cross = sorted((n for n in bridge_ok if len(docs_of[n]) == 3), key=lambda n: (-ents[n], n))
    if cross:
        picks.append((cross[0], f"Entity linking all three handbooks: {cross[0]}", 1))
    rep["subgraphs"] = []
    for i, (center, title, radius) in enumerate(picks, 1):
        out = figs / f"graph_{i}.png"
        draw(g, center, title, out, store, radius=radius)
        rep["subgraphs"].append({"file": f"results/figures/{out.name}", "center": center, "title": title})

    config.path("results/graph_report.json").write_text(json.dumps(rep, indent=1, default=list) + "\n", encoding="utf-8")
    L = ["# Graph report", "", "Generated by `python -m scripts.graph_report` from `data/graph/` (built by `python -m scripts.build_graph`).", "",
         "## Nodes", "", "| Kind | Count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(rep["nodes_by_kind"].items())]
    L += ["", "## Edges by type and rule", "", "| Edge type / rule | Count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in rep["edges_by_rule"].items()]
    a, p, en, r = rep["advisories"], rep["procedures"], rep["entities"], rep["dev_warning_reachability"]
    L += ["", "## Coverage", "",
          f"- Advisories: {a['total']}. {a['linked_to_content']} are linked to at least one content element (step, paragraph, table or figure); "
          f"{a['linked_to_section_only']} only to their section. {a['in_numbered_procedure']} sit in a numbered procedure.",
          f"- Procedures: {p['total']}; {p['with_advisory']} have an attached advisory; {p['citing_a_table_or_figure']} have a step that cites a figure or table.",
          f"- References: {rep['references']['edges']} REFERENCES edges; unresolved: "
          + (", ".join(f"{i} ({lab})" for i, lab in rep["references"]["unresolved"]) or "none") + ".",
          f"- Entities: {en['total']} ({en['usable_as_bridge']} usable as bridges, degree 2–{cfg['entity_max_degree']}); "
          f"{en['cross_document']} occur in more than one handbook ({en['cross_document_bridges']} of the bridges).",
          "", "## Dev check: are required advisories reachable from the gold evidence?", "",
          f"Seeds = gold evidence minus advisories; `graph_expand` with the configured settings. "
          f"{r['reached']} of {r['required']} required advisories reached over {r['questions']} dev questions that need one.", "",
          "| Question | Required | Reached | Added elements | Advisories added |", "|---|---|---|---|---|"]
    L += [f"| {x['id']} | {x['required']} | {x['reached']} | {x['added']} | {x['warnings_added']} |" for x in r["per_question"]]
    L += ["", "## Subgraphs", ""]
    L += [f"- `{s['file']}`: {s['title']}" for s in rep["subgraphs"]]
    L.append("")
    config.path("results/graph_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
