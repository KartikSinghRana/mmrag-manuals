"""Resolve the hand-written QA source to element ids, split it, and write eval/qa.jsonl.

    python -m eval.link_gold            # eval/qa_source.yaml -> eval/qa.jsonl + eval/link_report.md

The source (eval/qa_source.yaml) records each question with verbatim evidence quotes
and their pages, written from the rendered pages before any index existed (DECISIONS
D-007). Here each quote is matched against the element store:
- a quote matches an element on the stated page (or a neighbouring page for elements
  that continue across a page break) when its folded text contains the folded quote;
- of several matches the most specific wins (table_row > procedure_step/warning >
  paragraph/caption > table > figure), and a table row also adds its table, a caption
  adds its figure, so retrieving either counts as finding the evidence;
- figure labels ("Figure 9-20") resolve to the figure/table element with that label;
- required warnings are quotes that must resolve to `warning` elements.
Any quote that does not resolve is listed in the report and the run fails, so gold ids
never silently go missing after a re-parse.

The dev/test split is stratified by question type with a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from mmrag.common.env import setup

SPECIFICITY = {"table_row": 0, "procedure_step": 1, "warning": 1, "paragraph": 2, "caption": 2,
               "section_heading": 3, "table": 4, "figure": 5}


def _fold_el(e: Any) -> str:
    from mmrag.common.text import fold

    parts = [e.text]
    if e.type == "figure":
        parts.append(e.meta.get("inner_text", ""))
    return fold(" ".join(p for p in parts if p))


class Linker:
    def __init__(self) -> None:
        from mmrag.parsing.store import ElementStore

        self.store = ElementStore(descriptions=False)
        self.folded = {e.id: _fold_el(e) for e in self.store.elements}
        self.by_label: dict[tuple[str, str], str] = {}
        for e in self.store.elements:
            if e.type in ("figure", "table") and e.figure_label:
                self.by_label.setdefault((e.doc_id, e.figure_label), e.id)

    def candidates(self, doc_id: str, page: int) -> list[Any]:
        out = []
        for p in (page, page - 1, page + 1, page - 2):
            for e in self.store.by_page.get((doc_id, p), []):
                if p == page or e.meta.get("continued") or e.meta.get("extra_prov"):
                    out.append(e)
        return out

    def quote(self, doc_id: str, page: int, quote: str, want: str | None = None) -> list[str]:
        from mmrag.common.text import fold

        q = fold(quote)
        hits = [e for e in self.candidates(doc_id, page) if q and q in self.folded[e.id]]
        if want:
            hits = [e for e in hits if e.type == want]
        if not hits:
            return []
        best = min(hits, key=lambda e: (SPECIFICITY.get(e.type, 9), len(self.folded[e.id])))
        ids = [best.id]
        if best.type == "table_row" and best.table_id:
            ids.append(best.table_id)
        if best.type == "caption" and best.meta.get("caption_of"):
            ids.append(best.meta["caption_of"])
        return ids

    def label(self, doc_id: str, label: str) -> str | None:
        return self.by_label.get((doc_id, label))


def unquoted_hash(raw_text: str) -> list[str]:
    """A plain YAML scalar is cut at ' #' (comment), silently: 'a #12 drill' loads as 'a'.
    Free-text fields containing '#' must be quoted."""
    out = []
    for n, line in enumerate(raw_text.splitlines(), 1):
        m = re.match(r"^\s+(question|answer|notes): (.*)$", line)
        if m and m.group(2)[:1] not in ("\"", "'") and "#" in m.group(2):
            out.append(f"line {n}: unquoted '#' in {m.group(1)} (YAML would truncate it); quote the value")
    return out


def stratified_split(records: list[dict[str, Any]], n_dev: int, seed: int) -> None:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r)
    total = len(records)
    rng = random.Random(seed)
    dev: set[str] = set()
    # proportional allocation, largest remainders
    quotas = {t: n_dev * len(v) / total for t, v in by_type.items()}
    alloc = {t: int(q) for t, q in quotas.items()}
    for t in sorted(quotas, key=lambda t: quotas[t] - alloc[t], reverse=True)[: n_dev - sum(alloc.values())]:
        alloc[t] += 1
    for t in sorted(by_type):
        ids = sorted(r["id"] for r in by_type[t])
        dev.update(rng.sample(ids, alloc[t]))
    for r in records:
        r["split"] = "dev" if r["id"] in dev else "test"


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.common import config
    from mmrag.common.schemas import EvidenceQuote, QARecord

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="eval/qa_source.yaml")
    ap.add_argument("--out", default="eval/qa.jsonl")
    ap.add_argument("--n-dev", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--allow-unresolved", action="store_true")
    args = ap.parse_args(argv)

    raw_text = config.path(args.source).read_text(encoding="utf-8")
    src = yaml.safe_load(raw_text)
    linker = Linker()
    problems: list[str] = unquoted_hash(raw_text)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q in src["questions"]:
        qid = q["id"]
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen.add(qid)
        ev_ids: list[str] = []
        groups: list[list[str]] = []  # one per evidence quote / figure / required warning
        quotes = []
        for ev in q.get("evidence", []):
            doc_id, page = ev["doc"], int(ev["page"])
            quotes.append(EvidenceQuote(doc_id=doc_id, page=page, quote=ev["quote"]))
            ids = linker.quote(doc_id, page, ev["quote"])
            if not ids:
                problems.append(f"{qid}: evidence quote not found on {doc_id} p{page}: {ev['quote'][:80]!r}")
            ev_ids.extend(i for i in ids if i not in ev_ids)
            if ids:
                groups.append(list(ids))
        fig_ids = []
        for f in q.get("figures", []):
            fid = linker.label(f["doc"], f["label"])
            if fid is None:
                problems.append(f"{qid}: figure label not found: {f['doc']} {f['label']}")
            else:
                fig_ids.append(fid)
                if not any(fid in g for g in groups):
                    groups.append([fid])
                if fid not in ev_ids:
                    ev_ids.append(fid)
        warn_ids = []
        for w in q.get("required_warnings", []):
            ids = linker.quote(w["doc"], int(w["page"]), w["quote"], want="warning")
            if not ids:
                problems.append(f"{qid}: required warning not found on {w['doc']} p{w['page']}: {w['quote'][:80]!r}")
            else:
                warn_ids.append(ids[0])
                if not any(ids[0] in g for g in groups):
                    groups.append([ids[0]])
                if ids[0] not in ev_ids:
                    ev_ids.append(ids[0])
        if q["type"] != "unanswerable" and not ev_ids:
            problems.append(f"{qid}: answerable question without evidence")
        pages = sorted({f"{e.doc_id}:{e.page}" for e in quotes})
        rec = QARecord(
            id=qid, question=q["question"].strip(), gold_answer=str(q["answer"]).strip(), type=q["type"],
            evidence_quotes=quotes, gold_evidence_ids=ev_ids, gold_evidence_groups=groups, gold_pages=pages, gold_figure_ids=fig_ids,
            gold_numeric_values=[str(v) for v in q.get("numeric", [])], required_warning_ids=warn_ids,
            notes=q.get("notes", ""),
        )
        out.append(rec.model_dump())

    stratified_split(out, args.n_dev, args.seed)
    types = Counter(r["type"] for r in out)
    split_types = Counter((r["split"], r["type"]) for r in out)
    report = ["# Gold linking report", "", f"Source: `{args.source}`; {len(out)} questions.", "",
              "| Type | Total | Dev | Test |", "|---|---|---|---|"]
    for t in sorted(types):
        report.append(f"| {t} | {types[t]} | {split_types[('dev', t)]} | {split_types[('test', t)]} |")
    report += ["", f"Unresolved: {len(problems)}", ""] + [f"- {p}" for p in problems]
    config.path("eval/link_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    if problems and not args.allow_unresolved:
        print(f"\n{len(problems)} problem(s); eval/qa.jsonl NOT written.")
        return 1
    with open(config.path(args.out), "w", encoding="utf-8", newline="\n") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(out)} records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
