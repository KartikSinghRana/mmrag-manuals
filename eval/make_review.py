"""Write eval/REVIEW_ME.md: a fixed random sample of 25 QA records with their evidence,
plus the records the author is unsure about.

    python -m eval.make_review

The sample is stratified by question type with a fixed seed and saved to
eval/review_sample.json. Judge calibration (Phase 8) scores exactly these 25 questions,
so the human review and the judge-agreement numbers refer to the same set.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from mmrag.common.env import setup

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261219
N = 25

# Records where the author made an interpretation or a judgement call; listed so the
# reviewer looks at them even when they are not in the random sample.
UNSURE: dict[str, str] = {
    "fig-020": "Which corner angle goes with which seat angle is read from the drawing layout; the figure labels are not paired in text.",
    "fig-010": "'First marking within 3 inches of each end' is my reading of the '3 inches max' labels in Figure 9-124.",
    "fig-011": "That wires closer than 3/8 inch need a grommet is inferred from panels B and C of Figure 9-139 (labels only).",
    "fig-004": "25% MAC is computed from the figure ((945-900)/180); the figure prints only the inch values.",
    "mh-001": "25 gallons is computed (150 lb / 6 lb/gal); the corpus does not print it.",
    "mh-008": "5/16 inch is computed (2.5 x 1/8); the corpus states only '2 1/2 rivet diameters'.",
    "mh-014": "Cross-document: 30B lists grade 115 as purple, 31B lists 82UL as purple. Both are in the corpus; is the question fair?",
    "warn-006": "Cross-document: the extinguisher chart is in 30B, the magnesium warning in 31B. The question does not name magnesium extinguishing agents explicitly.",
    "warn-017": "The WARNING element holds only the lead-in sentence; the precaution items are separate paragraphs, so warning recall depends on retrieving the lead-in.",
    "warn-001": "Rewritten after review: the p359 sleeve-presetting turns (1 to 1-1/6) are a different step from installation (1/6 + 1/6 turn).",
    "un-002": "Near-miss: the Rotax TBO table (32B p435) must not be used for an O-360 answer.",
    "un-004": "Near-miss: brake wear indicators are described generally (31B p775, p780), with no A320 value.",
    "un-013": "Near-miss: MIL-H-5606 colour is given (red), and 'some synthetic fluids are purple or green'; 87257 is not mentioned.",
    "un-019": "Near-miss: chromic acid contact times (30B p343, 5 to 20 minutes) exist for a different treatment.",
    "un-015": "Replaced after the dev run: the earlier question (magnetic chip detector on a turbine engine) was partly answerable; the term check had missed the plural 'chip detectors'. Near-miss: 32B p415 describes hot section inspection in general.",
    "un-020": "Near-miss: propeller dynamic balancing with an analyzer (32B p311-312) is covered; helicopter rotor balancing is not.",
}


def _alloc(counts: dict[str, int], n: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {t: n * c / total for t, c in counts.items()}
    out = {t: int(v) for t, v in exact.items()}
    for t in sorted(exact, key=lambda t: (-(exact[t] - out[t]), t))[: n - sum(out.values())]:
        out[t] += 1
    return out


def sample(records: list[dict[str, Any]], n: int = N, seed: int = SEED) -> list[str]:
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r["id"])
    alloc = _alloc({t: len(v) for t, v in by_type.items()}, n)
    rng = random.Random(seed)
    picked: list[str] = []
    for t in sorted(by_type):
        picked += rng.sample(sorted(by_type[t]), alloc[t])
    return sorted(picked)


def main(argv: list[str] | None = None) -> int:
    setup()
    from mmrag.parsing.store import ElementStore

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qa", default=str(ROOT / "eval" / "qa.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "REVIEW_ME.md"))
    a = ap.parse_args(argv)

    records = [json.loads(line) for line in Path(a.qa).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {r["id"]: r for r in records}
    ids = sample(records)
    (ROOT / "eval" / "review_sample.json").write_text(
        json.dumps({"seed": SEED, "n": N, "ids": ids}, indent=2) + "\n", encoding="utf-8")

    store = ElementStore(descriptions=False)
    pages = json.loads((ROOT / "data" / "parsed" / "pages.json").read_text(encoding="utf-8"))

    def printed(doc: str, page: int) -> str:
        return pages.get(doc, {}).get("printed_page", {}).get(str(page), "?")

    def evidence_block(r: dict[str, Any]) -> list[str]:
        out = []
        for eid in r["gold_evidence_ids"]:
            e = store.by_id[eid]
            if e.type == "table" and any(x.startswith(eid + "-row") for x in r["gold_evidence_ids"]):
                continue  # the row is shown; its table id is listed in the record
            text = e.text if e.type != "figure" else f"{e.text} || labels: {e.meta.get('inner_text', '')}"
            text = " ".join(text.split())
            if len(text) > 600:
                text = text[:600] + " …"
            crop = f" — crop: `data/parsed/{e.image_path}`" if e.image_path else ""
            out.append(f"  - `{eid}` ({e.type}, {e.doc_id} PDF p{e.page} / printed {printed(e.doc_id, e.page)}){crop}  \n"
                       f"    > {text}")
        return out

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        counts[r["type"]][r["split"]] += 1

    L = ["# REVIEW_ME — QA set review", "",
         "This page is for reviewing the hand-written evaluation set (`eval/qa_source.yaml`, resolved into",
         "`eval/qa.jsonl` by `python -m eval.link_gold`). It was generated by `python -m eval.make_review`.", "",
         "## How to review", "",
         "For each question below, check that:",
         "1. the gold answer is correct and complete given the quoted evidence (and nothing outside it);",
         "2. the evidence really is where the answer comes from (PDF page = physical page; printed = page label);",
         "3. for warning questions, the required advisory is the one a technician must be told;",
         "4. for unanswerable questions, you agree the corpus does not answer it (see `eval/unanswerable_check.md`).", "",
         "Record problems by editing `eval/qa_source.yaml` and re-running `python -m eval.link_gold`, or",
         "by writing them under the question here. The same 25 questions are used for judge calibration",
         "(`eval/judge_calibration.jsonl`, Phase 8), where your 0/1/2 scores are compared with the LLM judge.", "",
         "## Set composition", "",
         "| Type | Dev | Test | Total |", "|---|---|---|---|"]
    for t in sorted(counts):
        L.append(f"| {t} | {counts[t]['dev']} | {counts[t]['test']} | {counts[t]['dev'] + counts[t]['test']} |")
    L.append(f"| **all** | {sum(c['dev'] for c in counts.values())} | {sum(c['test'] for c in counts.values())} | {len(records)} |")
    L += ["", f"Random sample: {N} questions, stratified by type, seed {SEED} (`eval/review_sample.json`).", ""]

    def render(r: dict[str, Any], why: str | None = None) -> list[str]:
        out = [f"### {r['id']} · {r['type']} · {r['split']}", "", f"**Q:** {r['question']}", "",
               f"**Gold answer:** {r['gold_answer']}", ""]
        if why:
            out += [f"**Why I am unsure:** {why}", ""]
        if r.get("gold_numeric_values"):
            out.append(f"- numeric values that must appear: {', '.join(r['gold_numeric_values'])}")
        if r.get("gold_figure_ids"):
            out.append(f"- gold figures: {', '.join(r['gold_figure_ids'])}")
        if r.get("required_warning_ids"):
            out.append(f"- required warnings: {', '.join(r['required_warning_ids'])}")
        if r.get("notes"):
            out.append(f"- author notes: {r['notes']}")
        if r["gold_evidence_ids"]:
            out.append("- evidence:")
            out += evidence_block(r)
        else:
            out.append("- evidence: none (unanswerable)")
        out += ["", "Reviewer: [ ] correct  [ ] needs a fix: ______", ""]
        return out

    L += ["## Random sample (25)", ""]
    for qid in ids:
        L += render(by_id[qid], UNSURE.get(qid))
    L += ["## Questions I am unsure about (not in the sample above)", ""]
    for qid, why in UNSURE.items():
        if qid not in ids:
            L += render(by_id[qid], why)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {a.out}: {len(ids)} sampled, {sum(1 for q in UNSURE if q not in ids)} more flagged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
