"""QA split and quote folding used by eval/link_gold.py."""

from __future__ import annotations

from collections import Counter

from eval.link_gold import stratified_split
from mmrag.common.text import fold


def test_stratified_split_is_proportional_and_deterministic():
    mix = {"text": 35, "table": 28, "figure": 22, "multihop": 20, "warning": 22, "unanswerable": 23}
    recs = [{"id": f"{t}-{i:03d}", "type": t} for t, n in mix.items() for i in range(n)]
    stratified_split(recs, 30, seed=7)
    dev = Counter(r["type"] for r in recs if r["split"] == "dev")
    assert sum(dev.values()) == 30
    for t, n in mix.items():
        assert abs(dev[t] - 30 * n / 150) < 1  # proportional allocation (largest remainder)
    again = [{"id": r["id"], "type": r["type"]} for r in recs]
    stratified_split(again, 30, seed=7)
    assert [r["split"] for r in again] == [r["split"] for r in recs]


def test_fold_matches_across_pdf_typography():
    page_text = "Mark each hole with a small drill bit ( 1 /16-inch recommended) to check"
    quote = "mark each hole with a small drill bit (1/16-inch recommended)"
    assert fold(quote) in fold(page_text)
    assert fold("Torque: 30–40 in-lb") == fold("Torque: 30-40 in-lb")
    assert fold("“Caution”: don’t") == fold('"Caution": don\'t')


def test_unquoted_hash_is_reported():
    from eval.link_gold import unquoted_hash

    src = 'questions:\n- id: x\n  answer: A #12 drill\n  notes: "uses #30"\n'
    probs = unquoted_hash(src)
    assert len(probs) == 1 and "line 3" in probs[0]
