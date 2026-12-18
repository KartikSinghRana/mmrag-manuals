"""Rule-based entity extraction for MENTIONS / SPECIFIES edges.

Two sources, both deterministic:
1. **Patterns** for identifiers that recur across the handbooks: hardware part numbers
   (AN818, MS20426, NAS1097), military specifications (MIL-H-5606), aluminum alloy tempers
   (2024-T3) and extinguishing agents (Halon 1301).
2. **A term vocabulary from section headings.** The handbooks title their sections with the
   component or process they describe ("Flareless Fittings", "Torque Wrenches"). Heading
   phrases of 1-3 words become terms if they are not generic and occur in between `min_df`
   and `max_df` content elements; a term that is too rare links nothing and one that is too
   common links everything.

Entity node ids: "ent:<normalised name>", e.g. "ent:an818", "ent:flareless fitting".
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("part", re.compile(r"\b(AN|MS|NAS)[ -]?(\d{2,6})(?!\d)")),
    ("spec", re.compile(r"\b(MIL)-([A-Z]{1,3})-(\d{3,6})")),
    ("alloy", re.compile(r"\b(\d{4})-(T\d{1,4}|O|H\d{1,3})\b")),
    ("agent", re.compile(r"\b(Halon)\s+(\d{4})\b", re.IGNORECASE)),
]

# Words that make a heading generic: a term made only of these is dropped.
GENERIC = frozenset("""
general introduction overview description types type example examples summary purpose operation
operations system systems procedure procedures method methods inspection inspections repair repairs
installation removal maintenance test tests testing check checks requirements requirement
precautions safety theory principles principle construction design classification identification
use uses using other miscellaneous notes note caution warning solution problem part parts
function functions component components unit units data table figure chapter section basic
advantages disadvantages application applications materials material process processes
""".split())


def norm_term(text: str) -> str:
    t = re.sub(r"[^a-z0-9/ -]", " ", text.lower())
    return " ".join(t.split())


def pattern_entities(text: str) -> set[str]:
    out: set[str] = set()
    for kind, rx in PATTERNS:
        for m in rx.finditer(text):
            if kind == "part":
                out.add(f"{m.group(1)}{m.group(2)}".lower())
            elif kind == "spec":
                out.add(f"mil-{m.group(2)}-{m.group(3)}".lower())
            elif kind == "alloy":
                out.add(f"{m.group(1)}-{m.group(2)}".lower())
            else:
                out.add(f"halon {m.group(2)}")
    return out


def _singular(t: str) -> str:
    w = t.split()
    last = w[-1]
    if len(last) > 4 and last.endswith("ies"):
        last = last[:-3] + "y"
    elif len(last) > 4 and last.endswith(("ches", "shes", "sses", "xes")):
        last = last[:-2]
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        last = last[:-1]
    return " ".join(w[:-1] + [last])


class TermVocabulary:
    """Heading-derived terms with one compiled matcher."""

    def __init__(self, terms: Iterable[str]) -> None:
        self.terms = sorted(set(terms), key=lambda t: (-len(t), t))
        alts = "|".join(re.escape(t) for t in self.terms) or r"(?!x)x"
        # plural/singular tolerant: optional s/es/ies handled by matching the singular stem
        self._rx = re.compile(rf"\b({alts})(?:s|es)?\b")

    def find(self, text: str) -> set[str]:
        return set(self._rx.findall(norm_term(text))) if self.terms else set()

    @classmethod
    def from_headings(cls, headings: Iterable[str], texts: list[str], min_df: int, max_df: int,
                      max_words: int = 3, min_chars: int = 4) -> TermVocabulary:
        cands: set[str] = set()
        for h in headings:
            t = norm_term(h)
            words = t.split()
            if not (1 <= len(words) <= max_words) or len(t) < min_chars:
                continue
            if all(w in GENERIC for w in words) or any(ch.isdigit() for ch in words[0]):
                continue
            cands.add(_singular(t))
        probe = cls(cands)
        df: Counter[str] = Counter()
        for x in texts:
            df.update(probe.find(x))
        return cls(t for t in cands if min_df <= df[t] <= max_df)


def element_entities(e: Any, vocab: TermVocabulary) -> set[str]:
    text = e.text + " " + (e.meta.get("inner_text") or "")
    return pattern_entities(text) | vocab.find(text)
