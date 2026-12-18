"""Numeric claim extraction and matching (Phase 7 verifier, Phase 8 numeric EM).

Every number that carries a unit in an answer must also appear, with an
equivalent unit, in at least one cited element. Matching is on normalized
strings: numbers lose thousands separators and trailing zeros, simple fractions
also match their decimal form, and unit spellings map to one canonical form
("inch-pounds", "in.-lb", "in-lbs" -> "in-lb"). No unit conversion is attempted:
the manual's own value must be quoted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from mmrag.common.text import normalize_fractions

# canonical unit -> spellings (matched case-insensitively unless noted)
UNIT_ALIASES: dict[str, list[str]] = {
    "in-lb": ["inch-pounds", "inch-pound", "inch pounds", "inch pound", "in.-lbs.", "in.-lbs", "in.-lb.", "in.-lb",
              "in-lbs", "in-lb", "in. lbs.", "in. lbs", "in. lb", "in lbs", "in lb", "in.-pounds", "lb-in", "lb-in."],
    "ft-lb": ["foot-pounds", "foot-pound", "foot pounds", "foot pound", "ft.-lbs.", "ft.-lbs", "ft.-lb.", "ft.-lb",
              "ft-lbs", "ft-lb", "ft. lbs.", "ft. lbs", "ft. lb", "ft lbs", "ft lb", "lb-ft"],
    "psi": ["psig", "psia", "psi", "p.s.i.", "pounds per square inch", "lb/in2", "lb/sq in"],
    "degF": ["°f", "º f", "°  f", "° f", "degrees fahrenheit", "degrees f", "deg f", "deg. f", "°fahrenheit"],
    "degC": ["°c", "° c", "degrees celsius", "degrees centigrade", "degrees c", "deg c", "deg. c"],
    "deg": ["degrees", "degree", "deg.", "deg", "°"],
    "in": ["inches", "inch", "in."],
    "ft": ["feet", "foot", "ft."],
    "mm": ["millimeters", "millimetres", "millimeter", "mm"],
    "cm": ["centimeters", "centimetres", "cm"],
    "m": ["meters", "metres", "meter"],
    "percent": ["percent", "per cent", "%"],
    "rpm": ["rpm", "r.p.m."],
    "gal": ["gallons", "gallon", "gal."],
    "qt": ["quarts", "quart", "qt."],
    "pt": ["pints", "pint"],
    "oz": ["ounces", "ounce", "oz."],
    "lb": ["pounds", "pound", "lbs.", "lbs", "lb."],
    "kg": ["kilograms", "kilogram", "kg"],
    "V": ["volts", "volt", "vdc", "vac", "v"],
    "A": ["amperes", "ampere", "amps", "amp"],
    "ohm": ["ohms", "ohm", "Ω"],
    "Hz": ["hertz", "hz", "cps"],
    "kt": ["knots", "knot", "kts", "kt"],
    "mph": ["mph", "miles per hour"],
    "hr": ["hours", "hour", "hrs", "hr"],
    "min": ["minutes", "minute", "min."],
    "sec": ["seconds", "second", "sec."],
    "gpm": ["gpm", "gallons per minute"],
    "AWG": ["awg"],
}
# Single letters / short tokens that are only units right after a number.
_SHORT = {"v", "amp", "in.", "ft.", "lb.", "deg", "deg.", "°", "%", "kt", "min.", "sec.", "hr"}


def _build_unit_regex() -> tuple[re.Pattern[str], dict[str, str]]:
    lookup: dict[str, str] = {}
    for canon, spellings in UNIT_ALIASES.items():
        for s in spellings:
            lookup[s.lower()] = canon
    alts = sorted(lookup, key=len, reverse=True)
    pattern = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in alts)
    return re.compile(rf"(?:{pattern})(?![A-Za-z])", re.IGNORECASE), lookup


_UNIT_RE, _UNIT_LOOKUP = _build_unit_regex()

# number: 1,250 | 0.005 | .005 | 3/16 | 1-1/2 | 1 1/2 ; optional sign / ±
_NUM = r"[-+±]?(?:\d+\s*[-\s]\s*\d+/\d+|\d+/\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_QTY_RE = re.compile(rf"(?<![\w.])({_NUM})(?:\s*(?:to|-|–|—)\s*({_NUM}))?\s*")


@dataclass(frozen=True)
class Quantity:
    value: str  # canonical decimal string
    unit: str  # canonical unit
    raw: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.value, self.unit)


def normalize_number(s: str) -> str:
    """'1,250.50' -> '1250.5'; '.005' -> '0.005'; '3/16' -> '0.1875'; '1-1/2' -> '1.5'."""
    s = s.strip().replace(",", "").replace("±", "").lstrip("+")
    m = re.fullmatch(r"(-?\d+)\s*[-\s]\s*(\d+)/(\d+)", s)
    if m:
        whole, num, den = int(m.group(1)), int(m.group(2)), int(m.group(3))
        val = Fraction(abs(whole)) + Fraction(num, den)
        return _fmt(-val if whole < 0 else val)
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m and int(m.group(2)) != 0:
        return _fmt(Fraction(int(m.group(1)), int(m.group(2))))
    try:
        return _fmt(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return s


def _fmt(v: Fraction) -> str:
    if v.denominator == 1:
        return str(v.numerator)
    out = f"{float(v):.6f}".rstrip("0").rstrip(".")
    return out


def normalize_unit(s: str) -> str | None:
    return _UNIT_LOOKUP.get(re.sub(r"\s+", " ", s.strip().lower()))


def normalize_numeric_text(text: str) -> str:
    """Unicode fractions and dashes to ASCII ('1⅛' -> '1-1/8', '³⁄₁₆' -> '3/16', '20–30' -> '20-30'),
    then join a whole number and a following fraction: '1 3/16' -> '1-3/16'."""
    text = normalize_fractions(text)
    return re.sub(r"(\d)\s+(\d+/\d+)", r"\1-\2", text)


def extract_quantities(text: str) -> list[Quantity]:
    """All number+unit pairs in `text`. Ranges ('20 to 25 psi') yield both ends."""
    out: list[Quantity] = []
    text = normalize_numeric_text(text)
    for m in _QTY_RE.finditer(text):
        um = _UNIT_RE.match(text, m.end())
        if not um:
            # allow "°F" directly attached, e.g. "350°F"
            continue
        unit_raw = um.group(0)
        unit = normalize_unit(unit_raw)
        if unit is None:
            continue
        # Single-letter / ambiguous units only count when attached or separated by one space.
        if unit_raw.lower() in _SHORT and m.end() - m.end(1 if not m.group(2) else 2) > 1:
            continue
        for g in (1, 2):
            if m.group(g):
                out.append(Quantity(normalize_number(m.group(g)), unit, m.group(0) + unit_raw))
    return out


def quantity_keys(text: str) -> set[tuple[str, str]]:
    return {q.key for q in extract_quantities(text)}


@dataclass
class NumericCheck:
    passed: bool
    claims: list[Quantity]
    unsupported: list[Quantity]


def units_in(text: str) -> set[str]:
    """Canonical units written anywhere in `text` (e.g. in a table header "Torque (in-lb)")."""
    return {u for u in (normalize_unit(m.group(0)) for m in _UNIT_RE.finditer(normalize_numeric_text(text))) if u}


def bare_numbers(text: str) -> set[str]:
    out: set[str] = set()
    for m in _QTY_RE.finditer(normalize_numeric_text(text)):
        for g in (1, 2):
            if m.group(g):
                out.add(normalize_number(m.group(g)))
    return out


def check_numeric_claims(answer: str, evidence_texts: list[str]) -> NumericCheck:
    """Every quantity in `answer` must occur in at least one evidence text: as a number with
    that unit, or (tables put the unit in the column header) as a bare number in an evidence
    text that also contains that unit."""
    claims = extract_quantities(answer)
    support: set[tuple[str, str]] = set()
    loose: set[tuple[str, str]] = set()
    for t in evidence_texts:
        support |= quantity_keys(t)
        us = units_in(t)
        loose |= {(n, u) for n in bare_numbers(t) for u in us}
    # Accept "deg" in the answer when the evidence says degF/degC and vice versa.
    def ok(q: Quantity) -> bool:
        if q.key in support or q.key in loose:
            return True
        if q.unit == "deg":
            return (q.value, "degF") in support or (q.value, "degC") in support
        if q.unit in ("degF", "degC"):
            return (q.value, "deg") in support
        return False

    unsupported = [q for q in claims if not ok(q)]
    return NumericCheck(passed=not unsupported, claims=claims, unsupported=unsupported)


def gold_values_present(answer: str, gold_values: list[str]) -> bool:
    """Numeric exact match: every gold value (e.g. '90 in-lb') appears in the answer."""
    have = quantity_keys(answer)
    norm_answer = normalize_numeric_text(answer)
    plain = {normalize_number(n) for n in re.findall(_NUM, norm_answer)}
    for g in gold_values:
        qs = extract_quantities(g)
        if qs:
            if not all(q.key in have for q in qs):
                return False
        else:  # unitless gold value (a count, a part number, a range such as '30-50')
            if normalize_number(g) not in plain and normalize_numeric_text(g.strip()) not in norm_answer:
                return False
    return True
