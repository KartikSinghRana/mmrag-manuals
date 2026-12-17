"""Text normalization shared by parsing, retrieval and verification."""

from __future__ import annotations

import re

_VULGAR = {
    "¼": "1/4", "½": "1/2", "¾": "3/4", "⅐": "1/7", "⅑": "1/9", "⅒": "1/10", "⅓": "1/3", "⅔": "2/3",
    "⅕": "1/5", "⅖": "2/5", "⅗": "3/5", "⅘": "4/5", "⅙": "1/6", "⅚": "5/6", "⅛": "1/8", "⅜": "3/8",
    "⅝": "5/8", "⅞": "7/8",
}
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
# superscript numerator, fraction slash, subscript or plain denominator: ³⁄₁₆, ³⁄16, ¹/8
_SUPSUB_FRAC = re.compile(r"(\d?)\s?([⁰¹²³⁴⁵⁶⁷⁸⁹]+)\s*[⁄/]\s*([₀₁₂₃₄₅₆₇₈₉]+|\d+)")
# Docling renders a superscript numerator as a plain digit plus a space: "1 /16-inch"
_SPACED_FRAC = re.compile(r"(?<![\d/])(\d{1,2}) /(\d{1,2})\b")
_DASHES = str.maketrans({"‐": "-", "‑": "-", "−": "-", "–": "-"})


def normalize_fractions(text: str) -> str:
    """Write fractions as ASCII: '³⁄₁₆' -> '3/16', '1¹⁄8' -> '1-1/8', '1⅛' -> '1-1/8', '1 /16' -> '1/16'.

    Also maps hyphen-like dashes (U+2010, U+2011, U+2212, en dash) to '-' so
    '20–30' and '−3' match their ASCII forms. Em dashes are kept (prose).
    """
    text = text.translate(_DASHES)

    def _supsub(m: re.Match[str]) -> str:
        whole, num, den = m.group(1), m.group(2).translate(_SUP), m.group(3).translate(_SUB)
        return f"{whole}-{num}/{den}" if whole else f"{num}/{den}"

    text = _SUPSUB_FRAC.sub(_supsub, text)
    text = text.replace("⁄", "/")
    for glyph, frac in _VULGAR.items():
        if glyph in text:
            text = re.sub(rf"(\d)\s*{glyph}", rf"\1-{frac}", text)
            text = text.replace(glyph, frac)
    text = _SPACED_FRAC.sub(r"\1/\2", text)
    return text


def clean_text(text: str) -> str:
    """Whitespace, soft hyphens and fractions; keeps line content otherwise verbatim."""
    text = text.replace("­", "").replace(" ", " ").replace(" ", " ")
    text = normalize_fractions(text)
    return re.sub(r"[ \t]+", " ", text).strip()


def fold(text: str) -> str:
    """Aggressive form for fuzzy matching (gold quotes): lowercase, fractions, no punctuation/space runs."""
    text = clean_text(text).lower()
    text = re.sub(r"[‘’´`]", "'", text)
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[^a-z0-9/.%°'\"-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
