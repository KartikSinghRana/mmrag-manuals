"""Numeric verifier: extraction, normalization and claim checking."""

from __future__ import annotations

from mmrag.verification.numeric import (
    check_numeric_claims,
    extract_quantities,
    gold_values_present,
    normalize_number,
    normalize_unit,
)


def keys(text: str) -> list[tuple[str, str]]:
    return [q.key for q in extract_quantities(text)]


def test_normalize_number():
    assert normalize_number("1,250.50") == "1250.5"
    assert normalize_number(".005") == "0.005"
    assert normalize_number("0.0050") == "0.005"
    assert normalize_number("3/16") == "0.1875"
    assert normalize_number("1-1/2") == "1.5"
    assert normalize_number("1 1/2") == "1.5"
    assert normalize_number("90") == "90"
    assert normalize_number("90.0") == "90"


def test_unit_spellings_map_to_one_form():
    for s in ("inch-pounds", "in.-lb", "in-lbs", "in. lbs.", "inch pounds"):
        assert normalize_unit(s) == "in-lb", s
    for s in ("foot-pounds", "ft-lb", "ft.-lbs."):
        assert normalize_unit(s) == "ft-lb", s
    assert normalize_unit("PSI") == "psi"
    assert normalize_unit("°F") == "degF"


def test_extract_quantities():
    assert keys("Torque the bolts to 90 inch-pounds.") == [("90", "in-lb")]
    assert keys("Inflate to 1,250 psi, then check.") == [("1250", "psi")]
    assert keys("Heat to 350°F for 2 hours") == [("350", "degF"), ("2", "hr")]
    assert keys("a clearance of .005 inch") == [("0.005", "in")]
    # Only a number written next to its unit is a claim ("20 and 25 psi" -> 25 psi).
    assert keys("between 20 and 25 psi") == [("25", "psi")]
    assert set(keys("set to 20-25 psi")) == {("20", "psi"), ("25", "psi")}
    assert set(keys("from 20 to 25 ft-lb")) == {("20", "ft-lb"), ("25", "ft-lb")}
    assert keys("use 3/16 in. rivets") == [("0.1875", "in")]
    assert keys("a 15% solution") == [("15", "percent")]


def test_numbers_without_units_are_not_claims():
    assert keys("Step 3. Remove the 4 bolts shown in Figure 13-45.") == []
    assert keys("See chapter 7, page 12.") == []
    assert keys("The various parts") == []


def test_check_numeric_claims_pass_and_fail():
    evidence = ["Table 13-2. Brake caliper bolt torque: 90 in.-lb. Inflate tire to 32 PSI."]
    ok = check_numeric_claims("Torque the caliper bolts to 90 inch-pounds [E:x].", evidence)
    assert ok.passed and len(ok.claims) == 1
    bad = check_numeric_claims("Torque the caliper bolts to 95 inch-pounds and inflate to 32 psi.", evidence)
    assert not bad.passed
    assert [q.key for q in bad.unsupported] == [("95", "in-lb")]
    # fraction vs decimal
    assert check_numeric_claims("Use 0.1875 in. rivets", ["use 3/16 in. rivets"]).passed
    # degree sign without scale is accepted against an explicit scale
    assert check_numeric_claims("Cure at 250°.", ["Cure at 250 °F"]).passed


def test_unicode_fractions_and_dashes():
    from mmrag.verification.numeric import normalize_numeric_text

    assert normalize_numeric_text("1⅛") == "1-1/8"
    assert normalize_numeric_text("³⁄₁₆") == "3/16"
    assert normalize_numeric_text("20–30") == "20-30"
    # Row text as it comes out of the FAA flared-fitting table (Figure 9-20)
    row = "³⁄₁₆ | –3 | 30–40 in-lb | 90–100 in-lb"
    assert set(keys(row)) == {("30", "in-lb"), ("40", "in-lb"), ("90", "in-lb"), ("100", "in-lb")}
    assert keys("tubing of 1⅛ inch outside diameter") == [("1.125", "in")]
    assert check_numeric_claims("Torque a 3/16-inch aluminum line to 30-40 in-lb.", [row]).passed


def test_gold_values_present():
    ans = "Torque to 90 in-lb, then safety wire. The tire is inflated to 32 psi."
    assert gold_values_present(ans, ["90 inch-pounds"])
    assert gold_values_present(ans, ["90 in-lb", "32 PSI"])
    assert not gold_values_present(ans, ["95 in-lb"])
    assert gold_values_present("Use part number MS20470.", ["MS20470"])


def test_unitless_range_matches_any_dash():
    # fig-013 on dev: the model wrote an en dash, the gold value has a hyphen
    assert gold_values_present("The reservoir pressure is 30\u201350 psi.", ["3,000", "30-50"]) is False
    assert gold_values_present("3,000 psi acts on it; the reservoir is at 30\u201350 psi.", ["3,000", "30-50"])
    assert not gold_values_present("the reservoir is at 30 psi and 3,000 psi", ["30-50"])
