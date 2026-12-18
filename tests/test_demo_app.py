"""Headless checks of the Streamlit demo (no models: the store/pipeline helpers are patched)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

FIG = {"id": "30B-p0031-fig-002", "doc_id": "30B", "page": 31, "type": "figure", "section_path": ["Ch 1", "Tiedown"],
       "text": "Figure 1-30. Tiedown knots", "figure_label": "Figure 1-30", "image_path": "tests/fixtures/none.png",
       "bbox": {"x0": 10, "y0": 20, "x1": 200, "y1": 300}, "meta": {}}
RESULT = {
    "question": "Which knots are shown for tying down an aircraft?", "config": "D",
    "answer": "A bowline and a square knot [E:30B-p0031-fig-002].\nAdvisories: none",
    "citations": [{"element_id": FIG["id"], "doc_id": "30B", "page": 31, "section_path": FIG["section_path"],
                   "label": "Figure 1-30"}],
    "figure_ids": [], "abstained": False, "context_ids": [FIG["id"]],
    "trace": [{"node": "retrieve", "duration_s": 0.2, "detail": {"hits": [{"id": FIG["id"], "score": 0.99}]}},
              {"node": "verify", "duration_s": 0.5, "detail": {"rounds": [{"passed": True, "checks": {}, "feedback": ""}],
                                                               "repairs": 0, "abstained_by_verifier": False,
                                                               "advisories_appended": []}}],
    "verifier": None, "latency_s": 2.5, "llm_calls": 3, "prompt_tokens": 1000, "completion_tokens": 80,
}


def test_start_screen_renders_without_models() -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Ask the maintenance manuals"
    assert at.info  # prompt to ask a question


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_result_view_numbers_citations_and_shows_trace(tmp_path) -> None:
    crop = tmp_path / "crop.png"
    crop.write_bytes(_png())
    with patch("app.demo_support.element", return_value=FIG), \
         patch("app.demo_support.page_png", return_value=_png()), \
         patch("app.demo_support.crop_path", return_value=str(crop)):
        at = AppTest.from_file(APP, default_timeout=30)
        at.session_state["result"] = {**RESULT, "figure_ids": [FIG["id"]]}
        at.run()
    assert not at.exception
    assert any("**[1]**" in m.value for m in at.markdown)  # [E:id] replaced by its citation number
    assert len(at.dataframe[0].value) == 1
    assert any("Verifier: passed first time" in c.value for c in at.caption)
    assert at.metric[1].value == "3"  # LLM calls
    assert len(at.get("image")) == 2  # the figure crop and the page preview


def test_abstention_shows_closest_evidence_not_citations() -> None:
    abstained = {**RESULT, "abstained": True,
                 "answer": "INSUFFICIENT_EVIDENCE. The closest excerpt covers tiedown knots [E:30B-p0031-fig-002]."}
    with patch("app.demo_support.element", return_value=FIG), \
         patch("app.demo_support.page_png", return_value=_png()):
        at = AppTest.from_file(APP, default_timeout=30)
        at.session_state["result"] = abstained
        at.run()
    assert not at.exception
    assert at.warning and "abstained" in at.warning[0].value
    headings = [h.value for h in at.subheader]
    assert "Closest evidence" in headings and "Citations" not in headings
    assert any(e.label == "What the generator wrote" for e in at.expander)
