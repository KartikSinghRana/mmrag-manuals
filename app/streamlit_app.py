"""Demo: ask a question about the FAA maintenance handbooks and inspect the evidence.

Start with `python -m scripts.demo` (or `streamlit run app/streamlit_app.py` from the repo root).
Needs the built indexes and graph (python -m scripts.run_all) and Ollama serving the VLM.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app import demo_support as ds  # noqa: E402

st.set_page_config(page_title="Manual QA: graph-enhanced multimodal RAG", page_icon=":material/menu_book:",
                   layout="wide")

CONFIGS = {
    "A": "A · standard RAG",
    "B": "B · graph RAG",
    "C": "C · agent + verifier",
    "D": "D · agent + graph + verifier",
}
EXAMPLES = {  # dev-split questions (eval/qa.jsonl), one per kind
    "Spec table": "At what temperature does lead-acid battery electrolyte with a specific gravity of 1.250 freeze?",
    "Procedure + warnings": "How do I remove a solid shank rivet?",
    "Figure": "Which knots are shown for tying down an aircraft?",
    "Multi-hop": "What is the shank diameter of an MS20470AD4 rivet, and what final drill size should be used for it?",
    "Not in the manuals": "What is the hot section inspection interval for a Garrett TFE731 turbofan engine?",
}
st.session_state.setdefault("result", None)
st.session_state.setdefault("question", "")


def use_example(label: str) -> None:
    st.session_state.question = EXAMPLES[label]
    st.session_state.example = None


with st.sidebar:
    st.header("Settings")
    cfg = st.segmented_control("Configuration", list(CONFIGS), default="D", required=True,
                               format_func=lambda c: c, key="config")
    st.caption(CONFIGS[cfg or "D"])
    verify = st.toggle("Verifier", value=True, disabled=cfg in ("A", "B"), key="verify",
                       help="Configs C and D check citations, numbers and figures before answering; "
                            "A and B never verify.")
    st.divider()
    st.caption("Corpus: FAA-H-8083-30B, -31B and -32B (selected chapters, 944 pages). "
               "Answers cite element ids `[n]`; each maps to a page, section and, for figures, the crop.")

st.title("Ask the maintenance manuals")
st.caption("Agentic graph-enhanced multimodal RAG over technical manuals. Every answer is grounded in "
           "cited excerpts, or the system abstains.")

st.pills("Examples", list(EXAMPLES), key="example", label_visibility="collapsed",
         on_change=lambda: use_example(st.session_state.example) if st.session_state.example else None)

with st.form("ask", border=False):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        question = st.text_input("Question", key="question", placeholder="Ask about a procedure, a spec, a figure or a warning",
                                 max_chars=500)
        submitted = st.form_submit_button("Ask", icon=":material/send:", type="primary", key="ask_button")

if submitted and question.strip():
    with st.status(":shimmer[Retrieving and answering]", type="compact") as status:
        try:
            result = ds.answer(question.strip(), cfg or "D", bool(verify) if cfg in ("C", "D") else None)
        except Exception as exc:  # noqa: BLE001 — shown to the user, not swallowed
            status.update(label="Failed", state="error")
            st.session_state.result = None
            st.error(f"{type(exc).__name__}: {exc}", title="The pipeline raised an error")
            st.stop()
        status.update(label=f"Answered in {result.latency_s:.1f} s", state="complete")
    st.session_state.result = result.model_dump()

res: dict[str, Any] | None = st.session_state.result
if res is None:
    st.info("Pick an example or type a question, choose a configuration in the sidebar, then select Ask.",
            icon=":material/info:")
    st.stop()

cites = res["citations"]
num = {c["element_id"]: i + 1 for i, c in enumerate(cites)}
answer_md = re.sub(r"\[E:([^\]\s]+)\]", lambda m: f"**[{num[m.group(1)]}]**" if m.group(1) in num else m.group(0),
                   res["answer"])

st.subheader(f"Answer · {CONFIGS[res['config']]}")
if res["abstained"]:
    st.warning("The excerpts retrieved do not contain the answer, so the system abstained.",
               title="Insufficient evidence", icon=":material/do_not_disturb_on:")
    if res["answer"].strip() not in ("", "INSUFFICIENT_EVIDENCE"):  # the reply said more than the abstain token
        with st.expander("What the generator wrote"):
            st.markdown(answer_md)
else:
    with st.container(border=True):
        st.markdown(answer_md)

with st.container(horizontal=True):
    st.metric("Latency", f"{res['latency_s']:.1f} s", border=True)
    st.metric("LLM calls", res["llm_calls"], border=True)
    st.metric("Tokens (prompt + output)", f"{res['prompt_tokens'] + res['completion_tokens']:,}", border=True)
    st.metric("Context items", len(res["context_ids"]), border=True)
if note := ds.verifier_note(res["trace"]):
    st.caption(note)

left, right = st.columns([5, 6], gap="large")
with left:
    st.subheader("Closest evidence" if res["abstained"] else "Citations")
    if not cites:
        st.caption("No citations.")
    else:
        rows = [{"#": num[c["element_id"]], "handbook": c["doc_id"], "page": c["page"],
                 "section": " › ".join(c["section_path"][-2:]), "label": c.get("label") or "",
                 "element": c["element_id"]} for c in cites]
        st.dataframe(rows, hide_index=True, alt=("Elements the abstaining reply pointed to" if res["abstained"] else
                                                 "Elements cited in the answer") + ", with handbook, page and section")
    figs = [f for f in res["figure_ids"] if ds.element(f) and ds.element(f).get("image_path")]
    for fid in figs[:3]:
        e = ds.element(fid)
        st.image(ds.crop_path(e), caption=f"[{num.get(fid, '-')}] {e.get('figure_label') or fid} · "
                 f"{e['doc_id']} p{e['page']}",
                 alt=f"Figure cited in the answer: {(e.get('text') or e.get('figure_label') or fid)[:120]}")

with right:
    st.subheader("Source page")
    choices = [c["element_id"] for c in cites] or res["context_ids"][:8]
    pick = st.selectbox("Element", choices, key="page_pick",
                        format_func=lambda i: f"[{num[i]}] {i}" if i in num else i)
    if pick:
        e = ds.element(pick)
        if e is None:
            st.caption("Element not in the store.")
        else:
            png = ds.page_png(e["doc_id"], e["page"], tuple(ds.boxes(e)))
            st.image(png, caption=f"{e['doc_id']} page {e['page']} · " + " › ".join(e["section_path"][-2:]),
                     alt=f"Page {e['page']} of {e['doc_id']} with the cited {e['type']} outlined", width="stretch")
            with st.expander("Element text"):
                st.text(e.get("text", "")[:3000])

st.subheader("Trace")
for step in res["trace"]:
    with st.status(f"{step['node']} · {step['duration_s']:.2f} s", type="step", state="complete"):
        summary = ds.summarize_step(step)
        if summary:
            st.markdown(summary)
        st.json(step["detail"], expanded=1)
