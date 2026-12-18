"""Answer verifier (Phase 7): numeric support, citations, figure check, advisories, abstention.

Checks on a generated answer (abstentions pass through):
  1. citations  - a substantive answer must cite at least one excerpt
  2. numeric    - every number with a unit in the answer occurs, with an equivalent unit, in a
                  cited excerpt (verification/numeric.py; no unit conversion)
  3. figure     - for each cited figure (at most `max_figure_checks`), the VLM sees the crop and
                  answers yes/no: does it show or agree with the answer?
  4. advisories - advisories in the context that the graph attaches to a cited element
                  (HAS_WARNING into the element or its procedure) must be in the answer; missing
                  ones are appended with their citation (deterministic repair, no LLM call)
A failed check 1-3 triggers one regeneration with the failure as feedback; if the second answer
still fails, the system abstains. Settings: configs/verify.yaml.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from mmrag.verification.numeric import check_numeric_claims


@dataclass
class Verdict:
    passed: bool
    checks: dict[str, Any] = field(default_factory=dict)
    feedback: str = ""
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _evidence_text(e: Any) -> str:
    extra = e.meta.get("inner_text") or ""
    return f"{e.text}\n{extra}"


class Verifier:
    def __init__(self, store: Any, vlm: Any, cfg: dict[str, Any], graph: Any | None = None) -> None:
        self.store, self.vlm, self.cfg, self.graph = store, vlm, cfg, graph

    def required_advisories(self, cited: list[str], context_advisories: list[str]) -> list[str]:
        """Context advisories that the graph attaches to a cited element or its procedure."""
        if self.graph is None:
            return []
        out = []
        for w in context_advisories:
            srcs = set(self.graph.inn[w].get("HAS_WARNING", []))
            for c in cited:
                proc = self.graph.procedure_of(c)
                if c in srcs or (proc and proc in srcs):
                    out.append(w)
                    break
        return out

    def check(self, question: str, answer: str, cited: list[str], context_ids: list[str],
              abstained: bool) -> Verdict:
        v = Verdict(passed=True)
        if abstained:
            v.checks["abstained"] = True
            return v
        problems: list[str] = []
        # 1. citations
        main = answer.split("Advisories:")[0]
        v.checks["n_citations"] = len(cited)
        if not cited and len(main.strip()) > 0:
            problems.append("The answer cites no excerpt. Cite the excerpts you use as [E:<id>].")
        # 2. numeric support in cited excerpts (all context if nothing is cited)
        ev_ids = cited or context_ids
        num = check_numeric_claims(main, [_evidence_text(self.store.get(i)) for i in ev_ids])
        v.checks["numeric"] = {"claims": len(num.claims), "unsupported": [q.raw for q in num.unsupported]}
        if not num.passed:
            problems.append("These values are not in the cited excerpts: " + ", ".join(q.raw for q in num.unsupported)
                            + ". Use only values written in the excerpts, and cite the excerpt that contains each value.")
        # 3. figure yes/no
        figs = [c for c in cited if self.store.get(c).type == "figure"][: int(self.cfg["max_figure_checks"])]
        fig_results = {}
        for f in figs:
            e = self.store.get(f)
            from mmrag.common import config

            path = config.path(config.load("parsing")["parsed_dir"]) / e.image_path
            with Image.open(path) as im:
                im.load()
                r = self.vlm.generate(self.cfg["figure_prompt"].format(caption=e.text, question=question,
                                                                        answer=main.strip()[:1200]),
                                      images=[im.convert("RGB")], max_new_tokens=5)
            v.llm_calls += 1
            v.prompt_tokens += r.prompt_tokens
            v.completion_tokens += r.completion_tokens
            ok = not re.match(r"\W*no\b", r.text.strip(), re.I)
            fig_results[f] = r.text.strip()[:20]
            if not ok:
                problems.append(f"Figure {e.figure_label or f} does not support the answer; use only what the excerpts and "
                                f"the figure show.")
        v.checks["figure"] = fig_results
        v.passed = not problems
        v.feedback = " ".join(problems)
        return v

    def repair_advisories(self, answer: str, cited: list[str], context_ids: list[str]) -> tuple[str, list[str]]:
        """Append graph-attached advisories that the answer lacks. Returns (answer, added ids)."""
        advs = [i for i in context_ids if self.store.get(i).type == "warning"]
        need = [w for w in self.required_advisories(cited, advs) if w not in cited]
        if not need:
            return answer, []
        lines = []
        for w in need:
            e = self.store.get(w)
            sev = (e.severity or "NOTE").capitalize()
            body = re.sub(r"^\s*(warning|caution|note)\s*:\s*", "", e.text, flags=re.I)
            lines.append(f"- {sev}: {body} [E:{w}]")
        if re.search(r"Advisories:\s*none\s*$", answer, re.I):
            answer = re.sub(r"Advisories:\s*none\s*$", "Advisories:\n" + "\n".join(lines), answer, flags=re.I)
        elif "Advisories:" in answer:
            answer = answer.rstrip() + "\n" + "\n".join(lines)
        else:
            answer = answer.rstrip() + "\n\nAdvisories:\n" + "\n".join(lines)
        return answer, need
