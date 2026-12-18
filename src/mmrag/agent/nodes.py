"""Agent nodes: analyze -> route -> retrieve -> sufficiency (<= max_retries) -> generate -> verify.

LLM calls: analyze (1), sufficiency (1 per round), generate (1). Routing and retrieval are
deterministic. The context given to the generator interleaves the best hits of every query
(round robin, original question first), so each part of a multi-part question is represented;
config D adds graph_expand (procedure context, references, bridges) and up to
`max_advisories` advisories the graph reached, exactly as config B does.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from mmrag.agent.state import AgentState
from mmrag.agent.tools import Tools
from mmrag.common.schemas import TraceStep

_PRIORITY = ("element advisory", "procedure advisory", "lead-in list item")


def _json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class AgentNodes:
    def __init__(self, tools: Tools, vlm: Any, generator: Any, context_builder: Any, cfg: dict[str, Any],
                 store: Any, verifier: Any | None = None, verify_cfg: dict[str, Any] | None = None) -> None:
        self.tools, self.vlm, self.gen, self.cb, self.cfg, self.store = tools, vlm, generator, context_builder, cfg, store
        self.verifier, self.vcfg = verifier, verify_cfg or {}

    def _llm(self, state: AgentState, prompt: str, max_new_tokens: int = 200) -> str:
        r = self.vlm.generate(prompt, max_new_tokens=max_new_tokens)
        state["llm_calls"] = state.get("llm_calls", 0) + 1
        state["prompt_tokens"] = state.get("prompt_tokens", 0) + r.prompt_tokens
        state["completion_tokens"] = state.get("completion_tokens", 0) + r.completion_tokens
        return r.text

    def _trace(self, state: AgentState, node: str, t0: float, **detail: Any) -> None:
        state.setdefault("trace", []).append(TraceStep(node=node, detail=detail, duration_s=round(time.perf_counter() - t0, 3)))

    # ---- nodes ---------------------------------------------------------------
    def analyze(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        q = state["question"]
        raw = self._llm(state, self.cfg["analyze_prompt"].format(question=q))
        d = _json(raw) or {}
        kind = d.get("kind") if d.get("kind") in ("fact", "table", "figure", "procedure", "multipart") else "fact"
        subs = [s.strip() for s in d.get("subqueries", []) if isinstance(s, str) and s.strip()]
        subs = [s for s in subs if s.lower() != q.lower()][: int(self.cfg["max_subqueries"])]
        state["analysis"] = {"kind": kind, "subqueries": subs, "safety_relevant": bool(d.get("safety_relevant")),
                             "parsed": bool(d)}
        self._trace(state, "analyze", t0, **state["analysis"])
        return state

    def route(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        q, a = state["question"], state["analysis"]
        calls = [("vector_search", q)]
        if a["kind"] in ("table", "multipart"):
            calls.append(("table_lookup", q))
        if a["kind"] == "figure":
            calls.append(("figure_search", q))
        if a["safety_relevant"] or a["kind"] == "procedure":
            calls.append(("warning_search", q))
        for s in a["subqueries"]:
            calls.append(("vector_search", s))
            if a["kind"] in ("table", "multipart"):
                calls.append(("table_lookup", s))
        state["pending"] = calls
        self._trace(state, "route", t0, calls=calls)
        return state

    def retrieve(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        per_query = state.setdefault("per_query", {})
        scores = state.setdefault("scores", {})
        first = state.setdefault("first_seen", [])
        results = []
        for tool, query in state.get("pending", []):
            hits = getattr(self.tools, tool)(query)
            key = f"{tool}:{query}"
            per_query[key] = [i for i, _ in hits]
            state.setdefault("queries", []).append(key)
            for i, s in hits:
                scores[i] = max(scores.get(i, float("-inf")), s)
                if i not in first:
                    first.append(i)
            results.append({"tool": tool, "query": query, "hits": [i for i, _ in hits]})
        state["pending"] = []
        detail: dict[str, Any] = {"calls": results}
        if state["config"] == "D":
            seeds = self._ranked(state)[: int(self.cfg["n_seeds"])]
            exp = self.tools.graph_expand(seeds)
            new = [i for i in exp.added if i not in scores]
            sc = self.tools.score(state["question"], new)
            key = "graph_expand"
            per_query[key] = sorted(new, key=lambda i: -sc[i])
            if key not in state.setdefault("queries", []):
                state["queries"].append(key)
            for i in new:
                scores[i] = sc[i]
                first.append(i)
            adv_sc = self.tools.score(state["question"], [w for w in exp.warnings if w not in state.get("advisories", [])])
            advs = list(dict.fromkeys(state.get("advisories", []) + list(adv_sc)))
            reasons = {**state.get("graph_reasons", {}), **exp.reasons}
            advs.sort(key=lambda w: (not reasons.get(w, "").startswith(_PRIORITY), -adv_sc.get(w, 0.0)))
            state["advisories"], state["graph_reasons"] = advs, reasons
            detail.update({"graph_seeds": seeds, "graph_added": exp.added, "advisories_reached": exp.warnings})
        self._trace(state, "retrieve", t0, **detail)
        return state

    def _ranked(self, state: AgentState) -> list[str]:
        """Round robin over query result lists (question first), each list in rank order."""
        lists = [state["per_query"][k] for k in state.get("queries", [])]
        out: list[str] = []
        for depth in range(max((len(x) for x in lists), default=0)):
            for lst in lists:
                if depth < len(lst) and lst[depth] not in out:
                    out.append(lst[depth])
        return out

    def sufficiency(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        n, chars = int(self.cfg["sufficiency_items"]), int(self.cfg["sufficiency_item_chars"])
        items = [self.cb.item(i) for i in self._ranked(state)[:n]]
        ev = "\n\n".join(f"{it.header}\n{it.text[:chars]}" for it in items) or "(none)"
        raw = self._llm(state, self.cfg["sufficiency_prompt"].format(question=state["question"], evidence=ev), 150)
        d = _json(raw) or {}
        ok = bool(d.get("sufficient", True))  # unparseable reply: do not loop
        nxt = str(d.get("next_query") or "").strip()
        state["sufficient"] = ok
        retries = state.get("retries", 0)
        if not ok and nxt and retries < int(self.cfg["max_retries"]):
            state["retries"] = retries + 1
            calls = [("vector_search", nxt)]
            if state["analysis"]["kind"] in ("table", "multipart"):
                calls.append(("table_lookup", nxt))
            state["pending"] = calls
        else:
            state["pending"] = []
        self._trace(state, "sufficiency", t0, sufficient=ok, missing=d.get("missing", ""), next_query=nxt,
                    retry=bool(state["pending"]), parsed=bool(d))
        return state

    def generate(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        advs = state.get("advisories", [])[: int(self.cfg["max_advisories"])] if state["config"] == "D" else []
        ctx = self.cb.build(self._ranked(state), advs)
        g = self.gen.generate(state["question"], ctx)
        state["llm_calls"] = state.get("llm_calls", 0) + 1
        state["prompt_tokens"] = state.get("prompt_tokens", 0) + g.prompt_tokens
        state["completion_tokens"] = state.get("completion_tokens", 0) + g.completion_tokens
        state["generation"], state["context"] = g, ctx
        self._trace(state, "generate", t0, context_ids=ctx.ids, images=ctx.images, context_chars=ctx.chars,
                    prompt_tokens=g.prompt_tokens, completion_tokens=g.completion_tokens, cited=g.cited,
                    abstained=g.abstained)
        return state

    def _count(self, state: AgentState, calls: int, pt: int, ct: int) -> None:
        state["llm_calls"] = state.get("llm_calls", 0) + calls
        state["prompt_tokens"] = state.get("prompt_tokens", 0) + pt
        state["completion_tokens"] = state.get("completion_tokens", 0) + ct

    def verify(self, state: AgentState) -> AgentState:
        """Check the answer; on failure regenerate once with feedback, then abstain.
        Finally append graph-attached advisories the answer lacks (D)."""
        if self.verifier is None:
            return state
        t0 = time.perf_counter()
        q, g, ctx = state["question"], state["generation"], state["context"]
        rounds = []
        v = self.verifier.check(q, g.answer, g.cited, ctx.ids, g.abstained)
        self._count(state, v.llm_calls, v.prompt_tokens, v.completion_tokens)
        rounds.append({"passed": v.passed, "checks": v.checks, "feedback": v.feedback})
        repairs = 0
        while not v.passed and repairs < int(self.vcfg.get("max_repairs", 1)):
            g = self.gen.generate(q, ctx, repair=(g.answer, v.feedback))
            self._count(state, 1, g.prompt_tokens, g.completion_tokens)
            repairs += 1
            v = self.verifier.check(q, g.answer, g.cited, ctx.ids, g.abstained)
            self._count(state, v.llm_calls, v.prompt_tokens, v.completion_tokens)
            rounds.append({"passed": v.passed, "checks": v.checks, "feedback": v.feedback, "answer": g.answer[:300]})
        forced = False
        if not v.passed:
            from mmrag.generation.generator import Generation

            token = self.gen.cfg["abstain_token"]
            g = Generation(answer=token, cited=[], abstained=True)
            forced = True
        added: list[str] = []
        if self.vcfg.get("repair_advisories", True) and not g.abstained:
            g.answer, added = self.verifier.repair_advisories(g.answer, g.cited, ctx.ids)
            g.cited = g.cited + added
        state["generation"] = g
        self._trace(state, "verify", t0, rounds=rounds, repairs=repairs, abstained_by_verifier=forced,
                    advisories_appended=added)
        return state
