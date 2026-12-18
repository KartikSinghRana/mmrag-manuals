"""Agent workflow with fake tools and a scripted VLM (no models)."""

from __future__ import annotations

from dataclasses import dataclass

from mmrag.agent.nodes import AgentNodes
from mmrag.agent.workflow import build_workflow
from mmrag.generation.generator import Generation
from mmrag.generation.prompt import Context, ContextItem
from mmrag.graph.expand import Expansion

CFG = {"max_retries": 2, "max_subqueries": 3, "tool_k": 8, "n_seeds": 2, "max_advisories": 4,
       "sufficiency_items": 5, "sufficiency_item_chars": 100,
       "analyze_prompt": "ANALYZE {question}", "sufficiency_prompt": "SUFF {question} {evidence}"}


@dataclass
class R:
    text: str
    prompt_tokens: int = 10
    completion_tokens: int = 5


class ScriptedVLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        return R(self.replies.pop(0))


class FakeTools:
    def __init__(self):
        self.calls = []

    def vector_search(self, q):
        self.calls.append(("vector_search", q))
        return [("hop2-row", 0.9)] if "toxicity" in q else [("hop1-row", 0.8), ("other", 0.1)]

    def table_lookup(self, q):
        self.calls.append(("table_lookup", q))
        return [("hop1-row", 0.8)]

    def figure_search(self, q):
        return []

    def warning_search(self, q):
        self.calls.append(("warning_search", q))
        return [("warn-9", 0.4)]

    def graph_expand(self, seeds):
        self.calls.append(("graph_expand", tuple(seeds)))
        return Expansion(added=["step-2"], warnings=["warn-1"], reasons={"warn-1": "procedure advisory of x"})

    def score(self, q, ids):
        return {i: 0.5 for i in ids}


class FakeCB:
    def item(self, i):
        return ContextItem(i, "paragraph", f"text {i}", f"[E:{i}]")

    def build(self, ranked, advisories=None):
        return Context(items=[self.item(i) for i in ranked[:8]], advisories=[self.item(a) for a in advisories or []])


class FakeGen:
    def generate(self, q, ctx):
        return Generation(answer="ok [E:hop1-row]", cited=["hop1-row"], prompt_tokens=100, completion_tokens=10)


def run(cfg_name, replies):
    vlm, tools = ScriptedVLM(replies), FakeTools()
    wf = build_workflow(AgentNodes(tools, vlm, FakeGen(), FakeCB(), CFG, store=None))
    s = wf.invoke({"question": "How many extinguishers, and what toxicity group?", "config": cfg_name, "retries": 0,
                   "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "trace": []})
    return s, tools, vlm


def test_retry_on_insufficient_evidence_then_generate():
    s, tools, _ = run("C", ['{"kind": "multipart", "subqueries": ["extinguisher count"], "safety_relevant": false}',
                            '{"sufficient": false, "missing": "toxicity", "next_query": "Halon toxicity group"}',
                            '{"sufficient": true}'])
    assert s["retries"] == 1 and s["llm_calls"] == 4  # analyze + 2 sufficiency + generate
    assert ("vector_search", "Halon toxicity group") in tools.calls
    assert "hop2-row" in s["context"].ids  # the second-hop result reaches the generator
    assert not any(c[0] == "graph_expand" for c in tools.calls)  # C has no graph tool
    assert [t.node for t in s["trace"]][:3] == ["analyze", "route", "retrieve"]


def test_retries_are_capped_and_bad_json_does_not_loop():
    s, _, _ = run("C", ["not json", '{"sufficient": false, "next_query": "a"}', '{"sufficient": false, "next_query": "b"}',
                        '{"sufficient": false, "next_query": "c"}'])
    assert s["retries"] == 2 and s["llm_calls"] == 5
    s, _, _ = run("C", ["{}", "garbage"])
    assert s["retries"] == 0 and s["llm_calls"] == 3


def test_config_d_adds_graph_context_and_advisories():
    s, tools, _ = run("D", ['{"kind": "procedure", "subqueries": []}', '{"sufficient": true}'])
    assert any(c[0] == "graph_expand" for c in tools.calls)
    assert "step-2" in s["context"].ids and "warn-1" in s["context"].ids
    assert ("warning_search", "How many extinguishers, and what toxicity group?") in tools.calls  # procedure question
