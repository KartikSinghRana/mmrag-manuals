"""The single entry point: answer(question, config) -> AnswerResult.

    from mmrag.pipeline import answer
    r = answer("What torque for a 3/8 inch steel flared fitting?", config="B")
    r.answer, r.citations, r.figure_ids, r.trace

Configs: A standard RAG, B graph RAG, C agent without graph tools, D agent with graph_expand
(src/mmrag/agent/).
All configs share the context budget, the prompt and the generator (configs/pipeline.yaml).
"""

from __future__ import annotations

import time
from typing import Any

from mmrag.common import config
from mmrag.common.schemas import AnswerResult, Citation, TraceStep


class Pipeline:
    def __init__(self, retriever: Any | None = None, graph: Any | None = None, generator: Any | None = None,
                 store: Any | None = None) -> None:
        self._retriever, self._graph, self._generator, self._store = retriever, graph, generator, store
        self.cfg = config.load("pipeline")
        self.expand_cfg = config.load("graph")["expand"]

    # lazy components ---------------------------------------------------------
    @property
    def store(self) -> Any:
        if self._store is None:
            from mmrag.parsing.store import ElementStore

            self._store = ElementStore()
        return self._store

    @property
    def retriever(self) -> Any:
        if self._retriever is None:
            from mmrag.retrieval.hybrid import HybridRetriever

            self._retriever = HybridRetriever.from_disk()
        return self._retriever

    @property
    def graph(self) -> Any:
        if self._graph is None:
            from mmrag.graph.expand import GraphIndex

            self._graph = GraphIndex.load()
        return self._graph

    @property
    def generator(self) -> Any:
        if self._generator is None:
            from mmrag.generation.generator import Generator

            self._generator = Generator()
        return self._generator

    # -------------------------------------------------------------------------
    def retrieve(self, question: str, cfg_name: str) -> tuple[list[str], list[str], list[TraceStep]]:
        max_items = int(self.cfg["context"]["max_items"])
        if cfg_name == "A":
            from mmrag.retrieval.standard import retrieve_standard

            return retrieve_standard(self.retriever, question, max_items)
        if cfg_name == "B":
            from mmrag.retrieval.graph_rag import retrieve_graph

            return retrieve_graph(self.retriever, self.graph, question, max_items, self.cfg["graph_rag"],
                                  self.expand_cfg)
        raise ValueError(f"retrieve() serves configs A and B; got {cfg_name}")

    def citations(self, ids: list[str]) -> list[Citation]:
        out = []
        for i in ids:
            e = self.store.get(i)
            out.append(Citation(element_id=e.id, doc_id=e.doc_id, page=e.page, section_path=e.section_path,
                                label=e.figure_label or e.table_label))
        return out

    def agent(self, cfg_name: str, verify: bool | None = None) -> Any:
        vcfg = config.load("verify")
        enabled = (cfg_name in vcfg.get("enabled_for", [])) if verify is None else bool(verify)
        if not hasattr(self, "_agents"):
            self._agents: dict[tuple[str, bool], Any] = {}
        if (cfg_name, enabled) not in self._agents:
            from mmrag.agent.nodes import AgentNodes
            from mmrag.agent.tools import Tools
            from mmrag.agent.workflow import build_workflow
            from mmrag.generation.prompt import ContextBuilder

            acfg = config.load("agent")
            tools = Tools(self.retriever, self.graph if cfg_name == "D" else None, self.expand_cfg,
                          k=int(acfg["tool_k"]))
            verifier = None
            if enabled:
                from mmrag.verification.verifier import Verifier

                verifier = Verifier(self.store, self.generator.vlm, vcfg, self.graph if cfg_name == "D" else None)
            nodes = AgentNodes(tools, self.generator.vlm, self.generator, ContextBuilder(self.store, self.cfg["context"]),
                               acfg, self.store, verifier, vcfg)
            self._agents[(cfg_name, enabled)] = build_workflow(nodes)
        return self._agents[(cfg_name, enabled)]

    def answer_agent(self, question: str, cfg_name: str, verify: bool | None = None) -> AnswerResult:
        t0 = time.perf_counter()
        s = self.agent(cfg_name, verify).invoke({"question": question, "config": cfg_name, "retries": 0, "llm_calls": 0,
                                         "prompt_tokens": 0, "completion_tokens": 0, "trace": []})
        gen, ctx = s["generation"], s["context"]
        figs = [c for c in gen.cited if self.store.get(c).type == "figure"]
        return AnswerResult(
            question=question, config=cfg_name, answer=gen.answer, citations=self.citations(gen.cited),
            figure_ids=figs, abstained=gen.abstained, context_ids=ctx.ids, trace=s["trace"],
            latency_s=round(time.perf_counter() - t0, 3), llm_calls=s["llm_calls"],
            prompt_tokens=s["prompt_tokens"], completion_tokens=s["completion_tokens"],
        )

    def answer(self, question: str, config_name: str = "A", verify: bool | None = None) -> AnswerResult:
        """`verify`: run the verifier (C/D); None uses configs/verify.yaml. A and B never verify."""
        from mmrag.generation.prompt import ContextBuilder

        if config_name in ("C", "D"):
            return self.answer_agent(question, config_name, verify)
        t0 = time.perf_counter()
        ranked, advisories, trace = self.retrieve(question, config_name)
        ctx = ContextBuilder(self.store, self.cfg["context"]).build(ranked, advisories)
        gen = self.generator.generate(question, ctx)
        trace.append(TraceStep(node="generate", detail={
            "context_ids": ctx.ids, "images": ctx.images, "context_chars": ctx.chars,
            "prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens,
            "cited": gen.cited, "abstained": gen.abstained}, duration_s=round(gen.latency_s, 3)))
        figs = [c for c in gen.cited if self.store.get(c).type == "figure"]
        return AnswerResult(
            question=question, config=config_name, answer=gen.answer, citations=self.citations(gen.cited),
            figure_ids=figs, abstained=gen.abstained, context_ids=ctx.ids, trace=trace,
            latency_s=round(time.perf_counter() - t0, 3), llm_calls=1,
            prompt_tokens=gen.prompt_tokens, completion_tokens=gen.completion_tokens,
        )


_DEFAULT: Pipeline | None = None


def answer(question: str, config: str = "A", verify: bool | None = None) -> AnswerResult:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Pipeline()
    return _DEFAULT.answer(question, config, verify)
