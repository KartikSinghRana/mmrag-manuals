"""A tiny deterministic stage used by tests to prove stop/resume behaviour.

Name format: toy:<n_items>:<delay_seconds>. Test hooks come from env vars so a
subprocess can be driven too:
  MMRAG_TOY_CRASH_AT=k   simulate a hard kill while processing item k
                         (leaves a partial .tmp file, raises a BaseException)
  MMRAG_TOY_SIGINT_AT=k  send ourselves Ctrl+C while processing item k
  MMRAG_TOY_STOPFILE_AT=k  create the STOP file while processing item k
  MMRAG_TOY_FAIL=key1,key2 these items raise an error
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mmrag.jobs.stage import Stage, StageContext


class SimulatedKill(BaseException):
    """Stands in for the process being killed (not an Exception, so not caught)."""


class ToyStage(Stage):
    def __init__(self, n_items: str | int = 50, delay: str | float = 0.0) -> None:
        self.n_items = int(n_items)
        self.delay = float(delay)
        self.name = f"toy:{self.n_items}:{self.delay:g}"
        self._ctx: StageContext | None = None

    def fingerprint(self) -> dict[str, Any]:
        return {"n_items": self.n_items, "algo": "sha256-v1"}

    def list_items(self) -> list[str]:
        return [f"item-{i:04d}" for i in range(self.n_items)]

    def setup(self, ctx: StageContext) -> None:
        self._ctx = ctx

    def process(self, key: str) -> Any:
        idx = int(key.split("-")[1])
        fail = {k for k in os.environ.get("MMRAG_TOY_FAIL", "").split(",") if k}
        if key in fail:
            raise RuntimeError(f"toy failure for {key}")
        if _hook("MMRAG_TOY_CRASH_AT") == idx:
            assert self._ctx is not None
            partial = self._ctx.items_dir / f"{key}.json.{os.getpid()}.tmp"
            partial.write_text('{"partial": tr', encoding="utf-8")
            raise SimulatedKill(f"simulated kill at {key}")
        if _hook("MMRAG_TOY_SIGINT_AT") == idx:
            signal.raise_signal(signal.SIGINT)
        if _hook("MMRAG_TOY_STOPFILE_AT") == idx:
            Path(os.environ["MMRAG_TOY_STOPFILE"]).write_text("stop", encoding="utf-8")
        if self.delay:
            time.sleep(self.delay)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return {"key": key, "idx": idx, "digest": digest}

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        out = ctx.stage_dir / "output.jsonl"
        lines = [json.dumps(r, sort_keys=True) for _, r in results]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _hook(var: str) -> int | None:
    v = os.environ.get(var)
    return int(v) if v not in (None, "") else None


def make(n_items: str = "50", delay: str = "0") -> ToyStage:
    return ToyStage(n_items, delay)
