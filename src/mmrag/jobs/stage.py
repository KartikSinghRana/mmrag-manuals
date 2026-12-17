"""The `Stage` interface for long, resumable jobs.

A stage turns a stable list of item keys into one result per item. The runner
(`mmrag.jobs.runner`) checkpoints each result atomically, skips finished items
on restart, and calls `assemble()` once every item is done. `assemble()` must be
deterministic: it gets results sorted by key, so the final output is identical
whether or not the run was interrupted.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class StageContext:
    """Where a stage keeps its state and writes its outputs."""

    stage_dir: Path  # work/<stage>/
    items_dir: Path  # work/<stage>/items/
    repo_root: Path


class Stage(ABC):
    """Base class for a resumable job stage."""

    #: Unique name, e.g. "describe_figures" or "eval:A:test".
    name: str = ""
    #: How each item result is stored: "json" (any JSON value) or "npy" (a numpy array).
    item_format: Literal["json", "npy"] = "json"
    #: Items processed together (embedding uses >1 for GPU throughput).
    batch_size: int = 1
    #: Attempts per item before it is left flagged as failed.
    max_attempts: int = 3

    def fingerprint(self) -> dict[str, Any]:
        """Config that determines the results. If it changes, old results are stale
        and the runner asks for --rebuild. Include model names, prompts and versions."""
        return {}

    @abstractmethod
    def list_items(self) -> list[str]:
        """Return the stage's item keys. They must be stable across runs."""

    def setup(self, ctx: StageContext) -> None:
        """Load models or data. Called only if there is work to do."""

    def teardown(self) -> None:
        """Release models / GPU memory."""

    def process(self, key: str) -> Any:
        """Compute the result for one item."""
        raise NotImplementedError

    def process_batch(self, keys: list[str]) -> list[Any]:
        """Compute results for several items. Default: one at a time."""
        return [self.process(k) for k in keys]

    def assemble(self, results: Iterator[tuple[str, Any]], ctx: StageContext) -> None:
        """Merge all item results (sorted by key) into the stage's final output."""
