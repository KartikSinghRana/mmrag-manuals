"""Stage registry: resolves names like 'describe_figures' or 'eval:A:test'
to Stage objects, using the 'stages' map in configs/jobs.yaml."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from mmrag.common import config
from mmrag.common.env import repo_root
from mmrag.jobs.runner import StageRunner
from mmrag.jobs.stage import Stage


def jobs_config() -> dict[str, Any]:
    return config.load("jobs")


def known_stages() -> dict[str, str]:
    return dict(jobs_config().get("stages", {}))


def pipeline_order() -> list[str]:
    return list(jobs_config().get("pipeline", []))


def resolve(name: str) -> Stage:
    """Build the Stage for `name`. Parameters follow the base name after ':'."""
    base, *args = name.split(":")
    stages = known_stages()
    if base not in stages:
        raise KeyError(f"Unknown stage '{base}'. Known: {', '.join(sorted(stages))}")
    module_name, _, attr = stages[base].partition(":")
    factory = getattr(importlib.import_module(module_name), attr)
    stage = factory(*args)
    if not isinstance(stage, Stage):
        raise TypeError(f"{stages[base]} did not return a Stage")
    stage.name = name
    return stage


def work_root() -> Path:
    return config.path(jobs_config().get("work_dir", "work"))


def logs_dir() -> Path:
    return config.path(jobs_config().get("logs_dir", "logs"))


def stop_file() -> Path:
    return config.path(jobs_config().get("stop_file", "STOP"))


def make_runner(
    stage: Stage, *, work: Path | None = None, logs: Path | None = None,
    stop: Path | None = None, show_progress: bool = True,
) -> StageRunner:
    cfg = jobs_config()
    if "max_attempts" in cfg and stage.max_attempts == Stage.max_attempts:
        stage.max_attempts = int(cfg["max_attempts"])
    return StageRunner(
        stage,
        work_root=work or work_root(),
        logs_dir=logs or logs_dir(),
        stop_file=stop or stop_file(),
        repo_root=repo_root(),
        log_every_items=int(cfg.get("log_every_items", 25)),
        log_every_seconds=float(cfg.get("log_every_seconds", 60)),
        show_progress=show_progress,
    )
