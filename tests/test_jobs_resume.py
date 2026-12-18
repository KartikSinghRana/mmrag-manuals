"""Stop/resume guarantees of the long-job framework (docs/DECISIONS.md D-008)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mmrag.jobs.runner import FingerprintMismatch, StageRunner
from mmrag.jobs.toy import SimulatedKill, ToyStage

REPO = Path(__file__).resolve().parents[1]
HOOKS = ("MMRAG_TOY_CRASH_AT", "MMRAG_TOY_SIGINT_AT", "MMRAG_TOY_STOPFILE_AT", "MMRAG_TOY_FAIL", "MMRAG_TOY_STOPFILE")


@pytest.fixture(autouse=True)
def _clean_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in HOOKS:
        monkeypatch.delenv(var, raising=False)


def make_runner(base: Path, stage: ToyStage) -> StageRunner:
    return StageRunner(
        stage, work_root=base / "work", logs_dir=base / "logs", stop_file=base / "STOP",
        repo_root=REPO, show_progress=False,
    )


def output_of(base: Path, stage: ToyStage) -> bytes:
    return (make_runner(base, stage).stage_dir / "output.jsonl").read_bytes()


def clean_reference(tmp_path: Path, n: int) -> bytes:
    ref = tmp_path / "reference"
    summary = make_runner(ref, ToyStage(n)).run()
    assert summary.exit_reason == "completed"
    return output_of(ref, ToyStage(n))


def test_simulated_kill_then_resume_matches_uninterrupted(tmp_path, monkeypatch):
    n = 40
    reference = clean_reference(tmp_path, n)
    base = tmp_path / "interrupted"

    monkeypatch.setenv("MMRAG_TOY_CRASH_AT", "17")
    with pytest.raises(SimulatedKill):
        make_runner(base, ToyStage(n)).run()
    runner = make_runner(base, ToyStage(n))
    assert len(list(runner.items_dir.glob("*.json"))) == 17  # items 0..16 committed
    assert list(runner.items_dir.glob("*.tmp")), "the simulated kill should leave a partial .tmp"
    assert not (runner.stage_dir / "output.jsonl").exists()

    monkeypatch.delenv("MMRAG_TOY_CRASH_AT")
    summary = make_runner(base, ToyStage(n)).run()
    assert summary.exit_reason == "completed"
    assert summary.done_before == 17 and summary.processed == n - 17
    assert not list(runner.items_dir.glob("*.tmp")), "stale .tmp files must be cleaned on restart"
    assert output_of(base, ToyStage(n)) == reference


def test_ctrl_c_finishes_current_item_then_stops(tmp_path, monkeypatch):
    # An earlier test's asyncio loop (Streamlit AppTest) can leave the signal wake-up fd pointing at a
    # closed socket; raising SIGINT would then report a spurious OSError on Windows.
    old_fd = signal.set_wakeup_fd(-1)
    try:
        _ctrl_c_case(tmp_path, monkeypatch)
    finally:
        if old_fd != -1:
            try:
                signal.set_wakeup_fd(old_fd)
            except (OSError, ValueError):
                pass


def _ctrl_c_case(tmp_path, monkeypatch) -> None:
    n = 30
    reference = clean_reference(tmp_path, n)
    base = tmp_path / "ctrlc"
    monkeypatch.setenv("MMRAG_TOY_SIGINT_AT", "9")
    summary = make_runner(base, ToyStage(n)).run()
    assert summary.exit_reason == "stopped:ctrl_c"
    assert summary.done_after == 10  # item 9 was finished and committed before stopping
    monkeypatch.delenv("MMRAG_TOY_SIGINT_AT")
    summary = make_runner(base, ToyStage(n)).run()
    assert summary.exit_reason == "completed" and summary.processed == n - 10
    assert output_of(base, ToyStage(n)) == reference


def test_stop_file_is_honoured_and_removed(tmp_path, monkeypatch):
    n = 30
    reference = clean_reference(tmp_path, n)
    base = tmp_path / "stopfile"
    base.mkdir()
    monkeypatch.setenv("MMRAG_TOY_STOPFILE_AT", "5")
    monkeypatch.setenv("MMRAG_TOY_STOPFILE", str(base / "STOP"))
    summary = make_runner(base, ToyStage(n)).run()
    assert summary.exit_reason == "stopped:stop_file"
    assert summary.done_after == 6
    assert not (base / "STOP").exists(), "the job deletes the STOP file after stopping"
    monkeypatch.delenv("MMRAG_TOY_STOPFILE_AT")
    summary = make_runner(base, ToyStage(n)).run()
    assert summary.exit_reason == "completed"
    assert output_of(base, ToyStage(n)) == reference


def test_stale_stop_file_is_ignored(tmp_path):
    base = tmp_path / "stale"
    base.mkdir()
    stop = base / "STOP"
    stop.write_text("old", encoding="utf-8")
    old = time.time() - 600
    os.utime(stop, (old, old))
    summary = make_runner(base, ToyStage(12)).run()
    assert summary.exit_reason == "completed" and summary.done_after == 12
    assert stop.exists(), "a stale STOP file is left alone"


def test_failed_items_are_retried_then_flagged(tmp_path, monkeypatch):
    base = tmp_path / "fail"
    stage = ToyStage(10)
    monkeypatch.setenv("MMRAG_TOY_FAIL", "item-0003")
    for attempt in range(1, stage.max_attempts + 1):
        summary = make_runner(base, ToyStage(10)).run()
        assert summary.exit_reason == "incomplete_failures"
        assert summary.failed_keys == ["item-0003"]
        rec = json.loads((make_runner(base, stage).failed_dir / "item-0003.json").read_text("utf-8"))
        assert rec["attempts"] == attempt and "toy failure" in rec["error"]
    # After max_attempts the item is skipped (not retried) until --retry-failed.
    summary = make_runner(base, ToyStage(10)).run()
    assert summary.processed == 0 and summary.failed_now == 0
    monkeypatch.delenv("MMRAG_TOY_FAIL")
    summary = make_runner(base, ToyStage(10)).run(retry_failed=True)
    assert summary.exit_reason == "completed" and summary.done_after == 10


def test_config_change_requires_rebuild(tmp_path):
    base = tmp_path / "fp"
    make_runner(base, ToyStage(5)).run()

    class Changed(ToyStage):
        def fingerprint(self):
            return {"n_items": 5, "algo": "sha256-v2"}

    with pytest.raises(FingerprintMismatch):
        make_runner(base, Changed(5)).run()
    summary = make_runner(base, Changed(5)).run(rebuild=True)
    assert summary.exit_reason == "completed" and summary.done_before == 0


def test_hard_kill_in_subprocess_then_resume(tmp_path):
    """Kill a real process (TerminateProcess on Windows) mid-run, then resume."""
    n = 150
    reference = clean_reference(tmp_path, n)
    base = tmp_path / "hardkill"
    cmd = [sys.executable, "-m", "scripts.jobs", "--work-dir", str(base / "work"),
           "--stop-file", str(base / "STOP"), "run", f"toy:{n}:0.03", "--no-progress"]
    env = {k: v for k, v in os.environ.items() if k not in HOOKS}
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    items_dir = base / "work" / f"toy__{n}__0.03" / "items"
    deadline = time.time() + 120
    try:
        while time.time() < deadline:
            if items_dir.exists() and len(list(items_dir.glob("*.json"))) >= 30:
                break
            if proc.poll() is not None:
                pytest.fail("the job ended before it could be killed")
            time.sleep(0.05)
        else:
            pytest.fail("the job made no progress")
        proc.kill()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    done_at_kill = len(list(items_dir.glob("*.json")))
    assert 30 <= done_at_kill < n
    assert not (items_dir.parent / "output.jsonl").exists()

    # The status command reports the killed run as interrupted.
    status = subprocess.run(
        [sys.executable, "-m", "scripts.jobs", "--work-dir", str(base / "work"), "status", "--no-disk"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert status.returncode == 0, status.stderr
    assert "interrupted" in status.stdout

    done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert (items_dir.parent / "output.jsonl").read_bytes() == reference
