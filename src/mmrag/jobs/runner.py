"""Run a `Stage` so it can be stopped and resumed at any moment.

Guarantees:
- Each item result is written to `items/<key>.<ext>.<pid>.tmp`, flushed, fsynced,
  then renamed into place with `os.replace`. A kill at any moment loses at most
  the item (or batch) in progress. Stale `.tmp` files are removed on start.
- Re-running the same command skips finished items.
- First Ctrl+C: finish the current item, flush, exit cleanly. Second: stop now.
- A `STOP` file at the repo root, newer than the run's start, stops the run
  between items; the run deletes it after stopping.
- Progress (done/total, rate, ETA) goes to a tqdm bar and to logs/<stage>-<ts>.log.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import signal
import threading
import time
import traceback
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from mmrag.common.log import add_file_handler
from mmrag.jobs.stage import Stage, StageContext

log = logging.getLogger("mmrag.jobs")

_SAFE = re.compile(r"[^A-Za-z0-9._-]")


class FingerprintMismatch(RuntimeError):
    """The stage's config changed since its results were computed."""


# ----------------------------------------------------------------------------- paths


def stage_dirname(name: str) -> str:
    """Map a stage name to a folder name (no ':' on Windows)."""
    return name.replace(":", "__")


def key_to_filename(key: str) -> str:
    safe = _SAFE.sub("_", key)
    if safe != key:
        safe += "~" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return safe


def _ext(fmt: str) -> str:
    return ".npy" if fmt == "npy" else ".json"


# ----------------------------------------------------------------------------- atomic IO


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` atomically (temp file + fsync + os.replace)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    # On Windows a scanner can briefly hold the target open; retry a few times.
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def encode_result(result: Any, fmt: str) -> bytes:
    if fmt == "npy":
        import numpy as np

        buf = io.BytesIO()
        np.save(buf, np.asarray(result), allow_pickle=False)
        return buf.getvalue()
    return json.dumps(result, ensure_ascii=False, sort_keys=True).encode("utf-8")


def decode_result(path: Path, fmt: str) -> Any:
    if fmt == "npy":
        import numpy as np

        return np.load(path, allow_pickle=False)
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint_hash(fp: dict[str, Any]) -> str:
    blob = json.dumps(fp, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------- stop control


class StopControl:
    """Tracks Ctrl+C and the STOP file for one run."""

    def __init__(self, stop_file: Path, started_at: float) -> None:
        self.stop_file = stop_file
        self.started_at = started_at
        self.reason: str | None = None
        self._prev_handlers: dict[int, Any] = {}

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        sigs = [signal.SIGINT]
        if hasattr(signal, "SIGBREAK"):
            sigs.append(signal.SIGBREAK)  # Ctrl+Break on Windows
        for sig in sigs:
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._on_signal)

    def uninstall(self) -> None:
        for sig, handler in self._prev_handlers.items():
            signal.signal(sig, handler)
        self._prev_handlers.clear()

    def _on_signal(self, signum: int, frame: Any) -> None:  # noqa: ARG002
        if self.reason == "ctrl_c":
            log.warning("Second Ctrl+C: stopping now. Only .tmp files can be partial.")
            raise KeyboardInterrupt
        self.reason = "ctrl_c"
        log.warning("Ctrl+C: finishing the current item, then stopping. Press again to stop now.")

    def should_stop(self) -> bool:
        if self.reason:
            return True
        try:
            mtime = self.stop_file.stat().st_mtime
        except FileNotFoundError:
            return False
        # Only a STOP file created after this run started counts.
        if mtime >= self.started_at - 1.0:
            self.reason = "stop_file"
            log.warning("STOP file found (%s): stopping between items.", self.stop_file)
            return True
        return False


# ----------------------------------------------------------------------------- run record


@dataclass
class RunSummary:
    stage: str
    run_id: str
    start: str
    end: str | None = None
    exit_reason: str = "running"
    total: int = 0
    done_before: int = 0
    processed: int = 0
    failed_now: int = 0
    done_after: int = 0
    failed_keys: list[str] = field(default_factory=list)
    logfile: str = ""
    assembled: bool = False
    pid: int = field(default_factory=os.getpid)


# ----------------------------------------------------------------------------- runner


class StageRunner:
    """Runs one stage with per-item checkpoints."""

    def __init__(
        self,
        stage: Stage,
        work_root: Path,
        logs_dir: Path,
        stop_file: Path,
        repo_root: Path,
        *,
        log_every_items: int = 25,
        log_every_seconds: float = 60.0,
        show_progress: bool = True,
    ) -> None:
        self.stage = stage
        self.stage_dir = work_root / stage_dirname(stage.name)
        self.items_dir = self.stage_dir / "items"
        self.failed_dir = self.stage_dir / "failed"
        self.manifest_path = self.stage_dir / "manifest.json"
        self.runs_path = self.stage_dir / "runs.jsonl"
        self.logs_dir = logs_dir
        self.stop_file = stop_file
        self.ctx = StageContext(self.stage_dir, self.items_dir, repo_root)
        self.log_every_items = log_every_items
        self.log_every_seconds = log_every_seconds
        self.show_progress = show_progress
        self.ext = _ext(stage.item_format)

    # -- item files ---------------------------------------------------------

    def item_path(self, key: str) -> Path:
        return self.items_dir / (key_to_filename(key) + self.ext)

    def failed_path(self, key: str) -> Path:
        return self.failed_dir / (key_to_filename(key) + ".json")

    def is_done(self, key: str) -> bool:
        return self.item_path(key).exists()

    def iter_results(self, keys: list[str]) -> Iterator[tuple[str, Any]]:
        for key in sorted(keys):
            yield key, decode_result(self.item_path(key), self.stage.item_format)

    def _attempts(self, key: str) -> int:
        p = self.failed_path(key)
        if not p.exists():
            return 0
        try:
            return int(json.loads(p.read_text(encoding="utf-8")).get("attempts", 0))
        except (json.JSONDecodeError, OSError):
            return 0

    def _record_failure(self, key: str, exc: BaseException) -> None:
        rec = {
            "key": key,
            "attempts": self._attempts(key) + 1,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "last_attempt": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_write_text(self.failed_path(key), json.dumps(rec, indent=2))

    def _commit(self, key: str, result: Any) -> None:
        atomic_write_bytes(self.item_path(key), encode_result(result, self.stage.item_format))
        fp = self.failed_path(key)
        if fp.exists():
            fp.unlink()

    # -- housekeeping -------------------------------------------------------

    def _clean_tmp(self) -> int:
        n = 0
        for d in (self.items_dir, self.failed_dir, self.stage_dir):
            if d.exists():
                for tmp in d.glob("*.tmp"):
                    tmp.unlink(missing_ok=True)
                    n += 1
        return n

    def reset(self) -> None:
        """Delete all results of this stage (used by --rebuild)."""
        import shutil

        for d in (self.items_dir, self.failed_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        self.manifest_path.unlink(missing_ok=True)

    def reset_failures(self) -> None:
        if self.failed_dir.exists():
            for p in self.failed_dir.glob("*.json"):
                p.unlink()

    def _check_manifest(self, keys: list[str], fp_hash: str, rebuild: bool) -> None:
        if self.manifest_path.exists():
            old = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if old.get("fingerprint") != fp_hash:
                if not rebuild:
                    raise FingerprintMismatch(
                        f"Stage '{self.stage.name}': its config changed since the stored results "
                        f"were made (fingerprint {old.get('fingerprint')} -> {fp_hash}). "
                        f"Re-run with --rebuild to discard them."
                    )
                log.warning("Rebuilding stage '%s' (config changed).", self.stage.name)
                self.reset()
            elif rebuild:
                log.warning("Rebuilding stage '%s' (requested).", self.stage.name)
                self.reset()
            else:
                old_keys = set(old.get("items", []))
                added, removed = len(set(keys) - old_keys), len(old_keys - set(keys))
                if added or removed:
                    log.info("Item list changed: +%d new, -%d removed.", added, removed)
        elif rebuild:
            self.reset()
        manifest = {
            "stage": self.stage.name,
            "fingerprint": fp_hash,
            "fingerprint_config": self.stage.fingerprint(),
            "item_format": self.stage.item_format,
            "total": len(keys),
            "items": keys,
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_write_text(
            self.manifest_path, json.dumps(manifest, indent=1, ensure_ascii=False, default=str)
        )

    def _append_run(self, summary: RunSummary) -> None:
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        with open(self.runs_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(summary)) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # -- main loop ----------------------------------------------------------

    def run(
        self, *, rebuild: bool = False, limit: int | None = None, retry_failed: bool = False
    ) -> RunSummary:
        started = time.time()
        run_id = datetime.fromtimestamp(started).strftime("%Y%m%d-%H%M%S")
        for d in (self.items_dir, self.failed_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        logfile = self.logs_dir / f"{stage_dirname(self.stage.name)}-{run_id}.log"
        handler = add_file_handler(logfile)
        summary = RunSummary(
            stage=self.stage.name, run_id=run_id, start=datetime.now().isoformat(timespec="seconds"),
            logfile=str(logfile),
        )
        stop = StopControl(self.stop_file, started)
        stop.install()
        try:
            self._append_run(summary)  # a "running" record survives a hard kill
            n_tmp = self._clean_tmp()
            if n_tmp:
                log.info("Removed %d partial .tmp file(s) from an earlier interrupted run.", n_tmp)
            if retry_failed:
                self.reset_failures()
            keys = list(self.stage.list_items())
            if len(set(keys)) != len(keys):
                raise ValueError(f"Stage '{self.stage.name}' returned duplicate item keys.")
            self._check_manifest(keys, fingerprint_hash(self.stage.fingerprint()), rebuild)

            done = {k for k in keys if self.is_done(k)}
            gave_up = {k for k in keys if k not in done and self._attempts(k) >= self.stage.max_attempts}
            todo = [k for k in keys if k not in done and k not in gave_up]
            summary.total, summary.done_before = len(keys), len(done)
            if limit is not None:
                todo = todo[:limit]
            log.info(
                "Stage '%s': %d/%d done, %d to do this run, %d failed (gave up after %d attempts).",
                self.stage.name, len(done), len(keys), len(todo), len(gave_up), self.stage.max_attempts,
            )
            summary.exit_reason = self._loop(todo, keys, done, stop, summary)
            if summary.exit_reason == "completed" and limit is not None:
                summary.exit_reason = "limit_reached"

            done_now = {k for k in keys if self.is_done(k)}
            summary.done_after = len(done_now)
            summary.failed_keys = sorted(
                k for k in keys if k not in done_now and self.failed_path(k).exists()
            )
            if summary.done_after == len(keys):
                log.info("All %d items done: assembling output.", len(keys))
                self.stage.assemble(self.iter_results(keys), self.ctx)
                summary.assembled = True
                summary.exit_reason = "completed"
            elif summary.exit_reason == "completed":
                summary.exit_reason = "incomplete_failures"
                log.warning(
                    "%d item(s) failed. See work/%s/failed/. Re-run, or use --retry-failed "
                    "to reset their attempt counters.",
                    len(summary.failed_keys), stage_dirname(self.stage.name),
                )
            return summary
        except KeyboardInterrupt:
            summary.exit_reason = "killed:ctrl_c_twice"
            raise
        except BaseException as exc:
            summary.exit_reason = f"error:{type(exc).__name__}"
            raise
        finally:
            stop.uninstall()
            summary.end = datetime.now().isoformat(timespec="seconds")
            try:
                self._append_run(summary)
            finally:
                if stop.reason == "stop_file":
                    self.stop_file.unlink(missing_ok=True)
                log.info(
                    "Run %s of '%s' ended: %s (%d processed this run, %d/%d done). Log: %s",
                    run_id, self.stage.name, summary.exit_reason, summary.processed,
                    summary.done_after, summary.total, logfile,
                )
                logging.getLogger().removeHandler(handler)
                handler.close()

    def _loop(
        self, todo: list[str], keys: list[str], done: set[str], stop: StopControl, summary: RunSummary
    ) -> str:
        if not todo:
            return "completed"
        total = len(keys)
        bar = tqdm(
            total=total, initial=len(done), desc=self.stage.name, unit="item",
            disable=not self.show_progress, dynamic_ncols=True,
        )
        t0 = time.time()
        last_log_t, last_log_n = t0, 0
        self.stage.setup(self.ctx)
        try:
            bs = max(1, self.stage.batch_size)
            for i in range(0, len(todo), bs):
                if stop.should_stop():
                    return f"stopped:{stop.reason}"
                batch = todo[i : i + bs]
                self._process_batch(batch, summary)
                bar.update(len(batch))
                n = summary.processed + summary.failed_now
                now = time.time()
                if n - last_log_n >= self.log_every_items or now - last_log_t >= self.log_every_seconds:
                    self._log_progress(summary, total, len(done), t0, now)
                    last_log_t, last_log_n = now, n
            if stop.should_stop():
                return f"stopped:{stop.reason}"
            return "completed"
        finally:
            bar.close()
            self._log_progress(summary, total, len(done), t0, time.time())
            self.stage.teardown()

    def _process_batch(self, batch: list[str], summary: RunSummary) -> None:
        try:
            results = self.stage.process_batch(batch)
            if len(results) != len(batch):
                raise ValueError(f"process_batch returned {len(results)} results for {len(batch)} keys")
        except Exception as exc:  # noqa: BLE001 - isolate the failing item
            if len(batch) == 1:
                log.error("Item %s failed: %s", batch[0], exc)
                self._record_failure(batch[0], exc)
                summary.failed_now += 1
                return
            log.warning("Batch of %d failed (%s); retrying items one by one.", len(batch), exc)
            for key in batch:
                self._process_batch([key], summary)
            return
        for key, result in zip(batch, results):
            self._commit(key, result)
            summary.processed += 1

    def _log_progress(self, summary: RunSummary, total: int, done_before: int, t0: float, now: float) -> None:
        n = summary.processed
        done = done_before + n
        elapsed = max(now - t0, 1e-6)
        rate = n / elapsed
        remaining = total - done - summary.failed_now
        eta = remaining / rate if rate > 0 else float("nan")
        log.info(
            "[%s] %d/%d done (%.1f%%), %d failed this run, %.1f items/min, ETA %s",
            self.stage.name, done, total, 100.0 * done / max(total, 1), summary.failed_now,
            rate * 60, _fmt_duration(eta),
        )


def _fmt_duration(seconds: float) -> str:
    if seconds != seconds or seconds == float("inf"):  # NaN / inf
        return "unknown"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
