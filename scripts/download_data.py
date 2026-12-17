"""Get the source PDFs into data/raw/ and verify them.

  python -m scripts.download_data            # download missing files (if a URL is set), verify all
  python -m scripts.download_data --record   # record sha256 of present files in data/checksums.json

Idempotent and resumable: an interrupted download continues from its .part file.
If a document has no verified URL in configs/data.yaml, place the PDF manually in
data/raw/ under its `filename` (from its `source_page`); this script then verifies it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

from mmrag.common.env import setup

setup()

from mmrag.common import config  # noqa: E402
from mmrag.common.log import setup_logging  # noqa: E402

log = logging.getLogger("download_data")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, user_agent: str) -> None:
    import requests

    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": user_agent}
    if have:
        headers["Range"] = f"bytes={have}-"
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # already complete
            pass
        else:
            r.raise_for_status()
            mode = "ab" if have and r.status_code == 206 else "wb"
            total = int(r.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
            from tqdm import tqdm

            with open(part, mode) as fh, tqdm(total=total or None, initial=have if mode == "ab" else 0,
                                              unit="B", unit_scale=True, desc=dest.name) as bar:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
                    bar.update(len(chunk))
                fh.flush()
                os.fsync(fh.fileno())
    os.replace(part, dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="record checksums of present files")
    args = ap.parse_args()
    setup_logging()
    cfg = config.load("data")
    raw = config.path(cfg["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    ck_path = config.path(cfg["checksums"])
    checksums: dict[str, str] = json.loads(ck_path.read_text("utf-8")) if ck_path.exists() else {}
    ok = True
    for doc in cfg["documents"]:
        dest = raw / doc["filename"]
        if not dest.exists():
            if doc.get("url"):
                log.info("Downloading %s from %s", doc["doc_id"], doc["url"])
                try:
                    download(doc["url"], dest, cfg.get("user_agent", "mmrag-manuals/0.1"))
                except Exception as exc:  # noqa: BLE001
                    log.error("Download of %s failed: %s (re-run to resume)", doc["doc_id"], exc)
                    ok = False
                    continue
            else:
                log.warning("%s missing: place %s in %s (source: %s)", doc["doc_id"], doc["filename"],
                            raw, doc["source_page"])
                if doc.get("candidate"):
                    continue
                ok = False
                continue
        digest = sha256_of(dest)
        size_mb = dest.stat().st_size / 1024**2
        known = checksums.get(doc["filename"])
        if known and known != digest:
            log.error("%s: checksum mismatch (expected %s, got %s)", dest.name, known, digest)
            ok = False
        elif not known and args.record:
            checksums[doc["filename"]] = digest
            log.info("%s: recorded sha256 %s (%.1f MB)", dest.name, digest[:16], size_mb)
        else:
            log.info("%s: OK (%.1f MB, sha256 %s)", dest.name, size_mb, digest[:16])
    if args.record:
        ck_path.write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
