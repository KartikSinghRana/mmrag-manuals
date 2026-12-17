"""Pre-download every model in configs/models.yaml into HF_HOME (on D:).

  python -m scripts.download_models            # all models
  python -m scripts.download_models --only vlm

Idempotent: huggingface_hub skips files that are already complete and resumes
partial downloads, so re-running after an interruption is safe.
"""

from __future__ import annotations

import argparse
import logging

from mmrag.common.env import setup

setup()

from huggingface_hub import snapshot_download  # noqa: E402

from mmrag.common import config  # noqa: E402
from mmrag.common.log import setup_logging  # noqa: E402

log = logging.getLogger("download_models")

# Skip ONNX exports and duplicate weight formats we never load.
IGNORE = ["onnx/*", "*.onnx", "*.onnx_data", "openvino/*", "*.msgpack", "*.h5", "tf_model*", "flax_model*",
          "rust_model*", "*.ot", "imgs/*"]


def model_ids(only: str | None) -> dict[str, str]:
    m = config.load("models")
    ids = {
        "vlm": m["vlm"]["hf"]["model_id"],
        "text_embedder": m["text_embedder"]["model_id"],
        "image_embedder": m["image_embedder"]["model_id"],
        "reranker": m["reranker"]["model_id"],
        "tiny_4bit_test": "Qwen/Qwen2.5-0.5B-Instruct",
    }
    if only:
        ids = {k: v for k, v in ids.items() if k == only}
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="one of: vlm, text_embedder, image_embedder, reranker, tiny_4bit_test")
    args = ap.parse_args()
    setup_logging()
    for role, repo in model_ids(args.only).items():
        log.info("Downloading %s (%s)...", repo, role)
        path = snapshot_download(repo, ignore_patterns=IGNORE)
        log.info("  -> %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
