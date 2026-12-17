"""Create the project's Ollama VLM from Qwen's official GGUF files on Hugging Face.

  python -m scripts.setup_ollama_model

Why: `ollama pull qwen3-vl:8b-instruct` stalls on this connection, and the
default `qwen3-vl:8b` tag is the Thinking variant (docs/DECISIONS.md D-011).
This downloads Qwen/Qwen3-VL-8B-Instruct-GGUF (Q4_K_M weights + F16 vision
projector) into HF_HOME (D:) and registers it with Ollama under the name in
configs/models.yaml (vlm.ollama.model). Idempotent.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from mmrag.common.env import setup

setup()

from huggingface_hub import hf_hub_download  # noqa: E402

from mmrag.common import config  # noqa: E402
from mmrag.common.log import setup_logging  # noqa: E402

log = logging.getLogger("setup_ollama_model")

REPO = "Qwen/Qwen3-VL-8B-Instruct-GGUF"
WEIGHTS = "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
PROJECTOR = "mmproj-Qwen3VL-8B-Instruct-F16.gguf"


def ollama_exe() -> str:
    exe = shutil.which("ollama") or r"D:\ollama\ollama.exe"
    if not Path(exe).exists():
        raise SystemExit("Ollama not found. Install it (see README) and re-run.")
    return exe


def main() -> int:
    setup_logging()
    name = config.get("models", "vlm.ollama.model")
    exe = ollama_exe()
    have = subprocess.run([exe, "list"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    if any(line.split()[0] == name for line in have.splitlines()[1:] if line.strip()):
        log.info("Ollama model %s already exists.", name)
        return 0
    weights = hf_hub_download(REPO, WEIGHTS)
    projector = hf_hub_download(REPO, PROJECTOR)
    modelfile = "\n".join([
        f"FROM {weights}",
        f"FROM {projector}",
        "RENDERER qwen3-vl-instruct",
        "PARSER qwen3-vl-instruct",
        "PARAMETER temperature 0",
        "",
    ])
    with tempfile.TemporaryDirectory() as td:
        mf = Path(td) / "Modelfile"
        mf.write_text(modelfile, encoding="utf-8")
        log.info("Creating Ollama model %s from %s + %s", name, WEIGHTS, PROJECTOR)
        env = dict(os.environ)
        r = subprocess.run([exe, "create", name, "-f", str(mf)], env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        print((r.stdout or "")[-2000:], (r.stderr or "")[-2000:])
        if r.returncode != 0:
            log.error("ollama create failed (exit %d)", r.returncode)
            return r.returncode
    log.info("Created %s", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
