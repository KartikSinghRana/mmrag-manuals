"""Launch the Streamlit demo.

    python -m scripts.demo            # http://localhost:8501
    python -m scripts.demo --port 8600

Needs the built indexes and graph (python -m scripts.run_all) and Ollama running with the VLM
(python -m scripts.setup_ollama_model). The first question loads bge-m3, SigLIP and the reranker (~20 s).
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from mmrag.common import config
from mmrag.common.env import setup


def main(argv: list[str] | None = None) -> int:
    setup()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8501)
    a, extra = ap.parse_known_args(argv)
    app = config.path("app/streamlit_app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(a.port),
           "--server.address", "127.0.0.1", *extra]
    return subprocess.call(cmd, cwd=str(config.path(".")))


if __name__ == "__main__":
    raise SystemExit(main())
