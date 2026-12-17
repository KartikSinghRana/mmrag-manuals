# CLAUDE.md: project memory

**Project:** "Agentic Graph-Enhanced Multimodal RAG over Technical Manuals". The title is fixed.

The system answers questions about technical manuals from text, tables and figures. Each answer is verified and cites its evidence (page, section, figure/table ID), or the system abstains.

The source of truth for this project is in `docs/`. **Re-read `docs/PLAN.md` and `docs/PROGRESS.md` before each phase.**
- `docs/PLAN.md`: the phase checklist.
- `docs/PROGRESS.md`: a dated log of what's done, what's broken, what's next, and the resume commands.
- `docs/DECISIONS.md`: every non-trivial choice, its alternatives, and why it was made.
- The original brief is in `../claude_code_master_prompt.md`.

## Machine and conventions
- Native Windows, PowerShell, RTX 5080 (16 GB, sm_120). No WSL, no bash scripts, no Makefile.
- The repo path contains a space (`D:\NTCC Capstone Project\mmrag-manuals`). Use `pathlib` everywhere and quote paths in PowerShell.
- **Nothing large goes on C:** (it has about 12 GB free).
  - Caches: `HF_HOME=D:\hf_cache`, `UV_CACHE_DIR=D:\uv_cache`, `PIP_CACHE_DIR=D:\pip_cache`, `TORCH_HOME=D:\torch_cache`, `TRITON_CACHE_DIR=D:\triton_cache`, `OLLAMA_MODELS=D:\ollama_models`.
  - TEMP/TMP is `D:\tmp`, set per process only.
  - Every entry point calls `mmrag.common.env.setup()` first.
- Python 3.11 runs from `.venv` (uv-managed). uv is installed at `%APPDATA%\Python\Python310\Scripts\uv.exe`. `. .\scripts\env.ps1` puts it on PATH.
- All model names, paths, k values and thresholds live in `configs/*.yaml`. Never hard-code them.
- Use `logging`, not print, except in CLI report scripts. Use type hints and pydantic schemas (`mmrag.common.schemas`).
- Seeds are fixed and temperature is 0 for anything evaluated.
- **Every slow stage is a resumable job** (`mmrag.jobs`):
  - per-item atomic checkpoints in `work/<stage>/items`
  - clean stop on Ctrl+C or a `STOP` file at the repo root
  - logs in `logs/`
- Never fabricate numbers. Results come only from scripts in this repo.
- Commit locally at the end of each phase, after `python -m scripts.check_repo_size`. Never push.

## Commands (from the repo root, after `.\.venv\Scripts\Activate.ps1`)
- `python -m scripts.check_env`: GPU, 4-bit and VLM smoke test, VRAM, disk.
- `python -m scripts.check_disk`: confirm nothing large is landing on C:.
- `python -m scripts.jobs status | run <stage> | stop`: long-job control.
- `python -m scripts.run_all`: the full, resumable pipeline.
- `python -m scripts.demo`: the Streamlit app.
- `python -m pytest -m "not slow"`: fast tests. `python -m pytest` runs everything.
