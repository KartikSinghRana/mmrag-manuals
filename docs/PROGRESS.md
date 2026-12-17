# PROGRESS

This is a dated log of what's done, what's broken, and what's next. Newest entries go at the top.

How to resume any long job: run these from the repo root in PowerShell.

```powershell
Set-Location "D:\NTCC Capstone Project\mmrag-manuals"
. .\scripts\env.ps1
.\.venv\Scripts\Activate.ps1
python -m scripts.jobs status            # done/total, failed items, last run per stage
python -m scripts.jobs run <stage>       # start or resume; re-running continues where it stopped
python -m scripts.jobs stop              # or create the file STOP in the repo root
```

No long-job stages are registered yet; they arrive in Phase 2 (parse, describe_figures, ...).

## 2026-12-17 — Phase 0 complete

**Done**
- **VLM gate passed on Ollama** (D-010, D-011):
  - Model: `mmrag-qwen3-vl-8b-instruct`, built from Qwen's official Instruct GGUF (Q4_K_M + F16 projector).
  - 143.7 tok/s; 8.95 GB of VRAM; correct image answer.
  - All four models load together with 1.4 GB of the card still free.
  - Numbers: `results/env_check.json`, `results/bench_decode.json`.
- The in-process HF NF4 path still works (9.9 tok/s, 6.3 GB peak) and remains available as `vlm.backend: hf`.
- The CUDA JIT cache is redirected to `D:\cuda_cache` (D-012). `check_disk` now watches it and attributes C: changes (`--who`).
- Tests: 22 pass (`python -m pytest`). They cover job resume/kill/STOP, the numeric verifier, reference resolution, RRF, and the BM25/FAISS indexes.
- Generic components are ready for later phases:
  - `verification/numeric.py`
  - `graph/refs.py`
  - `retrieval/fusion.py`
  - `indexing/bm25.py` and `indexing/vector_index.py`
  - `generation/vlm.py` (hf and ollama backends)
  - `common/models.py` (lazy load/unload)

**Broken / blocked**
- **faa.gov refuses automated requests from this environment** (HTTP 403 to the fetch tool; a direct request was not permitted). The four candidate PDFs are listed in `configs/data.yaml` with their FAA source pages, and the URLs are still unverified.
  - `python -m scripts.download_data` downloads any document that has a `url`, or verifies a PDF placed by hand in `data/raw/` under its `filename`. `--record` stores the checksums.
- `ollama pull` from the Ollama registry stalls on this connection, so models are built from HF GGUFs instead (D-011).

**C: free:** 6.41 GB at the new baseline (2026-12-17 23:48). The earlier drop came from other software (D-012).

**Next (Phase 1)**
1. Get the PDFs into `data/raw/`.
2. Run `python -m scripts.download_data --record`, then `python -m scripts.profile_pdfs --tables`.
3. Select 600–1,000 pages and write `SOURCES.md`, `DATASET_CARD.md` and the runtime estimates.

## 2026-12-16 — Phase 0 started

- Cache env vars point to D:. Python 3.11.18 is installed via uv. The deps are locked (torch 2.11.0+cu128, transformers 5.27.1, bitsandbytes 0.51.0, docling 2.159.1).
- Built the job framework and `scripts.jobs`. Ran `git init`.
- The quick GPU checks pass: CUDA 12.8, sm_120, bf16 matmul, bnb `Linear4bit`, and a tiny 4-bit model.
- transformers 5 Hub kernels need triton, which isn't available here; they are disabled with `USE_HUB_KERNELS=NO` (D-009).
- In-process Qwen3-VL-8B NF4 decoding measured 9.9 tok/s, below the 15 tok/s gate. The cause is kernel-launch overhead on Windows, not bnb (D-010). The Ollama fallback was started.
