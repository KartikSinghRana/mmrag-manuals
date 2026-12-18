# PLAN: phase checklist

The approved plan in full: the master brief (`../claude_code_master_prompt.md`) plus the decisions in `DECISIONS.md`.

Legend:
- `[x]` done
- `[ ]` to do
- `[~]` partial
- `[-]` deferred, with the reason given

Order of work:
- The QA set (Phase 8a) is written right after parsing and before any tuning (D-007).
- **MVP:** Phases 0–5, Phase 8a, and the evaluation of A vs B.
- **Full:** Phases 6, 7, 8b, 9 and 10.

## Phase 0: Setup
- [x] Set the cache env vars to D: (persistent), plus TEMP/TMP per process (`scripts/env.ps1`, `mmrag.common.env`)
- [x] uv + Python 3.11, `pyproject.toml`, `uv.lock`, `requirements.txt`
- [x] Repo skeleton, `.gitignore`, `.gitattributes`, CLAUDE.md, PLAN/PROGRESS/DECISIONS
- [x] `git init`
- [x] `scripts/check_disk.py` (+ the baseline in `logs/disk_baseline.json`)
- [x] `scripts/check_repo_size.py`
- [x] `scripts/check_env.py`:
  - [x] torch, CUDA and sm_120
  - [x] matmul
  - [x] bnb `Linear4bit` and a tiny 4-bit model
  - [x] Qwen3-VL-8B 4-bit image prompt, tok/s and peak VRAM
  - [x] all models loaded together
- [x] VLM backend gate decision logged: hf NF4 failed decode speed (9.9 tok/s), Ollama passed (143.7 tok/s) (D-010, D-011)
- [x] Job framework (`mmrag.jobs`): atomic per-item checkpoints, resume, Ctrl+C, STOP file, logs, `scripts.jobs status|run|stop`
- [x] Tests: resume after a simulated interrupt, a hard kill in a subprocess, STOP honoured, stale STOP ignored
- [x] Commit

## Phase 1: Dataset
- [x] `scripts/download_data.py` (idempotent, sha256). The PDFs were placed by hand because faa.gov refuses scripted downloads.
- [x] `scripts/profile_pdfs.py`, reporting per document and per chapter (`data/PROFILE.md`)
- [x] Select 600–1,000 pages and record the page ranges in `configs/data.yaml`: 944 pages, 19 chapters (D-013)
- [x] `data/SOURCES.md`, `data/DATASET_CARD.md`
- [~] `scripts/estimate_runtime.py`, with its table in DATASET_CARD.md (parse measured; other stages are measured as they are built)
- [x] Commit (together with Phase 2)

## Phase 2: Parse
- [x] Docling parse stage (resumable 10-page chunks): 944 pages in 10.6 min, 0 failures
- [-] PyMuPDF fallback parser: not needed, because Docling parsed every chunk. PyMuPDF supplies fonts, page labels and figure text instead (D-014).
- [x] Typed elements (13,502):
  - [x] headings with levels from font styles, and a section_path whose chapter comes from the PDF outline
  - [x] paragraphs, with continuations merged
  - [x] procedure steps (imperative test; 78 procedures / 450 steps)
  - [x] warnings with severity (65)
  - [x] tables, both full and per row (112 tables / 1,270 rows)
  - [x] figures with crops and `inner_text` (1,336)
  - [x] captions, linked in 4 rounds
- [-] Image-table transcription stage: not needed. Every table has a text layer. Table-like pictures keep their text in `inner_text` (DATASET_CARD).
- [~] Figure description stage (VLM, resumable): built and running (`describe_figures`)
- [x] `scripts/parse_report.py` (`results/parse_report.md`)
- [x] `scripts/inspect_pages.py`, plus a manual inspection of 10 or more pages (`docs/PARSE_INSPECTION.md`)
- [x] Fix the worst parse errors: caption linking, picture/table duplicates, merged captions, table title rows, panel references
- [x] Commit

## Phase 8a: QA set (before tuning)
- [x] 150 questions written from rendered pages and raw text, in the target type mix (`eval/qa_source.yaml`, D-015)
- [x] `eval/link_gold.py`, which resolves quotes to element IDs: 0 unresolved; guards against YAML `#` truncation
- [x] `eval/check_unanswerable.py`: 23 of 23 unanswerable questions have none of their key terms in the corpus
- [x] A stratified 30 dev / 120 test split (seed 20261218)
- [x] Every answer audited against its evidence text; 3 claims corrected, 1 rewrite, missing evidence quotes added
- [x] `eval/REVIEW_ME.md` (25 seeded random questions + 11 more flagged) via `eval/make_review.py`; the sample is saved in `eval/review_sample.json` for judge calibration
- [x] Commit

## Phase 3: Embeddings and index
- [x] `embed_text` stage (bge-m3; content-hash keys, 9,977 units in 3.1 min)
- [x] `embed_images` stage (SigLIP, 1,336 crops in 2.9 min) + the caption/labels/description text in each figure's unit (D-016)
- [x] BM25 (bm25s) + FAISS
- [x] Hybrid search: RRF, then the reranker (`retrieval/hybrid.py`); figure-only search
- [x] Retrieval sanity script on dev (`scripts/retrieval_sanity.py`, `results/retrieval_dev.md`), with All@10
- [x] Commit

## Phase 4: Graph
- [x] Edges (rules only, D-017; `python -m scripts.build_graph`):
  - [x] PART_OF
  - [x] NEXT_STEP
  - [x] HAS_WARNING (procedure, adjacent steps, section, neighbours, lead-in lists)
  - [x] REFERENCES
  - [x] CAPTION_OF
  - [x] SPECIFIES
  - [x] MENTIONS (pattern + heading-term entities)
- [x] `graph_expand` (always includes warnings; budget for everything else)
- [x] `scripts/graph_report.py` (counts, unresolved references, 5 subgraph PNGs, dev advisory reachability)
- [x] Commit

## Phase 5: Configs A and B, plus eval
- [x] `answer()` interface, `AnswerResult`
- [x] Config A (standard RAG), config B (graph RAG)
- [x] Generator evidence = caption + labels for figures; VLM descriptions only labelled as machine-written (D-016)
- [x] `eval/metrics.py`, `eval/run_eval.py` (resumable job stages), `eval/judge.py`, `eval/report.py`
- [x] Tuning on dev only (D-018 lists every dev-driven change), then frozen
- [x] A vs B on test (run together with C and D, after all four were frozen)
- [x] **MVP commit** (folded into ae34227: C and D were built before the first test run)

## Phase 6: Agent (C, D)
- [x] LangGraph state machine: analyze → route → retrieve → sufficiency (≤2 retries) → generate → verify
- [x] Tools: `vector_search`, `table_lookup`, `figure_search`, `warning_search`, `graph_expand` (D only)
- [x] Commit (ae34227)

## Phase 7: Verify and abstain
- [x] Numeric check, figure yes/no check, warning check (graph-linked advisories appended in D), abstention
- [x] Commit (ae34227)

## Phase 8b: Experiments
- [x] Full 2×2 on test, bootstrap 95% CIs
- [x] `results/results_table.md`, `results/results.csv`, 3 charts
- [x] `results/failure_analysis.md` (19 cases)
- [x] Judge calibration: `eval/judge_calibration.jsonl` + `eval/judge_agreement.py` (human scores pending: to be filled in by the user)
- [x] Post-hoc verifier-off ablation (`C-noverify`, `D-noverify`; D-018)
- [x] Commit

## Phase 9: Demo
- [x] `app/streamlit_app.py`, `python -m scripts.demo` (AppTest checks in tests/test_demo_app.py; end-to-end check through the agent API)
- [x] Commit

## Phase 10: Docs
- [x] README (Mermaid diagram, setup, run_all, long jobs, results, limitations, publishing to GitHub)
- [x] `docs/REPORT_NOTES.md`, `docs/VIVA_QA.md`
- [x] Commit

## Stretch
- [ ] Reranker ablation
- [ ] Error-driven parser fixes
- [ ] Out-of-domain slice
