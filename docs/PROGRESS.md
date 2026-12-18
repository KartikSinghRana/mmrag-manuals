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

Long jobs registered so far, with their exact resume commands. Each is safe to re-run: finished items are skipped.

| Stage | What it does | Resume / run command | Measured runtime |
|---|---|---|---|
| `parse` | Docling over the 944 selected pages, in 101 chunks of 10 pages | `python -m scripts.jobs run parse` | 10.6 min |
| `describe_figures` | One VLM description per figure crop (1,336 items) | `python -m scripts.jobs run describe_figures` | 34.4 min |
| `embed_text` | bge-m3 over the retrieval units; assembles dense + BM25 index (9,965 texts) | `python -m scripts.jobs run embed_text` | 3.1 min |
| `embed_images` | SigLIP over the figure crops (1,336) | `python -m scripts.jobs run embed_images` | 2.9 min |
| `eval:<cfg>:<split>` | Answers every question of a split with config A/B/C/D (`results/raw/eval_<cfg>_<split>.jsonl`) | `python -m scripts.jobs run eval:D:test` | test, 120 questions, including model load: A 6.1 min, B 6.0 min, C 10.4 min, D 10.8 min. Dev, 30 questions: A 1.9, B 2.1, C 3.5, D 3.5 min |
| `judge:<cfg>:<split>` | LLM judge scores for one config's answers (`results/raw/judge_<cfg>_<split>.jsonl`) | `python -m scripts.jobs run judge:D:test` | test, 120 answers: 1.2–1.5 min per config; dev: 0.4–0.5 min |
| `eval:C-noverify:<split>`, `eval:D-noverify:<split>` | Post-hoc ablation: C or D with the verifier off | `python -m scripts.jobs run eval:C-noverify:test` (then `judge:C-noverify:test`; same for D and for `dev`) | test: 9.9 min (C), 10.2 min (D); judge 1.4 min each |

Everything in order (resumable; stops at the first stage that stops or fails): `python -m scripts.run_all`.

After changing structure rules, rebuild the element store without Docling: `python -m scripts.build_store`, then re-run `embed_text` (only changed texts are re-embedded) and `python -m scripts.build_graph` (seconds).

## 2026-12-18 — Phases 8b and 10: test results, verifier ablation, failure analysis, docs

**Done**
- **Test 2×2** (120 questions, settings frozen on dev; `results/results_table.md`, `results/results.csv`, 3 charts in `results/figures/`):
  - Warning recall: A 0.583, B 0.917, C 0.861, D 0.889. Paired B − A +0.333 [+0.11, +0.56].
  - Judge correctness: A 0.917, B 0.929, C 0.829, D 0.838. Paired C − A −0.087 [−0.15, −0.02].
  - Abstention precision: A/B 1.000, C 0.538, D 0.560. C abstained on 12 answerable questions and D on 11, every one forced by the verifier.
  - Latency p50: A 1.88 s, B 2.08 s, C 4.44 s, D 4.73 s; LLM calls 1 / 1 / 3.90 / 3.87.
- **Post-hoc verifier-off ablation** (`eval:C-noverify:*`, `eval:D-noverify:*`; D-018):
  - Judge correctness with the verifier off: C 0.921, D 0.912. Abstention precision returns to 1.000.
  - Without the verifier, the agent matches single-pass RAG: C-noverify − A +0.004 [−0.05, +0.05].
  - The verifier caught one unanswerable question per config (un-018) and cost 11–13 answers. Its repair round never raised a score.
- **Run-to-run variation found and reported (D-018).** The agent's analyze step did not reproduce its sub-queries in the rerun: 11 (C) and 9 (D) of 120 test contexts differed, with recall unchanged. Answers were byte-identical wherever the context was identical and the verifier passed the first answer (C 96/96, D 95/95).
- **Failure analysis:** `results/failure_analysis.md` has 19 cases, a root-cause table, the ablation, the fixes (not applied) and the judge-bias note. `results/failures_{test,dev}.md` list every failing question with traces (test 49, dev 9).
- **Judge calibration:** `eval/judge_calibration.jsonl` holds 25 judged rows (config D). Cited figures now include their printed labels and crop path, so a human can check values. `results/judge_agreement.md` is pending until the human scores are filled in.
- **Fixes during the test run** (D-018):
  - numeric EM on unitless ranges with an en dash (metric only; all eval stages re-scored by re-assembling);
  - judge reply with an unescaped inch mark (parser fallback; 3 items re-judged).
- **Demo checked end to end** through Streamlit's agent API (D, B and C questions): answer, citations, figure crop, page preview with outline, trace.
  - Fixed: figure crops were looked up at the wrong path (crops live under `data/parsed/`).
  - An abstention now shows "Closest evidence" and the generator's own text instead of "Citations".
  - First question: 68 s cold, 32 s after a restart (model loading); warm questions 1.1–5 s.
- **Docs:** README results, limitations and measured runtimes; REPORT_NOTES sections 5 and 6; VIVA_QA results questions. Every number was checked against `results/results_table.md` by script.
- **Tests:** 70 pass. New: report tally, abstention view, figure crop rendering. The Ctrl+C test now clears a stale signal wake-up fd left by the AppTests (it caused a spurious warning on Windows).

**C: free:** 8.88 GB. No folder this project could write to on C: has grown.

**Resume commands for this phase:** `python -m scripts.jobs run eval:<cfg>:test` and `judge:<cfg>:test` for cfg in A, B, C, D, C-noverify, D-noverify; then `python -m eval.report`, `python -m eval.charts`, `python -m eval.failures --split test` (and `--split dev`), `python -m eval.judge_calibration`, `python -m eval.judge_agreement`.

**Next (needs you):** fill in `human_correctness` and `human_faithfulness` in `eval/judge_calibration.jsonl`, then run `python -m eval.judge_agreement`. Stretch items remain open: reranker ablation, parser fixes, out-of-domain slice.

## 2026-12-18 — Phases 5, 6, 7 and 9: configs A–D, agent, verifier, evaluation, demo

**Done**
- **One entry point:** `mmrag.pipeline.answer(question, config, verify)` for A (standard RAG), B (graph RAG), C (LangGraph agent + verifier) and D (agent + graph + verifier). All four share the prompt, the context budget and the generator (D-018).
- **Agent** (`src/mmrag/agent/`): analyze → route → retrieve → sufficiency (≤ 2 extra rounds) → generate → verify. Tools: `vector_search`, `table_lookup`, `figure_search`, `warning_search`; D adds `graph_expand`.
- **Verifier** (`src/mmrag/verification/verifier.py`): citations, numbers with units, a yes/no VLM figure check, one repair round and then abstention. D also appends graph-linked advisories the answer left out.
- **Evaluation:** `eval:<cfg>:<split>` and `judge:<cfg>:<split>` job stages. `eval.report` (bootstrap CIs, paired differences), `eval.charts` (3 PNGs), `eval.failures` (failure cases with traces), `eval.judge_calibration` + `eval.judge_agreement` (human vs judge).
- **Dev 2×2** (`results/results_table.md`):
  - Warning recall: A 0.21, B 0.63, C 1.00, D 1.00.
  - Abstention recall: A/B 0.80, C/D 1.00. D abstained on one answerable question (mh-015) after a failed repair, so its abstention precision is 0.83.
  - Judge fully correct: A 0.87, B 0.90, C 0.97, D 0.93.
  - Latency p50: A 1.8 s, B 1.9 s, C 4.5 s, D 4.7 s.
- **Dev-only tuning, then frozen** before any test run. D-018 lists every dev-driven change. un-015 was replaced because it was partly answerable (the split is unchanged).
- **Demo:** `python -m scripts.demo` opens the Streamlit app (`app/streamlit_app.py`). It shows the answer with numbered citations, the figure crops, the source page with the cited element outlined, the trace, and latency/calls/tokens. Two AppTest checks run without models (`tests/test_demo_app.py`).
- **`python -m scripts.run_all`:** builds everything, evaluates both splits and writes the reports. Resumable.
- **Tests:** 62 pass.
- `results/raw/eval_*.jsonl` and `judge_*.jsonl` are now committed (a few MB), so every table and chart can be regenerated without a GPU.

**C: free:** 8.92 GB (other software freed space since the last entry; no project cache on C: grew).

**Next:** the test 2×2 and judges (running), then the report, charts, failure analysis, judge calibration, README, REPORT_NOTES and VIVA_QA.

## 2026-12-18 — Phases 3 and 4: indexes and graph

**Done**
- **Figure descriptions:** `describe_figures` finished: 1,336 of 1,336 done, 0 failed, 34.4 min.
- **Indexes (D-016):**
  - `embed_text`: 9,977 units, 3.1 min. It assembles `data/indexes/` (units.jsonl, dense vectors, BM25).
  - `embed_images`: 1,336 SigLIP vectors, 2.9 min.
  - Hybrid search: dense + BM25 + image, RRF, then the reranker; 0.22 s per question.
- **Dev retrieval check** (`results/retrieval_dev.md`):
  - Recall@10 is 1.00.
  - Recall@5 is 0.92 for the configured pipeline.
  - All@10 (every evidence piece in the top 10) is 0.76; warning questions 0.00, multihop 0.50.
- **Graph (D-017):** `python -m scripts.build_graph` builds 30995 edges in about 8 s. `results/graph_report.md` has the counts by type and rule, the 2 unresolved references (Figure 7-35, a known parse gap) and 5 subgraph pictures (`results/figures/graph_*.png`).
- **Graph coverage:**
  - 64 of 65 advisories are linked to content.
  - On dev, expanding from the gold evidence reaches 5 of 7 required advisories.
- **`estimate_runtime --write-card`** now writes the runtime table into DATASET_CARD.md.
- **Tests:** 44 pass. New ones cover graph rules, graph_expand, the entity extractor, hybrid fusion/filter/rerank with fake encoders, and unit text.

**Notes**
- The committed parse report predated the header-row fix. It was regenerated: 13,502 elements and 1,270 table rows (was 13,499 and 1,267); the docs are updated.

**C: free:** 9.41 GB. The 1 GB drop since Phase 8a came from other software (browser profile, Google Drive, phone sync; `python -m scripts.check_disk --who`). No project cache on C: grew.

**Next:** Phase 5, the `answer()` interface with configs A and B, then `eval/metrics.py` and `run_eval` stages, then A vs B on test.

## 2026-12-18 — Phase 8a: QA set written, linked and audited

**Done**
- **150 questions** in `eval/qa_source.yaml` (D-015): text 30, table 30, figure 23, multihop 22, warning 22, unanswerable 23. All were written before any index existed.
- **Linking:** `python -m eval.link_gold` resolves every evidence quote (0 unresolved) and writes `eval/qa.jsonl` and `eval/link_report.md`. The split is 30 dev / 120 test, stratified by type.
- **Unanswerable check:** `python -m eval.check_unanswerable` passes 23 of 23. No key term of any unanswerable question occurs in the elements or the raw PDF text (`eval/unanswerable_check.md`).
- **Audit:** every answer was re-read against its evidence. 3 claims corrected (warn-015, un-020, warn-009) and warn-001 rewritten. Missing step quotes were added to several warning questions. 10 lines that YAML cut at " #" are now quoted, and `link_gold` now rejects an unquoted `#` in free text (new test).
- **Review page:** `python -m eval.make_review` writes `eval/REVIEW_ME.md`: 25 seeded random questions with evidence text and crop paths, plus 11 more that I flagged as uncertain. The sample IDs are in `eval/review_sample.json` and will be reused for judge calibration.
- **Parser fixes found while writing questions** (PARSE_INSPECTION, D-014):
  - The stricter imperative test leaves 78 procedures / 450 steps (was 82 / 471); the removed lists were definitions.
  - Header rows that are really data: 3 bulleted lists in 30B fixed.
- **Tests:** 35 pass.
- **Figure descriptions:** a spot check of 6 descriptions (3 compared with the image) found the layout, labels and numbers right, but with small errors. The Pitts tail wheel was called "tandem landing gear", and one of the two vinyl layers in the windshield figure was missed. Descriptions are therefore used as retrieval text only, never as citable evidence.

**Open**
- `describe_figures` is still running. Resume: `python -m scripts.jobs run describe_figures`.

**C: free:** 10.41 GB; no project cache on C: has grown (`python -m scripts.check_disk`).

**Next:** Phase 3, the indexes (`embed_text`, `embed_images`, BM25 + FAISS, hybrid retrieval with RRF and the reranker).

## 2026-12-18 — Phases 1 and 2: corpus selected and parsed

**Done**
- **Corpus:** the PDFs were placed by hand. Checksums are recorded (`data/checksums.json`) and sources documented (`data/SOURCES.md`).
- **Profile:** `data/PROFILE.md` has per-chapter counts of figures, references, steps, advisories and text tables.
- **Selection:** 944 pages, 19 whole chapters (D-013): 30B 232, 31B 469, 32B 243.
- **Parse job:** `parse` ran over all 944 pages in 10.6 min with 0 failed chunks.
  - Result: 13,502 typed elements, including 1,336 figures, 112 tables / 1,270 rows, 78 procedures / 450 steps and 65 advisories.
  - All numbers are in `results/parse_report.md`. Design is in D-014.
- **Manual inspection:** 10 random pages read in full, plus targeted pages (`docs/PARSE_INSPECTION.md`). Fixes made from it:
  - caption linking
  - picture/table duplicates
  - merged side-by-side captions
  - stray caption prefixes
  - table title rows
  - panel references ("9-17A")
  - non-procedure numbered lists
  - continuations across page breaks

  Figure references resolve at 99.9% (1,690 of 1,692).
- **Advisory audit:** every Note/Caution/Warning line in the body text became a `warning` element (65). The other 34 regex hits are labels inside figures or tables.
- **`describe_figures`** (VLM description per figure) is built. The prompt was checked on 3 figures, then tightened so it doesn't guess at abbreviations. Running now.
- **New tests** for structure rules, fraction normalization, panel references and the QA split. 33 tests pass.

**Broken / open**
- One rotated full-page chart (30B p299, Figure 7-35) has no caption, because Docling dropped it. Accepted.
- Most advisories sit in prose procedures, not numbered ones (7 of 65 attach to a numbered procedure). Phase 4 will link advisories to their section and neighbouring paragraphs.

**C: free:** 10.43 GB (`check_disk`: no project folder on C: grew).

**Next**
1. Finish `describe_figures`. Then run `python -m scripts.estimate_runtime --from-runs describe_figures` and fill the runtime table in DATASET_CARD.md.
2. Phase 8a: write the 150-question QA set from the parsed pages (`eval/qa_source.yaml`), then run `python -m eval.link_gold`, split 30/120, and write REVIEW_ME.md.
3. Phase 3: indexes.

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
