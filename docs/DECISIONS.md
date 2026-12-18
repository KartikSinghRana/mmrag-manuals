# DECISIONS

Each entry records what was chosen, the alternatives, and why.

## D-001: Native Windows only; the repo lives in the open workspace (2026-12-16)
- **Chosen:** the repo is at `D:\NTCC Capstone Project\mmrag-manuals` (the user's choice). `[tool.uv] environments` is limited to `win32`.
- **Alternatives:** `C:\dev\mmrag-manuals` (the brief's example); `D:\dev\mmrag-manuals`; the workspace root itself.
- **Why:**
  - C: has only about 12 GB free.
  - The subfolder keeps everything inside the open VS Code workspace.
  - The path has a space, so all code uses `pathlib` and the PowerShell commands quote paths. If a tool ever fails on the space, the fallback is a junction to a no-space path, which would be logged here.
  - Long paths are already enabled (`LongPathsEnabled=1`).

## D-002: All large caches and temp files on D: (2026-12-16)
- **Chosen:**
  - Persistent user env vars: `HF_HOME=D:\hf_cache`, `UV_CACHE_DIR=D:\uv_cache`, `UV_PYTHON_INSTALL_DIR=D:\uv_python`, `PIP_CACHE_DIR=D:\pip_cache`, `TORCH_HOME=D:\torch_cache`, `TRITON_CACHE_DIR=D:\triton_cache`. `OLLAMA_MODELS=D:\ollama_models` is added only if Ollama gets installed.
  - TEMP/TMP is `D:\tmp`, set **per process only**, in `scripts\env.ps1` and `mmrag.common.env.setup()`.
  - `scripts/check_disk.py` watches the known C: cache locations against a baseline.
- **Alternatives:** setting TEMP globally for the user, which would affect every app; leaving the defaults on C:.
- **Why:** this is the user's instruction. The torch, model and Docling downloads total tens of GB.

## D-003: Python 3.11 via uv, pinned by uv.lock (2026-12-16)
- **Chosen:**
  - uv 0.13.13, already present in the user site of the system Python 3.10, runs `uv python install 3.11` (giving 3.11.18 on D:).
  - `pyproject.toml` has lower bounds; `uv.lock` and the exported `requirements.txt` pin exact versions.
  - torch and torchvision come from the explicit index `download.pytorch.org/whl/cu128`.
- **Alternatives:** venv + pip; conda.
- **Why:** uv gives fast, reproducible installs, with a lock file that pins the platform-specific CUDA wheels.
- **Locked key versions:** torch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 5.27.1, bitsandbytes 0.51.0, docling 2.159.1, sentence-transformers 6.3.0, faiss-cpu 1.16.1, langgraph 1.3.3, streamlit 1.68.0, bm25s 0.3.17.

## D-004: Exact vector search with FAISS IndexFlatIP, and BM25 with bm25s (2026-12-16)
- **Alternatives:** Qdrant local mode; ChromaDB.
- **Why:**
  - The corpus is about 10–30k elements, so exact inner-product search takes milliseconds.
  - faiss-cpu ships Windows wheels and needs no server.
  - bm25s is fast and pure numpy.

## D-005: sentence-transformers for bge-m3 and bge-reranker-v2-m3 (2026-12-16)
- **Alternatives:** FlagEmbedding.
- **Why:** it has fewer dependencies. Only the dense bge-m3 vectors are needed, because BM25 covers the lexical side. CrossEncoder supports the reranker directly.

## D-006: The VLM sits behind a backend interface (`hf` or `ollama`) (2026-12-16)
- **Chosen:** default HF transformers + bitsandbytes NF4 for Qwen3-VL-8B-Instruct. Phase 0 gates it on: loading, VRAM of 11 GB or less, and decode speed of at least about 15 tok/s.
- **Fallback:** Ollama `qwen3-vl:8b`.
- **Why:** no source confirmed bnb 4-bit on sm_120 under Windows. Switching backends is one config value.
- **Outcome of the gate:** recorded below in D-0xx after `scripts/check_env.py` runs.

## D-007: The QA set is written right after parsing, before indexing and tuning (2026-12-16)
- **Chosen:** each QA record stores verbatim evidence quotes and their pages. `eval/link_gold.py` resolves them to element IDs.
- **Alternatives:** writing the QA set in Phase 8, as in the brief's ordering; storing element IDs directly.
- **Why:** the questions must come from the pages, never from the retriever's output. Quotes keep the gold set valid even when parsing is re-run and element IDs shift.

## D-008: The long-job framework (2026-12-16)
- **Chosen:**
  - Every slow stage is a `Stage` with stable item keys.
  - Each item is checkpointed to `work/<stage>/items/<key>.json` by writing a `.tmp` file, flushing and fsyncing it, then calling `os.replace`.
  - `assemble()` sorts by key, so output is identical whether or not a run was interrupted.
  - A run stops on Ctrl+C (once to stop gracefully, twice to stop immediately) or on a repo-root `STOP` file. The file is honoured only if it is newer than the run's start time.
  - Failed items are retried up to `max_attempts` times.
- **Embedding exception:** vectors are computed in GPU batches (default 32) for throughput, but each vector is committed as its own item file. A kill loses at most the batch in flight, about one second of work.
- **Alternatives:** SQLite as the checkpoint store; one appended JSONL file.
- **Why:** this is the user's requirement (per-item atomic writes, resumable by re-running the same command). One file per item is the simplest store that is provably crash-safe on NTFS.

## D-009: Hub kernels are disabled (`USE_HUB_KERNELS=NO`) (2026-12-16)
- **Problem:** transformers 5.27 calls `kernelize()` by default during `from_pretrained`. That downloads `kernels-community/liger-kernels`, which imports `triton`, and triton has no Windows build in this environment, so model loading crashed with `ModuleNotFoundError: triton`.
- **Chosen:** `mmrag.common.env.setup()` sets `USE_HUB_KERNELS=NO` before any HF import, and plain PyTorch SDPA is used.
- **Alternatives:** installing `triton-windows`; passing `use_kernels=False` at every call site.
- **Why:** this is one switch in one place, and it also avoids running kernel code downloaded from the Hub.

## D-010: Ollama is the VLM backend; HF + bitsandbytes failed the decode-speed gate (2026-12-16)
- **Measured** by `python -m scripts.check_env` (`results/env_check.json`) and `python -m scripts.bench_decode --vlm` (`results/bench_decode.json`):
  - Qwen3-VL-8B-Instruct in bnb NF4 loads and works: it correctly read the label and colour in the test image, and peak VRAM was 6.33 GB.
  - It **decodes at only 9.0–9.9 tok/s**, below the gate of 15.
- **Root cause:** not bitsandbytes.
  - Kernel launch latency on this Windows/WDDM machine is about 21 µs, and the hardware itself is fine (114 TFLOPS bf16 matmul).
  - Eager-mode transformers decoding issues about 1,000+ small kernel launches per token, so it is launch-bound. Even Qwen2.5-0.5B in plain bf16 decodes at only 18.8 tok/s (16.2 tok/s in NF4).
  - CUDA graphs via torch.compile need triton or inductor for most backends, and their interaction with bnb is fragile.
- **Chosen:** Ollama 0.40.22, installed to `D:\ollama` with models in `D:\ollama_models`, serving Qwen3-VL-8B-Instruct as a 4-bit GGUF (the model `mmrag-qwen3-vl-8b-instruct`; see D-011 for why it isn't the library tag `qwen3-vl:8b`). llama.cpp uses fused kernels and CUDA graphs. The switch is `vlm.backend: ollama` in `configs/models.yaml`.
- **Kept in-process (PyTorch):** the bge-m3 embedder, the bge-reranker-v2-m3 reranker and SigLIP. These are batched encoder forward passes, where launch overhead is amortised.
- **Note:** `D:\ollama_models` already existed with the user's own models (nomic-embed-text, qwen3.5). They are left untouched.
- **Outcome of the gate with Ollama** (`check_env --backend ollama`, 2026-12-17, model `mmrag-qwen3-vl-8b-instruct`):

  | Measure | Result |
  |---|---|
  | Decode speed | **143.7 tok/s**, compared with 9.9 for HF NF4 |
  | VRAM used by the VLM | 8.95 GB (budget: 11) |
  | Image answer | correct: "BRAKE CALIPER", red |
  | VLM + bge-m3 + reranker + SigLIP loaded together | 1.4 GB of the card still free, with about 3 GB used by other apps |

  **The gate passes.**
- **Caveat:** the first image request after loading took about 130 s (model and projector load plus first CUDA setup). Later calls are fast. Long jobs warm the model once before timing.

## D-011: The VLM is built from Qwen's official Instruct GGUF, not the Ollama library tag (2026-12-17)
- **Problem 1:** the Ollama library tag `qwen3-vl:8b` is the **Thinking** variant (`/api/show` reports the parent model `...8b-thinking-q4_K_M` and the capability `thinking`). It spent the whole token budget on hidden reasoning and returned an empty answer. The brief specifies Qwen3-VL-8B-**Instruct**.
- **Problem 2:** `ollama pull qwen3-vl:8b-instruct` stalled repeatedly at 0% on this connection (the server log shows "part N stalled; retrying"). Hugging Face downloads ran normally.
- **Chosen:** `python -m scripts.setup_ollama_model` downloads `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Qwen3VL-8B-Instruct-Q4_K_M.gguf` plus `mmproj-Qwen3VL-8B-Instruct-F16.gguf`) into HF_HOME and runs `ollama create mmrag-qwen3-vl-8b-instruct`. The Modelfile has two `FROM` lines, `RENDERER`/`PARSER qwen3-vl-instruct`, and `temperature 0`. The resulting model reports the capabilities completion, vision and tools, with no thinking.
- **Safeguard:** `OllamaVLM` checks the model's capabilities when it starts. It refuses models without vision, and it sends `think: false` if a thinking-capable model is ever configured.
- **Why:** these are the official Qwen weights, the setup is reproducible from a fresh clone, and the model matches the brief.

## D-012: The CUDA JIT cache is redirected to D: (`CUDA_CACHE_PATH=D:\cuda_cache`) (2026-12-17)
- **Found:** `%APPDATA%\NVIDIA\ComputeCache` on C: grew by 0.5 GB during the Phase 0 GPU runs. CUDA caches PTX→SASS compilations there for sm_120.
- **Chosen:**
  - `CUDA_CACHE_PATH=D:\cuda_cache` is set as a persistent user variable and as a default in `env.setup()` and `env.ps1`.
  - The Ollama server was restarted so it picks up the change.
  - `check_disk` now watches the CUDA cache and Ollama's app-data folder.
- **Also found:** C: free space fell by about 5.6 GB between 16 and 17 Dec. `check_disk --who` attributes it to other software: a 10 GB DirectX shader cache, a 5.6 GB `app.skuza.vodka` DirectStorage cache, a 2 GB NVIDIA DX cache, and Discord/Spotify/VS Code updates. None of it came from this project.
- **Change to the check:** `check_disk` now **fails only when a folder this project could write to has grown**. A drop in overall C: free space is reported as a note, with `--who` available for attribution. The old baseline is kept as `logs/disk_baseline_2026-12-16.json`, and a new one was saved at 2026-12-17 23:48 (C: free 6.41 GB).

## D-013: The corpus is 944 pages from the three FAA AMT handbooks (2026-12-18)
- **Profiled** all three handbooks with `python -m scripts.profile_pdfs --tables` (`data/PROFILE.md`):
  - 2,229 pages in total, and 99% of them have a text layer, so OCR is not needed.
  - About 3,260 figure captions and 6,900 "Figure x-y" references.
  - **Zero "Table x-y" references.** These handbooks number tables as figures ("Figure 9-20. Flared fitting data" is a table).
  - Formal advisories (Note/Caution/Warning blocks) are **sparse**: 133 in all three books.
- **Selected** whole chapters, scored by numbered steps, advisories, tables and figures, while also keeping topic variety:
  - 30B: Ch 1, 6, 7, 8, 9, 10 (232 pages)
  - 31B: Ch 4, 9, 12, 13, 14, 15, 17 (469 pages)
  - 32B: Ch 4, 7, 8, 9, 10, 11 (243 pages)
  - The page ranges are in `configs/data.yaml` under `selection`. The total of 944 pages falls inside the brief's 600–1,000.
- **Left out:**
  - mathematics and physics theory (30B Ch 3, 5)
  - electricity theory (30B Ch 12, 174 pages, few procedures)
  - regulations and human factors
  - glossaries and indexes
  - 31B Ch 1–3, 5–8, 10, 11, 16
  - 32B Ch 1–3, 5, 6
- **Why:** the chosen chapters hold most of the procedures (brakes, rivets, fluid lines, ignition, propellers, fire protection) together with torque, size and limit tables and many figures. That gives every question type something to work with. The rest is theory text that would add pages without adding procedure, warning or table evidence.
- **Limitation, recorded in the dataset card:** because advisories are sparse, warning-type questions are capped by what the corpus contains. Each warning question uses a real advisory. None are invented to reach a quota.
- **Not added (for now):** AC 43.13-1B. It would add many specification tables and advisories, but it was not downloaded, and the three handbooks already meet the page target. If warning questions turn out too few, adding it is the first option.

## D-014: Parsing = Docling for layout + PyMuPDF for fonts, page labels and figure text; structure by rules (2026-12-18)
- **Docling 2.159** (`do_ocr=False`, TableFormer ACCURATE, CUDA, `images_scale=2`) gives layout items in reading order, table grids with header flags, and figure/table crops.
  - It runs as the resumable job `parse`, with items in 10-page chunks.
  - Chunks sit on a fixed page grid, so changing the selection keeps chunks that are already parsed.
- **What Docling does not give, and how it is filled:**
  1. **Heading levels:** every header comes out as level 1. The level is taken from the PyMuPDF span font instead (`heading_styles` in `configs/parsing.yaml`): red Arial-Bold 11 → L1, Helvetica-Bold 10 → L2, Times-BoldItalic 11 → L3. The PDF outline gives chapters.
  2. **Printed page labels** ("9-12"): Docling puts footers in its furniture layer, so they are read from the bottom margin with PyMuPDF.
  3. **Text inside figures** (part numbers, callouts): Docling leaves it out, so it is read with PyMuPDF from inside the figure box into `meta.inner_text`. This makes labels like "AN819 sleeve" searchable.
- **Caption linking:** Docling's own caption link failed on stacked tables. On 32B p210 it gave each caption to the table that follows it. The FAA puts captions *under* their figure, so linking runs in three rounds:
  1. the caption directly below, closest pairs first
  2. Docling's link
  3. the nearest caption on the same page

  There is a unit test that reproduces the 32B p210 case.
- **Procedures:** a run of numbered items (1, 2, 3, … in one section) counts as a procedure only if at least half of the items start with an imperative verb (`src/mmrag/parsing/imperative_verbs.txt`).
  - Other numbered lists, such as "types of drill bushing" or the light-sport aircraft requirements, become paragraphs with `meta.list_number`. Otherwise they would create false NEXT_STEP chains.
  - The imperative test (`is_imperative` in `parsing/structure.py`) was tightened after the QA-set audit found definition lists counted as procedures:
    - a conditional opener ("If", "When", "After", …) counts only when an imperative verb follows the first comma;
    - "Term-definition" items ("Wire group-two or more wires…") and "Term (explanation)" items are not instructions;
    - an item with a copula or modal in words 2–4 ("Charge rate is…") is not an instruction.
    Result: 78 procedures / 450 steps (was 82 / 471). The removed lists were all definitions or explanations (PARSE_INSPECTION).
- **Header rows that are really data:** when a table's only header row has the same shape as the body (the same bullet, or the same value-with-unit pattern in at least half of the body cells), it is treated as data and the headers are left empty. This fixed 3 bulleted lists that Docling set as tables (30B p227, p231, p235).
  - An advisory attaches to a procedure if it sits between its steps, just before step 1 (at most one intro paragraph in between), or just after the last step. The position is stored in `meta.advisory_position`.
- **Continuations:** a paragraph that starts in lower case is merged into the previous paragraph, step or advisory when that one has no closing punctuation. This repairs column and page breaks. Docling already merges within a page.
- **Text normalization:** the handbooks write fractions as superscript and subscript glyphs (³⁄₁₆), which Docling sometimes turns into "1 /16". Text is normalized to ASCII fractions ("3/16", "1-1/8") by one function, `mmrag.common.text.normalize_fractions`. The numeric verifier uses the same function, so both sides match.
- **Tables:** each table becomes one `table` element (caption plus markdown) and one `table_row` element per data row. Each row reads "Figure 9-20 (Flared fitting data): Tubing OD: 3/16; …; Torque: 30-40". That way a question about a single value can retrieve the row with its headers and label.
- **Structure is rebuilt without Docling:** `python -m scripts.build_store` re-runs the rules from the saved chunks in seconds.

## D-015: The QA set is hand-written as evidence quotes, then resolved to element IDs (2026-12-18)
- **Source of truth:** `eval/qa_source.yaml`. Each question carries a gold answer and verbatim evidence quotes with their PDF page. `python -m eval.link_gold` resolves each quote to element IDs and writes `eval/qa.jsonl`.
  - The quote is matched as a substring of the normalized element text (lower case, fractions and quotes normalized, punctuation spaced) on the stated page, with neighbouring pages allowed for continued elements.
  - The most specific element wins: a table row beats its table, a caption beats the surrounding text. A row also adds its table ID and a caption adds its figure ID, so figure accuracy and table recall can both be scored.
  - The gold set therefore survives re-parsing: changing element IDs only needs a re-link, not a rewrite. A quote that no longer resolves fails the link step loudly.
- **Written before any index existed** (D-007), from the element text and the rendered pages, so no question was shaped by what the retriever finds.
- **Type mix:** text 30, table 30, figure 23, multihop 22, warning 22, unanswerable 23 (150). The three handbooks are covered roughly in proportion to their pages. 5 questions need two handbooks (mh-010, mh-014, mh-016, mh-021, warn-006).
- **Warning questions** ask the procedural question a technician would ask, without mentioning the advisory. `required_warning_ids` lists the advisory the answer must carry, so warning recall tests whether the system brings it in unprompted.
- **Unanswerable questions** are in-domain and plausible (specific aircraft, part numbers or values the handbooks do not give). Each lists `absent_terms`; `python -m eval.check_unanswerable` checks with a whole-word search that none of them occurs in any element or in the raw PDF text of the selected pages (23 of 23 pass, `eval/unanswerable_check.md`). Five are deliberate near-misses where the corpus covers a neighbouring topic.
- **Gold avoids known PDF errors:** cells where the PDF itself prints a wrong or garbled value (Figure 9-20 "1-1/8" row, 31B p500 "11/4", 31B p196, the 30B torque table) are not used as gold values.
- **A few gold answers contain computed values** that are not printed (mh-001 25 gal, mh-008 5/16 in, fig-004 25% MAC). They test simple arithmetic over retrieved values; they are flagged in REVIEW_ME.
- **Audit:** every answer was re-read against its evidence text before the split was frozen. This found 3 wrong or unsupported claims (warn-015, un-020, warn-009), several answers whose steps lacked a quote (quotes added), 1 answer that mixed two steps (warn-001, rewritten), and 10 lines that YAML silently cut at " #" (now quoted; `link_gold` refuses an unquoted `#` in free text).
- **Split:** stratified by type, 30 dev / 120 test, seed 20261218. Tuning uses dev only.
- **Known limitations:** the questions and gold answers were written by Claude (the coding agent), not by an aviation maintenance expert. The human review of `eval/REVIEW_ME.md` is the check on them. Its 25 questions are a seeded sample (`eval/review_sample.json`) that is reused for judge calibration, where the judge's scores are compared with the reviewer's.

## D-016: Retrieval units, hybrid search and content-hash embedding keys (2026-12-18)
- **Units:** one per paragraph, procedure step, advisory, table, table row and figure (9,977). Captions and headings are not units: a figure's unit starts with its caption, and headings become the section prefix of every unit under them.
- **Unit text** = "[<handbook>] <section path>" + the content. For a figure the content is its caption, the labels printed inside it, and the VLM description.
- **The VLM descriptions help find figures but are never evidence.** The spot check (PROGRESS, 2026-12-18) found small errors in them. The generator gets the caption and labels as evidence; a description may only be shown labelled as machine-written. `units.use_descriptions` can switch them off for an ablation.
- **Signals:**
  - bge-m3 dense (FAISS IndexFlatIP, exact) and BM25 (bm25s with an English stemmer), 100 candidates each;
  - SigLIP text-to-image over figure crops, 20 candidates, weighted 0.5 in RRF because it only sees figures.
- **Fusion and reranking:** RRF with k=60, then bge-reranker-v2-m3 over the top 50 fused candidates (text clipped to 2,000 characters).
- **Figure search** (`search_figures`) restricts all three signals to figures and weights the image signal 1.0.
- **Embedding keys are content hashes of the unit text.** Re-running `embed_text` after a description or a parse rule changes re-embeds only the changed texts (9,977 units have 9,965 distinct texts).
- **Dev check** (`results/retrieval_dev.md`, 25 answerable dev questions):
  - Recall@10 = 1.00 for every fused variant.
  - Recall@5 = 0.96 for dense + BM25, and 0.92 for the configured pipeline.
  - All@10 = 0.76 (every evidence quote, gold figure and required advisory in the top 10). For warning questions All@10 is 0.00, for multihop 0.50.
  - Retrieval alone finds the main passage but not the advisory or the second hop. That gap is what the graph (D-017) is for.
  - With 25 questions one question is 0.04, so these variants are not separable on dev. The settings stay at the defaults above; no retrieval parameter was tuned.
- **QA records** now also carry `gold_evidence_groups` (one group per quote, gold figure and required advisory), which defines All@k. The split and the gold IDs are unchanged.

## D-017: The graph is built by rules; graph_expand always brings advisories (2026-12-18)
- **Nodes:** 13502 elements, 2071 sections, 78 procedures, 1018 entities.
- **Edges:** 30995. Every edge records the rule that made it (`results/graph_report.md`); no LLM is used.
  - PART_OF: 15642
  - MENTIONS: 10322
  - REFERENCES: 1630
  - CAPTION_OF: 1433
  - SPECIFIES: 1371
  - NEXT_STEP: 372
  - HAS_WARNING: 225
- **HAS_WARNING:** only 7 of the 65 advisories sit in a numbered procedure, so the edges come from four rules:
  - the procedure and the steps on both sides of an in-procedure advisory (FAA text puts an advisory both before the step it protects and after the step it qualifies);
  - the advisory's section;
  - its neighbours in the same section (2 content elements before, 1 after);
  - the list items that follow an advisory ending in ":".

  64 of 65 advisories are linked to at least one content element.
- **Entities** come from patterns (AN/MS/NAS part numbers, MIL specifications, alloy tempers, Halon agents) and from section-heading terms that occur in 2–120 elements (`graph/entities.py`).
  - Only entities with degree 2–25 serve as bridges in `graph_expand`, so common terms do not link everything.
  - 279 bridge entities link more than one handbook.
- **SPECIFIES:**
  - a table row specifies the entities it names;
  - a cited table specifies the procedure (if a step cites it) or the section that cites it.

  No numbered step cites a table in this corpus, so the second form is section-level only.
- **graph_expand** (`graph/expand.py`, settings in `configs/graph.yaml`):
  1. Advisories reached through the seed, its procedure or its section are always kept. They are never cut by the budget.
  2. Then, up to 30 elements: procedure context (the whole procedure if it has 12 steps or fewer, else ±2 steps), cited figures and tables, citing paragraphs, and entity bridges to other sections.
  3. Elements added this way bring only their own and their procedure's advisories, not their whole section's.
- **Structural dev check:** expanding from the gold evidence alone reaches 5 of 7 required advisories on the dev questions that need one. The misses are advisories several pages from the evidence (e.g. warn-011: evidence p687, caution p690). No edge connects them, so they must come from retrieval or from the agent's second search.


## D-018: One prompt for all configs; the agent and the verifier; how the metrics are computed (2026-12-18)
- **Shared generation** (`configs/pipeline.yaml`, `generation/prompt.py`). All four configs use the same system prompt, context budget (8 content items, 14,000 characters, 1,800 per item), image budget (the crops of the top 2 figures in the context are attached) and generator. They differ only in how the context is chosen.
  - Advisories always go into a separate "Safety advisories" block.
  - Every answer ends with an "Advisories:" section that lists the applicable advisories with citations, or says "none". This makes advisory inclusion explicit and measurable.
- **Config A:** the top 8 hybrid hits.
- **Config B:** the top 6 hybrid hits are the graph seeds. The pool is the hybrid hits plus the graph-added elements, reranked with the same cross-encoder. The context takes the top 8 from the pool, plus up to 4 graph advisories (element/procedure-level before section-level). The pool always contains A's candidates.
- **Agent, configs C and D** (`agent/`, LangGraph). Nodes: analyze (LLM, JSON plan), route (rules), retrieve, sufficiency (LLM, at most 2 extra rounds), generate, verify.
  - Tools: `vector_search`, `table_lookup`, `figure_search`, and `warning_search` (advisories only, used when the plan says the question is about doing a task). D also has `graph_expand`, used as in B.
  - The context interleaves the best hits of every query, round robin with the original question first, so each part of a multi-part question reaches the generator.
- **Verifier, on for C and D only** (`verification/verifier.py`, `configs/verify.yaml`). The 2×2 is graph × (agent + verifier).
  - Checks: the answer has citations; every number with a unit occurs in a cited excerpt; the VLM answers yes/no for one cited figure.
  - Table rows carry units in their headers, so a bare number also counts when the same excerpt names the unit.
  - A failed check triggers one regeneration with the failure as feedback; if it fails again, the system abstains.
  - D also appends advisories that the graph attaches to a cited element or its procedure when the answer left them out.
- **Abstention:** the answer starts with `INSUFFICIENT_EVIDENCE`, or its first sentence says the excerpts do not contain the answer. On dev the model often declined in prose instead of using the token (un-009, un-013). Both forms count.
- **Recall@k uses the context actually given to the generator, for every config.** The plan said that for the agent it would be "the union of retrieved items in order of first retrieval". That would credit the agent for items it retrieved but never gave the generator, and it is not comparable with A and B. The retrieval order is kept in the trace.
- **Figure accuracy = a gold figure is among the figures the answer cites.** On dev, mh-015 cited a different rivet chart that also supports the answer. This metric is strict where several figures are valid.
- **Warning recall** = the share of required advisories the answer cites, or restates (at least half of an advisory's content words appear in the answer). `advisories_cited` (mean advisories per answer) is reported next to it, so adding many advisories is visible.
- **Judge** (`eval/judge.py`): Qwen3-VL-8B, the generator's own model, scores correctness (against the gold answer) and faithfulness (against the excerpts the generator saw) on 0/1/2 at temperature 0. Abstentions are scored by rule. Its bias toward its own outputs is a stated limitation; `eval/judge_calibration.jsonl` and `eval/judge_agreement.py` measure agreement with a human on the 25 REVIEW_ME questions.
- **Dev-only iteration, then frozen.** Changes made after dev runs:
  - the Advisories section;
  - the stricter abstention instruction and prose-decline detection;
  - "cite the figure too";
  - "when in doubt, include the advisory";
  - the row→table expansion in `graph_expand`;
  - the agent's `warning_search`.

  The test split was not run until these settings were frozen.
- **QA fix found on dev:** the original un-015 was partly answerable. `check_unanswerable` missed the plural "chip detectors" and is now plural-aware. The question was replaced under the same id; the split is unchanged.
- **Metric fix found on dev, before any test result was looked at.**
  - The bug: numeric EM compared a unitless gold value (such as the range "30-50") with the raw answer text. An answer that wrote "30–50" with an en dash failed, although `normalize_numeric_text` exists for exactly this case. It happened on fig-013 in all four configs.
  - The fix: the comparison now uses normalized text, with a regression test in `tests/test_numeric_verifier.py`.
  - Re-scoring: an eval stage now recomputes its metrics from the stored answers when it assembles. Re-running a finished `eval:<cfg>:<split>` stage therefore re-scores it with the current `eval/metrics.py` without generating again.
  - System behaviour is unchanged: the verifier does not use this function.
- **Abstention detection was not changed after the freeze.** On dev un-013, A and B declined in prose ("The excerpts provided do not contain information about…"), and the detector does not recognise that wording. Those answers count as non-abstentions, and the failure analysis reports them.
- **Judge parser fix (test run).**
  - The bug: for fig-017, the judge's JSON reply contained an unescaped inch mark (`5/8"-24`), and the item failed in A, B and C.
  - The fix: `parse_judgement` now falls back to reading the two integer scores by pattern; a test covers it. The three failed items were re-judged; no other judgement changed.
- **Post-hoc ablation: verifier off (`eval:C-noverify:<split>`, `eval:D-noverify:<split>`).**
  - Why: on test, the agent configs abstained on 11–12 answerable questions, and every one was forced by the verifier (`results/failure_analysis.md`). The 2×2 cannot separate the agent from the verifier, so C and D were re-run with `verify=False` on both splits.
  - What did not change: no setting was changed or chosen because of it, and the main results stay as run.
  - Where it is reported: in a separate, labelled section of `results/results_table.md`, with paired differences against the verifier-on configs and against A and B, and a question-by-question tally of what the verifier changed.
  - What it found: the verifier caused the agent's whole correctness loss (C-noverify − C judge correctness +0.092 [+0.04, +0.15]); without it the agent matches single-pass RAG (C-noverify − A +0.004 [−0.05, +0.05]).
- **The agent configs are not exactly reproducible run to run; this is reported, not fixed.**
  - Found by the ablation: the rerun's context differed in 11 of 120 test questions for C and 9 for D. The analyze step, an LLM call at temperature 0 through Ollama, wrote slightly different sub-queries. Recall was unchanged in every one.
  - Where the context was identical and the verifier passed the first answer, the answers were byte-identical (C 96/96, D 95/95), so generation itself repeated exactly.
  - Not fixed: the system is frozen. The single runs are reported, the committed `results/raw/` reproduces every table exactly, and the variation is stated in the limitations. The report computes it (`eval/report.py`, "Context differs between the two runs").
