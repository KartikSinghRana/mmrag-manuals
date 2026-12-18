# Agentic Graph-Enhanced Multimodal RAG over Technical Manuals

This system answers questions about aircraft maintenance manuals from their text, tables and figures. Each answer comes with:
- citations (handbook, page, section, figure/table ID);
- the source figure when one is relevant;
- the safety advisories (WARNING, CAUTION, NOTE) that apply.

When the manuals do not contain the answer, the system replies `INSUFFICIENT_EVIDENCE` instead of guessing.

It runs locally on Windows with one 16 GB GPU, and is evaluated as a 2×2 ablation: knowledge graph on or off, by agent + verifier on or off.

| Config | Retrieval | Answering |
|---|---|---|
| **A** standard RAG | hybrid search (dense + BM25 + image, RRF, cross-encoder) | one generation |
| **B** graph RAG | hybrid seeds expanded over a procedure-aware graph, then reranked | one generation |
| **C** agent | LangGraph agent: analyze, route to tools, retrieve, check sufficiency (≤ 2 extra rounds) | generate, then verify (repair once or abstain) |
| **D** agent + graph | as C, plus the `graph_expand` tool | as C; also appends advisories that the graph links to cited steps |

All four configs share one prompt, one context budget and one generator (Qwen3-VL-8B), so they differ only in how the context is chosen and checked.

<!-- results:start -->
## Results

Test split, 120 questions, with settings frozen on the 30 dev questions. Full tables with bootstrap 95% CIs and paired differences are in [`results/results_table.md`](results/results_table.md); every failing question is listed in `results/failures_test.md`, and 19 of them are analysed in [`results/failure_analysis.md`](results/failure_analysis.md).

![Main metrics for configs A to D on the test split](results/figures/results_main.png)

| Metric | A standard RAG | B graph RAG | C agent | D agent + graph |
|---|---|---|---|---|
| Recall@10 | 0.980 | 0.990 | 0.980 | 0.971 |
| All evidence@10 | 0.833 | 0.873 | 0.863 | 0.843 |
| Figure accuracy | 0.889 | 0.944 | 0.833 | 0.778 |
| Numeric EM | 0.885 | 0.885 | 0.787 | 0.770 |
| Warning recall | 0.583 | 0.917 | 0.861 | 0.889 |
| Judge correctness (0–1) | 0.917 | 0.929 | 0.829 | 0.838 |
| Abstention precision / recall | 1.000 / 0.833 | 1.000 / 0.833 | 0.538 / 0.778 | 0.560 / 0.778 |
| Latency p50 | 1.88 s | 2.08 s | 4.44 s | 4.73 s |
| LLM calls / question | 1.00 | 1.00 | 3.90 | 3.87 |

What the paired differences show (95% CI in brackets):
- **The graph puts the safety advisories in.** Warning recall B − A is +0.333 [+0.11, +0.56], and all-evidence coverage is +0.039 [+0.01, +0.08]. It costs 0.2 s of median latency and no extra LLM calls. Correctness does not change detectably.
- **The agent does not pay for its cost in this form.** Judge correctness C − A is −0.087 [−0.15, −0.02]. Every false abstention by C (12) and D (11) was forced by the verifier, mostly by rejecting correct numbers whose unit appears only in a table header. The agent's `warning_search` still raises warning recall (C − A +0.278 [+0.06, +0.50]).
- **Graph and agent do not add up.** D − C has no difference whose CI excludes 0.
<!-- readme-ablation:start -->
- **The verifier is what costs the agent.** In a post-hoc run with only the verifier off, judge correctness rose to 0.921 (C) and 0.912 (D), and abstention precision returned to 1.000. Without its verifier the agent matches single-pass RAG (C-noverify − A +0.004 [−0.05, +0.05]). The verifier caught one near-miss unanswerable question per config and cost 11–13 correct answers.
<!-- readme-ablation:end -->
- **Judge–human agreement** is in `results/judge_agreement.md`. It is pending until the human scores in `eval/judge_calibration.jsonl` are filled in. The judge is the generator's own model, so every judge-based claim above also has a judge-free metric behind it.
<!-- results:end -->

## How it works

```mermaid
flowchart LR
  subgraph build["Offline build: resumable job stages"]
    PDF["FAA handbook PDFs, 944 pages"] --> P["parse: Docling + PyMuPDF"]
    P --> S[("Element store: 13,502 elements")]
    S --> DF["describe_figures: Qwen3-VL"]
    S --> ET["embed_text: bge-m3 + BM25"]
    DF --> ET
    S --> EI["embed_images: SigLIP"]
    S --> G["build_graph: rules, NetworkX"]
  end
  subgraph answer["Answering a question"]
    Q["Question"] --> H["Hybrid retrieval: RRF + bge-reranker"]
    H --> A["A: top 8"]
    H --> B["B: graph_expand + rerank"]
    H --> AG["C, D: LangGraph agent"]
    AG -. "D only" .-> GX["graph_expand"]
    A --> GEN["Generator: Qwen3-VL-8B via Ollama"]
    B --> GEN
    AG --> GEN
    GEN --> V["Verifier, C and D: citations, numbers, figure, advisories"]
    V --> R["Answer + citations + figure crop, or INSUFFICIENT_EVIDENCE"]
    GEN --> R
  end
  ET --> H
  EI --> H
  G --> B
  G --> GX
```

- **Parsing** (`src/mmrag/parsing/`). Docling turns each page into typed elements:
  - paragraphs and headings;
  - procedure steps, with their procedure;
  - advisories, with their severity;
  - tables, plus one element per row that carries its headers;
  - figures, with their PNG crop and caption.

  Each element has a stable ID (`31B-p0213-fig-001`), page, bounding box and section path.
- **Graph** (`src/mmrag/graph/`). Rules add these edge types:

  | Edge | Links |
  |---|---|
  | `PART_OF` | an element to its section or procedure |
  | `NEXT_STEP` | one procedure step to the next |
  | `HAS_WARNING` | an advisory to its steps, procedure or section |
  | `REFERENCES` | text to the figure or table it cites |
  | `CAPTION_OF` | a caption to its figure or table |
  | `SPECIFIES` | a table row to the entities it specifies |
  | `MENTIONS` | an element to the domain entities it names |

  `graph_expand` always brings along the advisories attached to the steps it adds.
- **Retrieval** (`src/mmrag/retrieval/hybrid.py`). bge-m3 dense vectors (FAISS) and BM25 over paragraphs, steps, advisories, tables, rows and figures. SigLIP adds text-to-image search over the figure crops. The lists are fused by reciprocal-rank fusion and reranked by bge-reranker-v2-m3.
- **Agent** (`src/mmrag/agent/`). A LangGraph state machine. The tools are `vector_search`, `table_lookup`, `figure_search` and `warning_search`; D adds `graph_expand`. Every step is recorded in the answer's trace.
- **Verifier** (`src/mmrag/verification/`). It checks that:
  - every number with a unit appears in a cited excerpt;
  - the answer has citations;
  - the cited figure shows what the answer claims (a yes/no question to the VLM).

  If a check fails, it gives the generator the failure and asks it to try once more, then abstains.

Design decisions, with the alternatives considered, are in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Setup (Windows, PowerShell)

You need:
- an NVIDIA GPU with 16 GB (developed on an RTX 5080, CUDA 12.8);
- about 30 GB free on D:. That covers the retrieval models (10 GB), the VLM in GGUF form and its Ollama copy (12 GB), `.venv` (6 GB), and the data and indexes (1 GB). The optional in-process `hf` VLM backend needs another 17 GB;
- Git;
- [Ollama](https://ollama.com);
- Python 3.10 or newer, only to install uv.

Everything large (model weights, caches, temp files) goes to D:. `scripts\env.ps1` sets the cache variables for the current session.

```powershell
Set-Location "D:\NTCC Capstone Project\mmrag-manuals"
py -m pip install --user uv                     # once
. .\scripts\env.ps1                             # caches and TEMP on D:, uv on PATH
uv python install 3.11
uv sync                                         # .venv with the locked dependencies (torch cu128)
.\.venv\Scripts\Activate.ps1

# Ollama keeps its models on D:
[Environment]::SetEnvironmentVariable('OLLAMA_MODELS', 'D:\ollama_models', 'User')   # then restart Ollama

python -m scripts.download_models --only text_embedder    # bge-m3      } into D:\hf_cache
python -m scripts.download_models --only image_embedder   # SigLIP      }
python -m scripts.download_models --only reranker         # reranker    }
python -m scripts.setup_ollama_model            # Qwen3-VL-8B-Instruct Q4_K_M into Ollama
python -m scripts.check_env --backend ollama    # GPU, VLM throughput, VRAM, disk checks
```

### Data

The corpus is three FAA Aviation Maintenance Technician handbooks: FAA-H-8083-30B (General), -31B (Airframe) and -32B (Powerplant). They are US government works. faa.gov refuses automated downloads, so get them by hand:
1. Download each PDF from the `source_page` listed in [`configs/data.yaml`](configs/data.yaml).
2. Save it in `data/raw/` under the `filename` given there.
3. Verify the files:

```powershell
python -m scripts.download_data                 # verifies each PDF's sha256 against data/checksums.json
```

The selected chapters (944 pages) and the reasons for choosing them are in [`data/DATASET_CARD.md`](data/DATASET_CARD.md) and [`data/SOURCES.md`](data/SOURCES.md).

## Running everything

```powershell
python -m scripts.run_all                       # build, evaluate dev + test (A–D and the verifier-off ablation), write every report
python -m scripts.run_all --build-only          # parse, describe figures, embed, graph
python -m scripts.run_all --split test --configs A B
```

`run_all` runs each step in order and skips work that is already done. It stops at the first stage that is stopped or that leaves failed items, so later steps never read partial inputs.

On this machine the build takes about 50 minutes; the runtimes are measured in `data/DATASET_CARD.md`. Evaluating the 120 test questions with all four configs took 39 minutes: 6 minutes each for A and B, 10–11 minutes each for C and D, and 1–1.5 minutes per config for the judge (measured in `work/*/runs.jsonl`). The verifier-off ablation adds about 23 minutes on test (`--no-ablation` skips it).

Ask single questions from Python:

```python
from mmrag.pipeline import answer
r = answer("How do I remove a solid shank rivet?", config="D")
print(r.answer); print([c.element_id for c in r.citations]); print(r.trace)
```

### Demo

```powershell
python -m scripts.demo                          # http://localhost:8501
```

The demo shows:
- the answer, with numbered citations;
- the cited figure crops;
- the source page with the cited element outlined;
- the step-by-step trace;
- latency, LLM calls and tokens.

Pick a configuration in the sidebar. The first question loads the retrieval models: it took 68 s on a cold start and 32 s on a restart on this machine. After that, the median question takes about 2 s with A or B and 4.5 s with C or D (test-split latency p50).

## Long jobs: stop & resume

Every slow step is a job stage: `parse`, `describe_figures`, `embed_text`, `embed_images`, `eval:<config>:<split>` and `judge:<config>:<split>`.

**How results are saved**
- Each item's result is written atomically to `work/<stage>/items/`, so a crash or a kill loses at most the item in progress.
- Running the same command again skips finished items.
- If a stage's settings change, it refuses to mix old and new results until it is run with `--rebuild`.

**Commands**

```powershell
python -m scripts.jobs status                   # done/total, failed items, last run, C: disk check
python -m scripts.jobs run describe_figures     # start or resume one stage
python -m scripts.jobs run eval:D:test          # e.g. one config on the test split
python -m scripts.jobs stop                     # stop after the current item (or create a file named STOP)
python -m scripts.jobs run eval:D:test --retry-failed
```

**Stopping**
- Ctrl+C once: the current item finishes, then the job exits cleanly.
- Ctrl+C twice: the job exits at once. This is still safe, because only temporary files can be partial.

Each run writes a log to `logs/<stage>-<timestamp>.log`, with a progress line and an ETA every minute. [`docs/PROGRESS.md`](docs/PROGRESS.md) lists every stage with its exact resume command and measured runtime.

## Evaluation

- **QA set** ([`eval/qa_source.yaml`](eval/qa_source.yaml), 150 questions). Split 30 dev / 120 test, stratified by type.
  - Types: text, table, figure, multi-hop, warning, and unanswerable (15%).
  - Questions were written from the rendered pages before any index existed.
  - Gold evidence is given as verbatim quotes, resolved to element IDs by `eval/link_gold.py`.
  - Each unanswerable question was checked against the raw PDF text (`eval/check_unanswerable.py`).
  - Tuning used dev only; settings were frozen before the test split was run (DECISIONS D-018).
- **Metrics** (`eval/metrics.py`):

  | Metric | Definition |
  |---|---|
  | Recall@5 / @10 | a gold element appears in the context the generator received |
  | All evidence@10 | every evidence group is covered |
  | Figure accuracy | a gold figure is cited |
  | Numeric EM | every gold value appears in the answer |
  | Warning recall | the required advisories are cited or restated |
  | Judge correctness / faithfulness | LLM judge, 0–2 |
  | Abstention precision / recall | unanswerable is the positive class |
  | Cost | latency, LLM calls, tokens |

  Every mean comes with a bootstrap 95% CI. Configs are compared by paired differences on the same questions.
- **Commands:**

  ```powershell
  python -m eval.report            # results/results_table.md + results.csv
  python -m eval.charts            # results/figures/results_main.png, results_by_type.png, efficiency.png
  python -m eval.failures --split test
  ```

  `eval.report` and `eval.charts` read only `results/raw/`, which is committed, so they run without a GPU.
- **Judge calibration.**
  1. `python -m eval.judge_calibration` writes `eval/judge_calibration.jsonl`: the judge's scores for config D's answers to the 25 questions in `eval/REVIEW_ME.md`.
  2. Fill in `human_correctness` and `human_faithfulness` (0, 1 or 2) in that file.
  3. Run `python -m eval.judge_agreement` to get percent agreement and Cohen's kappa in `results/judge_agreement.md`.

  Re-running step 1 keeps any scores you have filled in.

## Repository layout

```text
app/                 Streamlit demo
configs/             every tunable: data, parsing, models, retrieval, graph, pipeline, agent, verify, jobs
data/                DATASET_CARD, SOURCES, checksums (PDFs, parsed elements, indexes and graph are rebuilt, not committed)
docs/                PLAN, PROGRESS, DECISIONS, PARSE_INSPECTION, REPORT_NOTES, VIVA_QA
eval/                QA set, gold linking, metrics, eval/judge stages, report, charts, calibration
results/             tables, charts, analyses, and raw per-question outputs (results/raw/)
scripts/             command-line entry points (jobs, run_all, demo, build/inspect/report scripts)
src/mmrag/           parsing, indexing, retrieval, graph, generation, agent, verification, jobs
tests/               pytest suite (python -m pytest)
```

<!-- limitations:start -->
## Limitations

- **Same-family judge.** The LLM judge is the generator's own model (Qwen3-VL-8B). It may favour answers phrased the way it would phrase them. Most headline metrics need no judge: recall, figure accuracy, numeric EM, warning recall, abstention. Judge–human agreement on 25 questions is in `results/judge_agreement.md`, once the human scores in `eval/judge_calibration.jsonl` are filled in.
- **Small, single-author test set.** There are 120 test questions, 18–24 per type, written by one author from the rendered pages. The confidence intervals are wide, and per-type differences are indicative only. Questions were written before any index existed, and gold evidence is verbatim quotes, but the author also built the system.
- **Advisories are sparse.** The corpus has only 65 formal advisories, so warning questions reuse a small set of them. The graph links 64 of 65 to content, but an advisory several pages from its evidence has no edge; on dev, warn-011 has its caution on page 690 and its evidence on page 687. Then only retrieval or the agent's `warning_search` can find it.
- **Strict figure accuracy.** It counts only the gold figure. When another figure supports the answer equally well (dev mh-015), the answer is scored as a miss.
- **Machine-written figure descriptions contain errors** (for example, a tail wheel described as tandem gear). They help retrieval only, and are labelled as machine-written whenever the generator sees them.
- **Abstention depends on wording in A and B.** These configs abstain only when the generator writes the abstain token or a recognised decline. Some prose declines are not recognised (dev un-013).
- **The verifier is too strict.** It rejects correct numbers whose unit appears only in a table header, and figures that support only part of an answer; then the agent abstains. The fixes are listed in `results/failure_analysis.md` but not applied, because the system was frozen before the test run.
- **One corpus, one machine.** Three born-digital FAA handbooks in English; no scanned manuals and no out-of-domain test. Latency was measured on one RTX 5080 with a 4-bit quantized VLM.
- **The verifier ablation is post-hoc.** The 2×2 compares graph × (agent + verifier). The verifier-off runs were made after the test results were seen; they explain the results and changed nothing.
- **Agent runs are not exactly reproducible.** The agent's first LLM call (temperature 0, Ollama) did not write identical sub-queries in a rerun: 11 of 120 test contexts differed for C and 9 for D, with recall unchanged. The committed `results/raw/` reproduces every table exactly.
<!-- limitations:end -->

## Publishing to GitHub

Commits are local only. Model weights, PDFs, parsed data, indexes, caches and logs are all gitignored. Before pushing, check that no large file is tracked:

```powershell
python -m scripts.check_repo_size               # fails if a tracked file is > 10 MB or the total is > 100 MB
```

Then push, either with the GitHub CLI (creates a private repository):

```powershell
gh repo create mmrag-manuals --private --source . --remote origin --push
```

or to a repository you have already created on github.com:

```powershell
git remote add origin https://github.com/<your-user>/mmrag-manuals.git
git branch -M main
git push -u origin main
```

Anyone who clones the repository rebuilds the data with the Setup and Data steps above, then `python -m scripts.run_all`.
