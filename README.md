# LiteratureExplorer evaluation

Reproducible evaluation of LiteratureExplorer, a retrieval-augmented generation endpoint, for a master's-level AI Engineering assignment.

The repository currently includes a typed test set, cached raw endpoint responses, offline response analysis, gold-label drafting, and RAGAS scoring. System tests are still a stub.

## Status

| Piece | State |
| --- | --- |
| Test set (`data/testset.json`) | Present (25 questions across factual, conceptual, comparison, multi-hop, and out-of-domain) |
| Response collection (`scripts/collect_responses.py`) | Implemented |
| Response analysis (`scripts/analyze_responses.py`) | Implemented |
| Gold labels (`scripts/build_gold_dataset.py`) | Implemented (Lehmus drafts; review before RAGAS) |
| RAGAS evaluation (`scripts/evaluate_ragas.py`) | Implemented |
| System tests (`scripts/system_tests.py`) | Not implemented |
| Final write-up (`report/`) | Not written |

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` locally. That file is gitignored. `.env.example` lists the variable names only.

Run commands from the repository root so `python -m` can import the `scripts` package.

## Environment variables

| Variable | Used by | Purpose |
| --- | --- | --- |
| `ENDPOINT_API_KEY` | collection (later: system tests) | API key for LiteratureExplorer |
| `ENDPOINT_BASE_URL` | collection (later: system tests) | LiteratureExplorer origin, without a trailing slash |
| `LEHMUS_API_KEY` | gold drafts, later RAGAS | API key for the judge / embedding model service |
| `LEHMUS_BASE_URL` | gold drafts, later RAGAS | Base URL for that model service |
| `LEHMUS_MODEL` | gold drafts, later RAGAS | Public model id on Lehmus. If empty, the script uses the first id from `GET /models` |

If `ENDPOINT_BASE_URL` already ends with `/v1`, collection does not duplicate that prefix.

## Workflow

### 1. Test set

Questions live in `data/testset.json`:

```json
{
  "question": "...",
  "question_type": "factual | conceptual | comparison | multi_hop | out_of_domain",
  "reference_answer": "...",
  "source_document": "..."
}
```

In-domain gold answers and source documents are still mostly empty. Fill those in before RAGAS metrics that need a reference.

### 2. Collect responses

```bash
python -m scripts.collect_responses
```

Optional: `--max-workers 2` (allowed range 1–3).

For each uncached question the script calls `POST /v1/context` then `POST /v1/chat/completions`. Rows already present in `data/responses.jsonl` are reused so the endpoint budget is not spent twice. HTTP 429 and 502 retry with exponential backoff (at most five attempts). At most three HTTP requests run at once.

Each JSONL record has:

```json
{
  "question": "...",
  "question_type": "...",
  "reference_answer": "...",
  "source_document": "...",
  "contexts": ["..."],
  "answer": "...",
  "timestamp": "...",
  "latency_context": 0.0,
  "latency_chat": 0.0
}
```

### 3. Analyse cached responses

```bash
python -m scripts.analyze_responses
```

This step does not call any API. It writes `results/response_analysis.md` and prints counts for question types, empty/short answers, missing chunks, duplicates, and incomplete records.

Defaults: `MIN_CONTEXTS=1`, `MIN_ANSWER_LENGTH=50`. Override with `--min-contexts` and `--min-answer-length`.

Inspect that report and tighten the test set (gold labels, unanswerable items, out-of-domain behaviour) before scoring.

### 4. Draft gold answers

```bash
python -m scripts.build_gold_dataset
```

Does **not** call LiteratureExplorer. In-domain items get a concise `reference_answer` from the Lehmus judge, using only cached chunks. Out-of-domain items get a fixed refusal gold and `generated_gold: false`. Writes `data/testset_with_gold.json` and `results/gold_generation_report.md`. Does not overwrite `data/testset.json`. Existing gold rows are reused unless you pass `--force`.

These labels are drafts. Review them before RAGAS, especially rows flagged as unrelated context or missing source.

### 5. RAGAS evaluation

```bash
python -m scripts.evaluate_ragas
```

Joins `data/testset_with_gold.json` with `data/responses.jsonl`. Scores Faithfulness, Answer Relevancy, Context Precision, and Context Recall through Lehmus (`LEHMUS_MODEL` plus embedding id `sxnzyzvwqxurdogkfxoe`). `RunConfig(max_workers=4)` with retries. Does not call LiteratureExplorer.

Writes `results/ragas_results.csv`, `results/ragas_summary.json`, and `results/ragas_report.md` (overall, in-domain vs out-of-domain, and by `question_type`). Incomplete rows are skipped and listed in the report.

### 6. System tests (not implemented)

```bash
python -m scripts.system_tests
```

Will later write `results/system_test_results.json`.

### 7. Report

Write the short assignment report under `report/`.

## Outputs

- `data/responses.jsonl` is part of the evaluation deliverable. Keep it in version control once collected.
- `results/*.csv` and `results/*.json` are gitignored generated files.
- `results/response_analysis.md` is produced by the analysis script.
- `data/testset_with_gold.json` and `results/gold_generation_report.md` are produced by gold drafting. Review before RAGAS.

## Layout

```text
literatureexplorer-eval/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── data/
│   ├── testset.json
│   ├── responses.jsonl
│   └── testset_with_gold.json
├── scripts/
│   ├── config.py
│   ├── collect_responses.py
│   ├── analyze_responses.py
│   ├── build_gold_dataset.py
│   ├── evaluate_ragas.py
│   └── system_tests.py
├── results/
│   ├── response_analysis.md
│   ├── gold_generation_report.md
│   ├── ragas_results.csv
│   ├── ragas_summary.json
│   ├── ragas_report.md
│   └── system_test_results.json
└── report/
```
