# LiteratureExplorer evaluation

Reproducible evaluation of LiteratureExplorer, a retrieval-augmented generation endpoint, for a master's-level AI Engineering assignment.

The repository currently includes a typed test set, cached raw endpoint responses, and an offline quality check of those responses. RAGAS scoring and system tests are still stubs.

## Status

| Piece | State |
| --- | --- |
| Test set (`data/testset.json`) | Present (25 questions across factual, conceptual, comparison, multi-hop, and out-of-domain) |
| Response collection (`scripts/collect_responses.py`) | Implemented |
| Response analysis (`scripts/analyze_responses.py`) | Implemented |
| RAGAS evaluation (`scripts/evaluate_ragas.py`) | Not implemented |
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
| `LEHMUS_API_KEY` | later: RAGAS | API key for the judge / embedding model service |
| `LEHMUS_BASE_URL` | later: RAGAS | Base URL for that model service |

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

### 4. RAGAS evaluation (not implemented)

```bash
python -m scripts.evaluate_ragas
```

Will later read `data/responses.jsonl` and write `results/ragas_results.csv`. Requires `LEHMUS_API_KEY` and `LEHMUS_BASE_URL`.

### 5. System tests (not implemented)

```bash
python -m scripts.system_tests
```

Will later write `results/system_test_results.json`.

### 6. Report

Write the short assignment report under `report/`.

## Outputs

- `data/responses.jsonl` is part of the evaluation deliverable. Keep it in version control once collected.
- `results/*.csv` and `results/*.json` are gitignored generated files.
- `results/response_analysis.md` is produced by the analysis script.

## Layout

```text
literatureexplorer-eval/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── data/
│   ├── testset.json
│   └── responses.jsonl
├── scripts/
│   ├── config.py
│   ├── collect_responses.py
│   ├── analyze_responses.py
│   ├── evaluate_ragas.py
│   └── system_tests.py
├── results/
│   ├── response_analysis.md
│   ├── ragas_results.csv
│   └── system_test_results.json
└── report/
```
