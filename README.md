# LiteratureExplorer evaluation

Reproducible evaluation scaffold for LiteratureExplorer, a retrieval-augmented generation system. This repository will hold the test set, raw endpoint responses, metric results, and a short report for a master's-level AI Engineering assignment.

Evaluation logic is not implemented yet. The scripts load configuration and exit with a log line so the project layout and workflow are in place before any API calls or scoring.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` locally. That file is gitignored. `.env.example` lists the variable names only.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `ENDPOINT_API_KEY` | API key for the LiteratureExplorer endpoint |
| `ENDPOINT_BASE_URL` | Base URL for the LiteratureExplorer endpoint |
| `LEHMUS_API_KEY` | API key for the model service used by later evaluation scripts |
| `LEHMUS_BASE_URL` | Base URL for that model service |

`scripts/config.py` reads these values. Scripts warn when a value they will need is still empty. They do not send requests.

## Workflow

Run commands from the repository root so `python -m` can import the `scripts` package.

1. Write test items in `data/testset.json`. The file is an empty JSON array until the test set is designed.
2. Collect raw endpoint responses into `data/responses.jsonl`, one JSON object per line:

   ```bash
   python -m scripts.collect_responses
   ```

   `ENDPOINT_BASE_URL` should be the LiteratureExplorer origin **without** a trailing slash. The script calls `POST /v1/context` then `POST /v1/chat/completions` for each uncached question. If the base URL already ends with `/v1`, that prefix is not duplicated.

   Already stored questions are reused from `data/responses.jsonl` and are not sent to the endpoint again. At most two questions run in parallel (cap with `--max-workers`, maximum 3). HTTP 429 and 502 are retried with exponential backoff, at most five attempts per request.

3. Inspect the cached responses before scoring. This step does not call any API:

   ```bash
   python -m scripts.analyze_responses
   ```

   The script writes `results/response_analysis.md`. Raise `--min-contexts` or `--min-answer-length` if you want stricter flags than the defaults (`MIN_CONTEXTS=1`, `MIN_ANSWER_LENGTH=50`).

4. Score those responses with RAGAS and write `results/ragas_results.csv`:

   ```bash
   python -m scripts.evaluate_ragas
   ```

5. Run system-level checks and write `results/system_test_results.json`:

   ```bash
   python -m scripts.system_tests
   ```

6. Write the short report under `report/`.

`results/*.csv` and `results/*.json` are gitignored because they are generated outputs. `results/.gitkeep` keeps the directory in version control. Keep raw responses in `data/responses.jsonl` when they are part of the submitted deliverable.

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
