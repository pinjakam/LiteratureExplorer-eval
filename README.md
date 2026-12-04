# LiteratureExplorer evaluation

Black-box evaluation of LiteratureExplorer, XYZ Inc.'s RAG knowledge base on AI Engineering. The work covers **output quality (Ragas)** and **system tests** (latency, errors, corpus coverage).

## Status

| Piece | State |
| --- | --- |
| Test set | `data/testset.json` and `data/testset_with_gold.json` (25 questions) |
| Document catalog | `data/document_catalog.csv` |
| Cached endpoint responses | `data/responses.jsonl` |
| Response analysis | `scripts/analyze_responses.py` |
| Gold drafts | `scripts/build_gold_dataset.py` |
| Ragas | `scripts/evaluate_ragas.py` (scores cached; `--force` to re-judge) |
| System tests | `scripts/system_tests.py` |
| Report | `report/Evaluation-report.md` |

## Setup

Python 3.10+. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill `.env` (gitignored). Required for collection and live system probes: `ENDPOINT_API_KEY`, `ENDPOINT_BASE_URL`. Required to *compute* Ragas (not to reuse cached scores): `LEHMUS_API_KEY`, `LEHMUS_BASE_URL`, `LEHMUS_MODEL` (Lehmus **chat** Public Model ID, not the embedding id). Optional: `LEHMUS_EMBEDDING_MODEL` (defaults to `sxnzyzvwqxurdogkfxoe`).

Lehmus is reachable only on the university network or VPN. The LiteratureExplorer endpoint is reachable from anywhere.

Do not commit `.env`. Keys must not appear in scripts or the report.

## Commands

All commands are run from the repository root.

```powershell
python -m scripts.collect_responses          # POST /v1/context then /v1/chat/completions; caches JSONL
python -m scripts.analyze_responses          # offline QA of the cache
python -m scripts.build_gold_dataset         # Lehmus drafts reference answers from cached chunks
python -m scripts.evaluate_ragas             # Ragas; reuses results/ragas_results.csv unless --force
python -m scripts.system_tests               # latency, coverage, OOD; add --offline to skip live HTTP
```

Useful flags:

- `python -m scripts.collect_responses --max-workers 2` (1–3)
- `python -m scripts.evaluate_ragas --force --max-workers 4 --model <chat-id>`
- `python -m scripts.system_tests --offline`

Endpoint rules implemented in collection: at most 2–3 parallel questions, retry HTTP 429/502 with backoff, never retry immediately in a tight loop, cache hits skip the API.

## Deliverables

| Assignment item | Path |
| --- | --- |
| Report | `report/Evaluation-report.md` |
| Code + README | this repository |
| Test set | `data/testset.json` (types, reference, source document) |
| Raw responses | `data/responses.jsonl` |

## Layout

```text
literatureexplorer-eval/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── testset.json
│   ├── testset_with_gold.json
│   ├── responses.jsonl
│   └── document_catalog.csv
├── scripts/
│   ├── collect_responses.py
│   ├── analyze_responses.py
│   ├── build_gold_dataset.py
│   ├── evaluate_ragas.py
│   └── system_tests.py
├── results/
└── report/Evaluation-report.md
```
