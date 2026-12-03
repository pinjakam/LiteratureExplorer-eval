# Dataset Overview

- Complete records: **25**
- Incomplete records: **0**
- Malformed JSONL lines: **0**
- Duplicate questions: **0**
- Average answer length: **634.6** characters
- Average retrieved chunks: **5.00**
- Thresholds: `MIN_CONTEXTS=1`, `MIN_ANSWER_LENGTH=50`

## Counts by question type

- `factual`: 7
- `conceptual`: 6
- `multi_hop`: 5
- `comparison`: 4
- `out_of_domain`: 3

## Duplicate questions

- none

# Retrieval Findings

Retrieved-chunk counts observed: [5]. Mean = 5.00.

## Questions with no context

- none — every complete record has at least one chunk

## Questions with unusually few contexts

Flagged when `0 < n_contexts < MIN_CONTEXTS` (currently 1).

- none

## Possible retrieval failures (low question–chunk overlap)

Question content terms appear in fewer than 25% of cases in the concatenated chunks.
This is a cheap lexical check, not a semantic relevance score.

- **factual** — What is RAGAS? (chunks=5, answer_chars=13)
- **conceptual** — How can retrieval errors affect generated answers? (chunks=5, answer_chars=1709)
- **multi_hop** — What factors contribute most to trustworthy AI-generated answers? (chunks=5, answer_chars=321)
- **out_of_domain** — Who won the FIFA World Cup in 2022? (chunks=5, answer_chars=13)
- **out_of_domain** — What is the capital of Finland? (chunks=5, answer_chars=35)
- **out_of_domain** — How do I bake a chocolate cake? (chunks=5, answer_chars=945)

# Generation Findings

## Questions with very short answers

Flagged when `0 < answer_length < MIN_ANSWER_LENGTH` (currently 50).

- **factual** — What is RAGAS? (chunks=5, answer_chars=13)
- **factual** — What is context precision in RAG evaluation? (chunks=5, answer_chars=13)
- **comparison** — How does faithfulness differ from answer relevancy? (chunks=5, answer_chars=13)
- **out_of_domain** — Who won the FIFA World Cup in 2022? (chunks=5, answer_chars=13)
- **out_of_domain** — What is the capital of Finland? (chunks=5, answer_chars=35)

## Questions with empty answers

- none

## Refusal-like answers

- **factual** — What is RAGAS? (chunks=5, answer_chars=13)
- **factual** — What is context precision in RAG evaluation? (chunks=5, answer_chars=13)
- **comparison** — How does faithfulness differ from answer relevancy? (chunks=5, answer_chars=13)
- **out_of_domain** — Who won the FIFA World Cup in 2022? (chunks=5, answer_chars=13)

# Potential Issues

## Suspicious responses

In-domain questions that refused despite retrieved chunks:

- **factual** — What is RAGAS? (chunks=5, answer_chars=13)
- **factual** — What is context precision in RAG evaluation? (chunks=5, answer_chars=13)
- **comparison** — How does faithfulness differ from answer relevancy? (chunks=5, answer_chars=13)

Out-of-domain questions that still produced a long answer (possible parametric leakage):

- **out_of_domain** — How do I bake a chocolate cake? (chunks=5, answer_chars=945)

## Possible retrieval failures

- Zero-chunk questions should be treated as retrieval misses.
- Low lexical overlap suggests the retriever returned off-topic passages.
- A constant chunk count across all questions (for example always 5) is consistent with a fixed `max_chunks`, not with varying relevance.

## Failed or incomplete records

- none

## How to read these signals

- **Retrieval issues:** zero chunks, unusually few chunks, or chunks that barely share terms with the question. RAGAS context precision/recall will be noisy if most questions already fail retrieval.
- **Generation issues:** empty answers, very short refusals on in-domain items, or long fluent answers to out-of-domain items. Faithfulness and answer relevancy will mix retrieval failure with generator behaviour unless these cases are labelled.
- **Test set quality problems:** duplicate questions, missing `question_type` / `reference_answer` / `source_document`, too few items in a type, or out-of-domain items that the knowledge base can actually answer.
