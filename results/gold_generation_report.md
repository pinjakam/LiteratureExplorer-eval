# Gold generation report

- Model: `azsydsttjnlbfjbgqnwd`
- Total items: **25**
- In-domain: **22**
- Out-of-domain (fixed gold): **3**
- Newly generated drafts: **22**
- Reused existing gold rows: **0**
- Skipped (no cached response): **0**

## Questions that received generated gold answers

- What is WOLF?
- What is RAGAS?
- What is retrieval-augmented generation?
- What is context precision in RAG evaluation?
- What is faithfulness in RAG systems?
- What is answer relevancy?
- What is the purpose of embeddings in a RAG system?
- Why does retrieval improve large language model performance?
- What are the main limitations of RAG systems?
- Why is automated evaluation important in AI engineering?
- How can retrieval errors affect generated answers?
- Why are embeddings important for document retrieval?
- What challenges arise when evaluating AI systems?
- What is the difference between retrieval evaluation and answer evaluation?
- How does faithfulness differ from answer relevancy?
- What is the difference between traditional search systems and RAG systems?
- How do automated evaluations differ from human evaluations?
- How do retrieval quality and generation quality together affect overall RAG performance?
- What factors contribute most to trustworthy AI-generated answers?
- How can evaluation metrics be used to improve a RAG system?
- What relationship exists between context quality and hallucination risk?
- What are the most important components required for effective RAG-based knowledge systems?

## Questions that could not confidently identify a source document

Retrieved chunks are stored as plain strings, with no file-id metadata from the RAG endpoint.
A source is treated as unidentified when the judge returns `unknown` / empty or `source_confidence` is `none`.

- What is WOLF?
- What is RAGAS?
- What is context precision in RAG evaluation?
- What is faithfulness in RAG systems?
- What is answer relevancy?
- What is the purpose of embeddings in a RAG system?
- Why is automated evaluation important in AI engineering?
- How can retrieval errors affect generated answers?
- What challenges arise when evaluating AI systems?
- What is the difference between retrieval evaluation and answer evaluation?
- How does faithfulness differ from answer relevancy?
- How do automated evaluations differ from human evaluations?
- How can evaluation metrics be used to improve a RAG system?
- What relationship exists between context quality and hallucination risk?

## Questions whose retrieved context appears unrelated

Flagged when the judge sets `context_related=false` or when fewer than 25% of question content terms appear in the chunks.

- What is RAGAS?
- What is faithfulness in RAG systems?
- How can retrieval errors affect generated answers?
- What is the difference between retrieval evaluation and answer evaluation?
- What factors contribute most to trustworthy AI-generated answers?

## Out-of-domain items

These were not sent to Lehmus. Gold is the fixed refusal string.

- Who won the FIFA World Cup in 2022?
- What is the capital of Finland?
- How do I bake a chocolate cake?

## Assumptions and limitations

- Draft gold is **silver labels**: the judge only sees the already retrieved chunks, not the original PDFs.
- If retrieval is off-topic, the gold answer will be abstaining or wrong. Do not treat this file as human-verified ground truth until you review it.
- Generating the reference from the same contexts used at evaluation time inflates RAGAS **context recall** by construction. Prefer a human-written reference, or a reference tied to a known source document, before reporting recall.
- The LiteratureExplorer `/v1/context` cache did not include `files` metadata, so `source_document` is inferred from wording in the chunk (title, `.pdf` name) and is often low confidence.
- Out-of-domain items always use the same refusal gold, even if the chat endpoint answered from parametric knowledge.
- Re-run with `--force` after editing the test set or replacing cached responses.
