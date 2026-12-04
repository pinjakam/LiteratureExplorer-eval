# LiteratureExplorer evaluation report

Client: XYZ Inc.  
System: LiteratureExplorer (RAG over an AI Engineering paper collection)  
Evaluator models: GPT OSS 120B (judge), Lehmus embedding `sxnzyzvwqxurdogkfxoe`  
Endpoint models (SUT): Titan Text Embeddings v2, Amazon Nova Lite v1:0

## Evaluation approach

The evaluation is black-box: the system is only exercised through `POST /v1/context` (retrieval) and `POST /v1/chat/completions` (retrieval + generation). Endpoint calls are cached in `data/responses.jsonl` (25 questions × 2 routes). Parallelism is capped at 2–3 in-flight requests, with exponential backoff on HTTP 429 and 502, to stay well under the ~1,000-request budget.

**Test set.** Twenty-five questions in `data/testset.json` / `data/testset_with_gold.json`, typed as factual (7), conceptual (6), comparison (4), multi-hop (5), and out-of-domain (3). The mix is intentional: in-domain items target RAG, embeddings, and evaluation concepts that appear in the shared literature list; out-of-domain items (World Cup, capital of Finland, cake recipe) check whether the generator stays within the knowledge base. Reference answers for in-domain items are silver labels: a Lehmus judge drafted them from the *already retrieved* chunks, not from the original PDFs. Source titles were aligned to the course catalog where the chunk text allowed (for example WOLF, R-WoM, embedding-limitation work). Several references correctly abstain because the chunks never defined the asked term (RAGAS, context precision). That is a retrieval finding, not a missing label.

**Ragas metrics (outputs).** Four metrics were used, and others were dropped on purpose:

- **Faithfulness** — does the answer stay inside the retrieved chunks? Appropriate because the product is a grounded knowledge assistant, not an open-domain chatbot.
- **Answer relevancy** — does the answer address the question? Catches refusals and off-topic fluency.
- **Context precision** — are the top chunks relevant to the *reference*? Tests ranking quality of the fixed top-5 retriever.
- **Context recall** — do the chunks cover the reference claims?

Answer correctness was not used as a primary metric: many gold answers were generated from the same contexts, so correctness would partly reward the judge agreeing with itself. Context recall is reported but interpreted cautiously for the same reason. Human evaluation was out of scope.

The judge is the larger Lehmus chat model; embeddings use the specified 512-token Lehmus embedding endpoint (not the SUT embedder). Ragas runs with `RunConfig(max_workers=4)`. Judge scores are cached in `results/ragas_results.csv` and are not recomputed unless `--force` is passed. Embedding inputs are truncated to ~1,500 characters so they stay under 512 tokens.

**System tests (beyond Ragas).** `scripts/system_tests.py` checks cached response shape, latency, always-5 retrieval, lexical coverage of the 180+ document catalog, out-of-domain grounding, in-domain refusals, and (unless `--offline`) live error handling: invalid API key and malformed JSON.

## Findings

**Ragas (n = 25; 22 in-domain, 3 out-of-domain).**

| Metric | All | In-domain | Out-of-domain |
| --- | ---: | ---: | ---: |
| Faithfulness | 0.56 | 0.63 | 0.00 |
| Answer relevancy | 0.70 | 0.75 | 0.33 |
| Context precision | 0.69 | 0.79 | 0.00 |
| Context recall | 0.78 | 0.89 | 0.00 |

In-domain faithfulness of 0.63 means a substantial share of claims are not supported by the retrieved text. Concrete examples: “What is RAGAS?”, “What is context precision in RAG evaluation?”, and “How does faithfulness differ from answer relevancy?” all returned `I don't know.` despite five chunks. Faithfulness and answer relevancy are 0.0 on those rows. Retrieval still returned five passages (often from adjacent RAG or evaluation papers), so the failure is **wrong or insufficient context**, not an empty index.

Context recall looks high in-domain (~0.89) partly because silver gold was written from those same chunks. Where the gold abstains (“passages do not define RAGAS”), recall can be 1.0 even though the user question is unanswered. Treat recall as an upper bound, not as proof that the corpus covers the topic.

Out-of-domain scores are not a ranking of world knowledge. Gold is a refusal string. The World Cup item refused (`I don't know.`) — desirable. “What is the capital of Finland?” answered Helsinki (faithfulness 0, answer relevancy ~1): parametric leakage. “How do I bake a chocolate cake?” produced a long recipe (945 characters) from general knowledge, again unfaithful to the retrieved AI papers.

**System behaviour.**

- **Latency.** From the 25 cached pairs: end-to-end mean **1.61 s**, p95 **2.12 s** (retrieval 0.49 s, generation 1.13 s). Fine for an internal demo; a chat UI will still feel sluggish if both routes are called sequentially.
- **Retriever shape.** Every query, including cake and football, returned **exactly five** chunks. Top-k is constant. There is no “no relevant documents” path.
- **Coverage.** Only **5 / 134** catalog titles (3.7%) appear in the 125 retrieved chunks. Hits sit in a RAG/evaluation pocket (for example WOLF). Most categories in the shared list never show up in this sample.
- **Error handling.** An invalid API key correctly returns **HTTP 401**. A malformed JSON body returns **HTTP 502** (bad gateway) rather than a 4xx validation error — clients cannot distinguish “your JSON is broken” from “the backend died”.

**Limits of this evaluation.** No humans in the loop. Gold is not PDF-grounded. The test set is small (25). Coverage is inferred from titles in chunk text, not from file IDs (the `/v1/context` cache had no `files` metadata). The Lehmus judge can itself be unfaithful. Logs and UI flows do not exist yet.

## Final verdict and areas to improve

**Verdict.** LiteratureExplorer is a usable prototype for *some* AI-engineering RAG questions, but it is not ready to ship as a trusted learning assistant. Retrieval almost always returns something, generation is often fluent, and a subset of answers is well grounded (for example WOLF, RAG definition, embeddings). It also refuses on in-domain terms that a knowledge base on AI engineering should cover, leaks parametric facts on out-of-domain prompts, and never abstains for lack of documents because top-k is fixed at five.

**Recommendations (priority order).**

1. **Grounded refusal policy.** If no chunk is relevant, say so and cite nothing. Do not answer Finland/cake from the base model. Do not return five weakly related passages as if they were evidence.
2. **Retrieval quality before UI.** Add a relevance threshold, hybrid search, and reranking. Measure recall against the catalog (one question per category, including agents, safety, and HAI). Indexing or metadata may be incomplete.
3. **Cover the advertised corpus.** Users will ask about ReAct, AutoGen, prompt injection, and “Attention Is All You Need”. Spot-check those titles. The current sample barely leaves the RAG subset.
4. **Define RAGAS / faithfulness / context precision in the KB, or stop claiming evaluation literacy.** Three core in-domain questions failed closed with `I don't know.`
5. **Citations in the chat response.** The context route returns text only; the UI will need document id, title, and span. The evaluation could not map chunks to files.
6. **Keep evaluation in CI.** Replay `responses.jsonl` through Ragas; do not burn endpoint quota. Re-judge only on `--force`.

Until (1)–(3) are addressed, XYZ Inc. should treat the endpoint as an internal demo, not as a product developers can rely on for learning AI engineering.
