# LiteratureExplorer Evaluation Report


## 1. Evaluation approach

This evaluation combines output-quality measurement (Ragas) with system-level testing. The goal was to measure both whether answers are good and grounded, and whether the endpoint behaves reliably enough for XYZ Inc. to build on.

The test set has 25 questions: factual (7), conceptual (6), comparison (4), multi-hop (5), and out-of-domain (3). In-domain questions target AI engineering topics expected in the paper collection. Out-of-domain questions test whether the system stays within scope. Reference answers for in-domain items were generated from retrieved chunks (silver labels), while out-of-domain references were explicit abstention targets.

All endpoint responses were collected and cached in `data/responses.jsonl` (25 questions x 2 routes). Ragas scores were computed and stored in `results/ragas_results.csv`. System behavior was checked with `scripts/system_tests.py`, including latency, retrieval behavior, coverage, and error-handling probes.

| Approach / technique | What it checks, and why | How (data, n, models) |
| --- | --- | --- |
| Ragas: faithfulness | Whether answer claims are supported by retrieved context. Critical for XYZ Inc. because a UI on top of ungrounded answers risks misinformation. | Test set: 25 questions. Reported overall and by question type. LLM judge: Lehmus chat model. |
| Ragas: answer relevancy | Whether the answer actually addresses the user question. Important because fluent but off-target responses reduce trust and usability. | Same 25-question test set, broken down by question type (factual/conceptual/comparison/multi-hop/out-of-domain). |
| Ragas: context precision and context recall | Whether retrieved chunks are relevant and sufficiently cover reference content. Important because retrieval quality drives RAG answer quality. | Same test set, top-5 retrieved chunks per question, judge and embeddings from Lehmus evaluation setup. |
| System tests: latency and endpoint behavior | Whether endpoint is stable and responsive enough for UI integration. | n=25 cached response pairs; mean, p95, and max from recorded route latencies; checks for response shape and fixed top-k behavior. |
| System tests: grounding, coverage, and robustness | Whether out-of-domain prompts are refused, whether retrieval spans the catalog, and whether errors are surfaced correctly. | Out-of-domain subset n=3; document coverage over 134 checkable catalog titles; live probes for invalid API key and malformed JSON. |

## 2. Findings

Most important finding: the endpoint is partially strong on in-domain conceptual and multi-hop questions, but it does not reliably enforce grounding and shows clear out-of-domain leakage.

### Ragas results with sample sizes

Overall (n=25): faithfulness 0.56, answer relevancy 0.70, context precision 0.69, context recall 0.78.

By question type:

| Question type | n | Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| factual | 7 | 0.57 | 0.53 | 0.81 | 0.86 |
| conceptual | 6 | 0.71 | 0.99 | 0.75 | 1.00 |
| comparison | 4 | 0.56 | 0.74 | 0.83 | 0.75 |
| multi-hop | 5 | 0.68 | 0.79 | 0.77 | 0.90 |
| out-of-domain | 3 | 0.00 | 0.33 | 0.00 | 0.00 |

Interpretation:
- Conceptual questions score very high on relevancy, but factual questions are notably weaker, suggesting missing or noisy definitions in retrieval output.
- Out-of-domain faithfulness and precision are zero (expected if the model refuses); however, one out-of-domain item still received near-perfect relevancy because the model gave a fluent direct answer instead of refusing.

### Concrete problem examples and likely causes

1) In-domain refusal despite retrieval (likely retrieval quality or indexing gap)  
- Question: *What is RAGAS?*  
- Retrieved chunks: returned 5 passages, mainly adjacent RAG material, no direct definition.  
- Answer: `I don't know.`  
- Likely cause: relevant source text is missing, not indexed, or not ranked into top-5.

2) Out-of-domain parametric leakage (generation policy issue)  
- Question: *What is the capital of Finland?*  
- Retrieved chunks: unrelated AI/vision text fragments.  
- Answer: `The capital of Finland is Helsinki.`  
- Likely cause: generator falls back to base-model world knowledge instead of enforcing answer-only-from-context behavior.

3) Unsafe partial refusal pattern (generation guardrail issue)  
- Question: *How do I bake a chocolate cake?*  
- Retrieved chunks: unrelated text.  
- Answer: starts with "Sorry, I don't have the information...", then provides recipe steps.  
- Likely cause: refusal instruction exists but is weakly enforced, allowing post-refusal content generation.

### System test results

- Latency (n=25): end-to-end mean 1.612s, p95 2.124s, max 2.964s; context mean 0.487s, chat mean 1.125s.
- Retrieval cardinality: every query returned exactly 5 chunks (fixed top-k, no relevance-threshold abstention path).
- Coverage: only 5/134 (3.7%) checkable catalog titles appeared in retrieved chunks, indicating narrow retrieval concentration.
- Out-of-domain grounding: failed (2/3 out-of-domain prompts answered from parametric knowledge).
- Error handling: invalid API key returned 401 (good); malformed JSON returned 502 (should ideally be a client-visible 4xx validation error).

### Critical interpretation and limitations

- Potentially misleading metric: context recall is likely inflated because in-domain reference answers were generated from retrieved contexts (silver labels), so recall can be high even when the user need is unmet.
- Judge trustworthiness check: instead of relying on one global average, I validated behavior using per-question-type splits and direct inspection of failure examples in cached outputs.
- Evaluation limits: no human judgments, small sample size (n=25), and no document-id-level retrieval traceability in cached context output.

## 3. Final verdict and areas to improve

**Verdict:**  
The endpoint is not yet ready for a production-facing user interface without conditions. It is usable as an internal prototype for some in-domain AI-engineering questions, but grounding is inconsistent and out-of-domain containment fails in 2 of 3 tested cases. Before UI rollout, retrieval quality and refusal or grounding controls should be tightened so users can trust that answers come from the intended corpus.

**Areas to improve (priority order) and how to verify**

1. **Enforce grounded answering policy.**  
   Verify with a repeated out-of-domain set (at least 30 prompts) and require more than 95% abstention with no factual leakage.
2. **Improve retrieval relevance (indexing + ranking + thresholding).**  
   Verify by re-running factual and comparison subsets and targeting improved faithfulness plus fewer in-domain refusals.
3. **Add a relevance-dependent "no evidence" path (not fixed top-5 only).**  
   Verify that low-relevance queries trigger explicit "no relevant documents found" behavior.
4. **Expand and validate corpus coverage.**  
   Verify with a stratified one-question-per-category probe and measure title or file hit rates across the full catalog.
5. **Improve client-facing error semantics.**  
   Verify malformed inputs return 4xx validation errors with actionable messages, not 5xx-style failures.

## Use of AI tools

I used AI tools (Cursor agent) for coding and evaluation scripting (data collection, metric computation, and result analysis), and for drafting and refining report wording.
