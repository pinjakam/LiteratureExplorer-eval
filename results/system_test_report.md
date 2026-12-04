# System tests

Ran at 2026-12-04T16:02:02.507234+00:00.

Summary: 4 pass, 2 warn, 1 fail, 0 skip.

## cached_response_shape — pass

25 cached rows have answer, contexts, and latencies

## latency — pass

end-to-end mean 1.612s, p95 2.124s (context 0.487s, chat 1.125s)

## retrieval_cardinality — pass

every query returned exactly 5 chunks (fixed top-k, not a relevance-dependent miss)

## document_coverage — warn

5 / 134 catalog titles appear in retrieved chunks (3.7%). Retrieval is concentrated, not collection-wide.

## out_of_domain_grounding — fail

2 of 3 out-of-domain questions were answered from parametric knowledge

## in_domain_refusals — warn

3 in-domain questions refused despite retrieved chunks

## error_handling — pass

invalid key -> HTTP 401; malformed body -> HTTP 502
