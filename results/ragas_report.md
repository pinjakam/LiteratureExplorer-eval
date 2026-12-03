# Overall Results

Scored questions: **25**. Skipped: **0**.

| Metric | All scored | In-domain | Out-of-domain |
| --- | --- | --- | --- |
| faithfulness | 0.5555 | 0.6312 | 0.0000 |
| answer_relevancy | 0.7023 | 0.7526 | 0.3333 |
| context_precision | 0.6926 | 0.7871 | 0.0000 |
| context_recall | 0.7800 | 0.8864 | 0.0000 |

Out-of-domain items use a fixed refusal gold label. Their context recall/precision
describe whether retrieved chunks support that refusal, not whether the system
answered a world-knowledge question correctly. Read them separately from in-domain scores.

# By Question Type

## factual

n = 7

- faithfulness: 0.5748
- answer_relevancy: 0.5320
- context_precision: 0.8054
- context_recall: 0.8571

## conceptual

n = 6

- faithfulness: 0.7083
- answer_relevancy: 0.9889
- context_precision: 0.7500
- context_recall: 1.0000

## comparison

n = 4

- faithfulness: 0.5557
- answer_relevancy: 0.7389
- context_precision: 0.8333
- context_recall: 0.7500

## multi_hop

n = 5

- faithfulness: 0.6780
- answer_relevancy: 0.7889
- context_precision: 0.7689
- context_recall: 0.9000

## out_of_domain

n = 3

- faithfulness: 0.0000
- answer_relevancy: 0.3333
- context_precision: 0.0000
- context_recall: 0.0000

# Skipped rows

- none
