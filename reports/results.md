# Results

The test week has not been scored yet.

## Validation week (w1)

Purchases from 2020-09-09 to 2020-09-15, rankers trained on w5, w4, w3, w2. Every choice was made here, so these scores are slightly optimistic.

| Method | MAP@12 | Recall@12 | Coverage | MAP@12 warm | MAP@12 cold |
|---|---|---|---|---|---|
| Popularity | 0.00700 | 0.0223 | 0.000 | 0.00704 | 0.00640 |
| Two-tower only | 0.02063 | 0.0474 | 0.118 | 0.02183 | 0.00588 |
| Buy again | 0.02512 | 0.0496 | 0.220 | 0.02664 | 0.00640 |
| Retrieval only (blend order) | 0.02669 | 0.0626 | 0.389 | 0.02812 | 0.00907 |
| Hand-made rules | 0.02749 | 0.0588 | 0.182 | 0.02908 | 0.00795 |
| Ranker, no two-tower candidates | 0.03703 | 0.0780 | 0.128 | 0.03924 | 0.00969 |
| Ranker, with two-tower candidates | 0.03804 | 0.0806 | 0.121 | 0.04032 | 0.00991 |

Picked: Ranker, with two-tower candidates, `slow` parameters, 895 trees, popularity over 14 days, buy-again over 56 days. Rules: copurchase days 56, rules max pairs 8, buy again days 28, popularity days 14.

Candidate recall by source: the share of a customer's purchases found, at any rank, averaged over customers. It is measured after the cap on candidates per customer, so a source is not credited with items that the cap removed.

| Source | no twotower | twotower |
|---|---|---|
| all | 0.2056 | 0.2178 |
| own | 0.0455 | 0.0455 |
| copurchase | 0.0666 | 0.0661 |
| pop | 0.0914 | 0.0849 |
| agepop | 0.1104 | 0.0984 |
| product | 0.0371 | 0.0371 |
| twotower | not used | 0.1491 |

Ranker trials:

| Candidates | Name | Trees | MAP@12 |
|---|---|---|---|
| no twotower | default | 284 | 0.03682 |
| no twotower | small_trees | 315 | 0.03661 |
| no twotower | large_trees | 195 | 0.03699 |
| no twotower | slow | 604 | 0.03703 |
| twotower | default | 345 | 0.03792 |
| twotower | small_trees | 491 | 0.03762 |
| twotower | large_trees | 181 | 0.03796 |
| twotower | slow | 895 | 0.03804 |

Two-tower minus no two-tower: +0.00102 MAP@12, 95% interval [+0.00067, +0.00138].

| Step | Seconds |
|---|---|
| frames | 720.6 |
| baselines | 698.6 |
| retrieval_only | 33.0 |
| rankers | 1669.9 |
