# Results

## Test week (w0)

Purchases from 2020-09-16 to 2020-09-22 by 68,984 customers (63,412 with earlier purchases, 5,572 without). Rankers were refitted on w5, w4, w3, w2, w1.

**The test week was opened 2 times. These scores are from run 2, so they are not a clean single test.**

MAP@12 of every finished scoring:

| Run | Date | Full system | Hand-made rules | Buy again |
|---|---|---|---|---|
| 1 | 2026-12-23 | 0.03986 | 0.02843 | 0.02544 |
| 2 | 2026-12-23 | 0.04137 | 0.02937 | 0.02647 |

| Method | MAP@12 | Recall@12 | Coverage | MAP@12 warm | MAP@12 cold |
|---|---|---|---|---|---|
| Popularity | 0.00710 | 0.0250 | 0.000 | 0.00714 | 0.00673 |
| Two-tower only | 0.02377 | 0.0575 | 0.101 | 0.02509 | 0.00882 |
| Buy again | 0.02647 | 0.0528 | 0.209 | 0.02820 | 0.00673 |
| Retrieval only (blend order) | 0.02896 | 0.0683 | 0.383 | 0.03066 | 0.00964 |
| Hand-made rules | 0.02937 | 0.0617 | 0.173 | 0.03121 | 0.00839 |
| Ranker, no two-tower candidates | 0.03964 | 0.0851 | 0.124 | 0.04217 | 0.01087 |
| Ranker, with two-tower candidates | 0.04137 | 0.0893 | 0.121 | 0.04405 | 0.01091 |

Full system (Ranker, with two-tower candidates) minus each other method, paired bootstrap over customers:

| Compared with | MAP@12 difference | 95% interval |
|---|---|---|
| Popularity | +0.03427 | [+0.03313, +0.03537] |
| Buy again | +0.01490 | [+0.01413, +0.01566] |
| Hand-made rules | +0.01201 | [+0.01127, +0.01269] |
| Ranker, no two-tower candidates | +0.00173 | [+0.00137, +0.00218] |
| Retrieval only (blend order) | +0.01241 | [+0.01178, +0.01312] |
| Two-tower only | +0.01760 | [+0.01675, +0.01855] |

Pass mark (beats popularity and buy-again, both intervals above zero): **met**.

Candidate recall: no twotower 0.2211, twotower 0.2490.

| Step | Seconds |
|---|---|
| frames | 0.5 |
| train_rankers | 1162.9 |
| predict_baselines | 21.8 |
| predict_no_twotower | 1303.2 |
| predict_twotower | 1535.1 |
| score | 11.7 |

A rebuild in a separate copy also scored this week: 0.04149 for the full system (`reproduction.json`). It is not counted in the runs above.

## Validation week (w1)

Purchases from 2020-09-09 to 2020-09-15, rankers trained on w5, w4, w3, w2. Every choice was made here, so these scores are slightly optimistic.

| Method | MAP@12 | Recall@12 | Coverage | MAP@12 warm | MAP@12 cold |
|---|---|---|---|---|---|
| Popularity | 0.00700 | 0.0223 | 0.000 | 0.00704 | 0.00640 |
| Two-tower only | 0.02188 | 0.0532 | 0.103 | 0.02276 | 0.01096 |
| Buy again | 0.02608 | 0.0497 | 0.214 | 0.02768 | 0.00640 |
| Retrieval only (blend order) | 0.02773 | 0.0651 | 0.384 | 0.02918 | 0.00978 |
| Hand-made rules | 0.02831 | 0.0588 | 0.178 | 0.02996 | 0.00795 |
| Ranker, no two-tower candidates | 0.03830 | 0.0805 | 0.126 | 0.04059 | 0.01011 |
| Ranker, with two-tower candidates | 0.03888 | 0.0837 | 0.123 | 0.04113 | 0.01107 |

Picked: Ranker, with two-tower candidates, `sparse` parameters, 792 trees, popularity over 14 days, buy-again over 56 days. Rules: copurchase days 56, rules max pairs 8, buy again days 28, popularity days 14.

Candidate recall by source: the share of a customer's purchases found, at any rank, averaged over customers. It is measured after the cap on candidates per customer, so a source is not credited with items that the cap removed.

| Source | no twotower | twotower |
|---|---|---|
| all | 0.2056 | 0.2333 |
| own | 0.0455 | 0.0455 |
| copurchase | 0.0666 | 0.0661 |
| pop | 0.0914 | 0.0878 |
| agepop | 0.1104 | 0.1025 |
| product | 0.0371 | 0.0371 |
| twotower | not used | 0.1767 |

Ranker trials:

| Candidates | Name | Trees | MAP@12 |
|---|---|---|---|
| no twotower | default | 484 | 0.03803 |
| no twotower | slow | 677 | 0.03830 |
| no twotower | sparse | 677 | 0.03817 |
| twotower | default | 344 | 0.03849 |
| twotower | slow | 539 | 0.03881 |
| twotower | sparse | 792 | 0.03888 |

Two-tower minus no two-tower: +0.00058 MAP@12, 95% interval [+0.00020, +0.00094].

| Step | Seconds |
|---|---|
| frames | 1938.2 |
| baselines | 300.4 |
| retrieval_only | 24.8 |
| rankers | 11449.5 |


## Version 2 against version 1

MAP@12 for all buyers of each week. w1 and w2 decided what was adopted: version 2 is compared with version 1, and each further change with version 2. The w0 row was measured afterwards, from the predictions of the two scorings, and decided nothing. Rankers train on the weeks before the scored one. The number of trees is chosen on w1 and reused unchanged for w2. Intervals: 95%, paired bootstrap over customers.

| Change | Week | Before | After | Difference | 95% interval |
|---|---|---|---|---|---|
| version 2 against version 1 | w1 | 0.03790 | 0.03887 | +0.00097 | [+0.00057, +0.00136] |
| version 2 against version 1 | w2 | 0.03813 | 0.03947 | +0.00134 | [+0.00095, +0.00173] |
| version 2 against version 1 | w0 | 0.03986 | 0.04137 | +0.00152 | [+0.00110, +0.00198] |
| two-tower weight 2.0 instead of 0.8 | w1 | 0.03887 | 0.03922 | +0.00035 | [+0.00011, +0.00059] |
| two-tower weight 2.0 instead of 0.8 | w2 | 0.03947 | 0.03926 | -0.00021 | [-0.00052, +0.00006] |
| two-tower weight 2.0 and 300 candidates | w1 | 0.03887 | 0.03916 | +0.00029 | [+0.00004, +0.00056] |
| two-tower weight 2.0 and 300 candidates | w2 | 0.03947 | 0.03965 | +0.00018 | [-0.00010, +0.00044] |
| average of 3 rankers with different seeds | w1 | 0.03887 | 0.03890 | +0.00003 | [-0.00012, +0.00019] |
| average of 3 rankers with different seeds | w2 | 0.03947 | 0.03958 | +0.00011 | [-0.00006, +0.00027] |
| average of 3 rankers plus the slow setting | w1 | 0.03887 | 0.03889 | +0.00002 | [-0.00014, +0.00017] |
| average of 3 rankers plus the slow setting | w2 | 0.03947 | 0.03968 | +0.00021 | [+0.00003, +0.00038] |
