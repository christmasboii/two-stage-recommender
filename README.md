# Two-stage recommendation system

Predicts the 12 products each customer will buy next week, out of 105,542, from 31.8 million past
purchases. Stage 1 retrieves about 200 likely products per customer. Stage 2 ranks them with a
LightGBM model.

**Result:** MAP@12 of **0.0414** on a final held-back week, 41% above tuned hand-made rules (0.0294)
and 56% above a buy-again baseline (0.0265). This is version 2, and that week had already been scored
once with version 1, which got 0.0399. The final week played no part in choosing version 2.

## Results on the test week

16 to 22 September 2020, all 68,984 customers who bought something, including 5,572 with no earlier
purchases.

| Method | MAP@12 | Recall@12 |
|---|---|---|
| Popularity | 0.0071 | 0.025 |
| Two-tower retrieval alone | 0.0238 | 0.058 |
| Buy again, filled with popular items | 0.0265 | 0.053 |
| Hand-made rules (buy again, bought together, popular by age) | 0.0294 | 0.062 |
| Ranker, without two-tower candidates | 0.0396 | 0.085 |
| **Full system** | **0.0414** | **0.089** |

- The gain over buy-again is +0.0149 MAP@12, with a 95% interval of 0.0141 to 0.0157 (paired
  bootstrap over customers).
- The learned retrieval model adds +0.0017 (0.0014 to 0.0022): real, but small next to the ranker.
- Rebuilding from a fresh clone, with the settings already chosen, gave 0.0415
  ([reports/reproduction.json](reports/reproduction.json)). The retrieval model trains slightly
  differently each time on a GPU, and the intervals above do not include that.
- Repeating the tuning from a fresh clone, with retrained retrieval models, scored 0.0391 on 9 to 15
  September against 0.0389 ([reports/tuning_rerun.json](reports/tuning_rerun.json)). The baselines
  chose the same settings. The full system's two best ranker settings were tied within 0.0001 both
  times and swapped places, and the best number of trees moved between about 540 and 790, so those
  exact choices matter little. The published settings were not changed.
- Every table and interval is in [reports/results.md](reports/results.md), written by the code from
  `reports/*.json`.

### From version 1 to version 2

Version 2 weighs recent purchases more when training retrieval, and gives the ranker 30 more
features about current trends. It had to beat version 1 on two earlier weeks before the final week was
scored again:

| Week | Version 1 | Version 2 | Gain, 95% interval |
|---|---|---|---|
| 9 to 15 Sep | 0.0379 | 0.0389 | 0.0006 to 0.0014 |
| 2 to 8 Sep | 0.0381 | 0.0395 | 0.0010 to 0.0017 |
| 16 to 22 Sep (final week) | 0.0399 | 0.0414 | 0.0011 to 0.0020 |

- The first two rows are not fully independent. The features and ranker settings were chosen on 9 to
  15 September, and how fast old purchases lose weight was picked partly on 2 to 8 September. About 45
  smaller trials on earlier weeks led to version 2.
- Four further changes, such as 300 candidates or averaging several rankers, were not clearly better on
  both earlier weeks and were left out. The comparison code is
  [experiments/compare_versions.py](experiments/compare_versions.py).
- The buy-again and hand-made baselines are also stronger than in version 1. A review of version 1
  found, on the final week, that ordering same-day purchases by recent sales helps them, so they now do that.

MAP@12 rewards putting products the customer really buys near the top of the 12.

## How it works

```
purchases before the week
   ├─ own past items ─────────┐
   ├─ bought together ────────┤
   ├─ popular, popular by age ┼─> up to 200 candidates ─> LightGBM ranker ─> top 12
   ├─ other colours ──────────┤       per customer          77 features
   └─ two-tower model ────────┘
```

1. **Retrieval** (`candidates.py`, `twotower.py`). Six sources. The two-tower model is a small
   PyTorch network that places customers and products in the same 64-number space, so that likely
   purchases are close together. The candidates contain 24.9% of what customers go on to buy, which
   caps what the ranker can reach.
2. **Ranking** (`features.py`, `ranker.py`). LightGBM lambdarank over customer, product and
   customer-product features, built with DuckDB SQL.

## How the test week stays unseen

| Weeks | Used for |
|---|---|
| 12 Aug to 8 Sep 2020 | training the ranker |
| 9 to 15 Sep | every tuning choice |
| 2 to 8 Sep | second check of version 2, with rankers trained on earlier weeks only |
| **16 to 22 Sep** | **scored for each version only after its settings were committed** |

- Everything used to predict a week reads only purchases from before that week. Tests add later
  purchases and require identical output, and also change a purchase from the day before and require
  different output.
- After tuning, the ranker was refitted with the 9 to 15 September week included, keeping the
  chosen settings.
- `pipeline final` records that the test week was opened before it reads the answers, and refuses to
  run again without `--force`.

## Run it

Python 3.12. The last command tries the whole pipeline on made-up data in about a minute, with no
Kaggle download and no GPU. Installing takes about 9 minutes and the tests 2:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m recsys.pipeline --sample
```

For the real result, accept the competition rules on Kaggle, put `articles.csv`, `customers.csv` and
`transactions_train.csv` in `data/raw`, and run:

```powershell
.\.venv\Scripts\python.exe -m recsys.pipeline build
.\.venv\Scripts\python.exe -m recsys.pipeline retrieval --device cuda
.\.venv\Scripts\python.exe -m recsys.pipeline tune
.\.venv\Scripts\python.exe -m recsys.pipeline final --force
.\.venv\Scripts\python.exe -m recsys.pipeline report
```

`--force` is needed because this repository already records two scorings of the test week. Retrieval
training took 25 minutes on a laptop RTX 4060. On a free Kaggle machine with 4 processor cores, tuning
took 3.8 hours and the final step 1.1 hours, reusing features that tuning had saved.

The API and demo use the finished model:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app
.\.venv\Scripts\python.exe -m streamlit run app/demo.py
```

`GET /recommend/{customer_id}?k=12` returns the products and the sources that suggested each one. An
unknown customer gets the week's popular products. One recommendation takes about 0.35 seconds
(median of 59 customers on the same laptop while a training job was also running, called in Python
without network time, measured by
`python -m app.latency` and saved in [reports/latency.json](reports/latency.json)).

## Limits

- **New customers are barely helped.** For customers with no earlier purchases MAP@12 is 0.0109,
  against 0.0067 for popularity.
- **It favours a narrow range.** The top 12 lists cover 12% of all products, against 21% for
  buy-again.
- **The final week was scored four times:** once for each version, plus a rebuild check of each.
  Version 2 was chosen without it, but this is weaker evidence than a fresh week.
- **It was tested in one September.** Other seasons were not tried.
- **It predicts purchases, not the effect of recommending.** That needs a live A/B test.
- **It is not a live service.** A third of a second per request is slow because features are computed on
  demand. A real system would precompute them.
- The data's Kaggle competition was scored on a different, hidden week, so these numbers cannot be
  compared directly with its leaderboard.

## Data

H&M Personalized Fashion Recommendations, from
[Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations). Its rules
allow non-commercial and academic use. No data, customer-level output or trained model is stored in
this repository.

Built in December 2026. The design and time split are in [DESIGN.md](DESIGN.md).
