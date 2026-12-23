# Two-stage recommendation system

Predicts the 12 products each customer will buy next week, out of 105,542, from 31.8 million past
purchases. Stage 1 retrieves about 200 likely products per customer. Stage 2 ranks them with a
LightGBM model.

**Result:** MAP@12 of **0.0399** on a final week that was held back and scored once. That is 40%
above tuned hand-made rules (0.0284) and 57% above a simple buy-again baseline (0.0254).

## Results on the test week

16 to 22 September 2020, all 68,984 customers who bought something, including 5,572 with no earlier
purchases.

| Method | MAP@12 | Recall@12 |
|---|---|---|
| Popularity | 0.0071 | 0.025 |
| Two-tower retrieval alone | 0.0220 | 0.051 |
| Buy again, filled with popular items | 0.0254 | 0.053 |
| Hand-made rules (buy again, bought together, popular by age) | 0.0284 | 0.062 |
| Ranker, without two-tower candidates | 0.0379 | 0.082 |
| **Full system** | **0.0399** | **0.086** |

- The gain over buy-again is +0.0144 MAP@12, with a 95% interval of 0.0136 to 0.0152 (paired
  bootstrap over customers).
- An independent review after scoring found that buy-again improves to 0.0265 if items bought on the
  same day are ordered by recent sales. The best of 24 simple variants it tried on the test week
  reached 0.0277, still below the hand-made rules.
- The learned retrieval model adds +0.0020 (0.0016 to 0.0024): real, but small next to the ranker.
- Rebuilding everything from a fresh clone, with the settings already chosen, gave 0.0401 for the
  full system. The retrieval model trains slightly differently each time on a GPU, and the interval
  above does not include that.
- Every table and interval is in [reports/results.md](reports/results.md), written by the code from
  `reports/*.json`.

MAP@12 rewards putting products the customer really buys near the top of the 12.

## How it works

```
purchases before the week
   ├─ own past items ─────────┐
   ├─ bought together ────────┤
   ├─ popular, popular by age ┼─> up to 200 candidates ─> LightGBM ranker ─> top 12
   ├─ other colours ──────────┤       per customer          47 features
   └─ two-tower model ────────┘
```

1. **Retrieval** (`candidates.py`, `twotower.py`). Six sources. The two-tower model is a small
   PyTorch network that places customers and products in the same 64-number space, so that likely
   purchases are close together. The candidates contain 23.5% of what customers go on to buy, which
   caps what the ranker can reach.
2. **Ranking** (`features.py`, `ranker.py`). LightGBM lambdarank over customer, product and
   customer-product features, built with DuckDB SQL.

## How the test week stays unseen

| Weeks | Used for |
|---|---|
| 12 Aug to 8 Sep 2020 | training the ranker |
| 9 to 15 Sep | every tuning choice |
| **16 to 22 Sep** | **scored once, after the settings were committed** |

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

`--force` is needed because this repository already records its one scoring of the test week. On a
laptop with an RTX 4060 and 16 GB of memory, retrieval training took 18 minutes and under 0.6 GB of
GPU memory. On the processor, tuning took 52 minutes and the final step 21, reusing features that
tuning had saved (47 without them). DuckDB is limited to 2 GB of memory.

The API and demo use the finished model:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app
.\.venv\Scripts\python.exe -m streamlit run app/demo.py
```

`GET /recommend/{customer_id}?k=12` returns the products and the sources that suggested each one. An
unknown customer gets the week's popular products. One recommendation takes about 0.5 seconds
(median of 59 customers on the same laptop, called in Python without network time, measured by
`python -m app.latency` and saved in [reports/latency.json](reports/latency.json)).

## Limits

- **New customers are barely helped.** For customers with no earlier purchases MAP@12 is 0.0091,
  against 0.0067 for popularity.
- **It favours a narrow range.** The top 12 lists cover 12% of all products, against 21% for
  buy-again.
- **It was tested on one week in September.** Other seasons were not tried.
- **It predicts purchases, not the effect of recommending.** That needs a live A/B test.
- **It is not a live service.** Half a second per request is slow because features are computed on
  demand. A real system would precompute them.
- The data's Kaggle competition was scored on a different, hidden week, so these numbers cannot be
  compared directly with its leaderboard.

## Data

H&M Personalized Fashion Recommendations, from
[Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations). Its rules
allow non-commercial and academic use. No data, customer-level output or trained model is stored in
this repository.

Built in December 2026. The design and time split are in [DESIGN.md](DESIGN.md).
