# Design

Predict the 12 products each customer buys next week. Stage 1 retrieves about 200 candidates per
customer; stage 2 ranks them with LightGBM. Data: H&M purchases (Kaggle), used only as the source.

## Time split (the rule everything depends on)

Transactions run 2018-09-20 to 2020-09-22. Weeks are 7-day label windows counted back from the end.

| name | label window (inclusive) | use |
|---|---|---|
| w0 | 2020-09-16 to 2020-09-22 | **test: scored once, at the end** |
| w1 | 2020-09-09 to 2020-09-15 | validation: every tuning choice |
| w2, w3, w4, w5 | the four weeks before | ranker training labels |

`cutoff(k)` is the first day of week k. Anything used to predict week k (popularity, histories,
co-purchase counts, features, retrieval model, vocabularies) may read only rows with
`t_dat < cutoff(k)`. Tuning: train on w2..w5, score on w1. Final: refit on w1..w5 with the
chosen settings and round count, score w0 once.

Evaluated customers: everyone with at least one purchase in the label week, including customers
with no history. Metric: MAP@12 as Kaggle defines it (denominator `min(#distinct bought, 12)`,
repeat predictions count once). Also recall@12, candidate recall, coverage, warm/cold split and a
paired bootstrap over customers for the difference between methods.

## Machine limits

16 GB RAM and one 8 GB GPU, both shared with other projects. Our processes must stay under about
4 GB RAM: DuckDB `memory_limit='2GB'`, `threads=6`, spill to `data/tmp`; LightGBM `num_threads=6`;
process customers in chunks; use int32 ids and float32. Never load all transactions into pandas.
Development and tests use CPU and made-up data only.

## Layout and contracts

Package `recsys` in `src/`. Python 3.12, type hints, ruff-clean (line length 100). All paths come
from a `Settings` dataclass so tests can point at a temp folder.

- `config.py` `Settings(root: Path, raw_dir, db_path, artifacts_dir, reports_dir, end_date: date, seed=42,
  n_candidates=200, threads=6, memory_limit="2GB", ...)`; `Settings.default()`; `cutoff(k) -> date`;
  `label_window(k) -> (start, end_inclusive)`.
- `synth.py` `write_synthetic(raw_dir, n_customers, n_articles, n_weeks, seed)`: the three CSVs with the real
  column names, null patterns and real structure (repeat buying, trends, co-purchase, age taste).
- `data.py` `connect(settings) -> duckdb connection`; `build(settings)` loads the CSVs using
  `sql/*.sql` and runs data checks. Tables:
  - `customers(cid INT, customer_id VARCHAR, age INT, age_bucket INT, club_member_status, fashion_news_frequency, postal_code)`
  - `articles(aid INT, article_id VARCHAR(10 chars, leading zero kept), product_code INT, prod_name, product_type_no,
    graphical_appearance_no, colour_group_code, department_no, index_code, index_group_no, section_no, garment_group_no)`
  - `tx(t_dat DATE, cid INT, aid INT, price FLOAT, channel INT)` sorted by date. `cid`/`aid` are dense, 0-based.
- `metrics.py` `ap_at_k`, `map_at_k(pred, truth, k=12)`, `recall_at_k`, `paired_bootstrap(a, b, n, seed)`.
  `pred` is a DataFrame `(cid, aid, rank)`; `truth` is `(cid, aid)` distinct.
- `evaluate.py` `truth(con, settings, k)`, `score(pred, truth) -> dict` with per-customer AP available.
- `baselines.py` `popularity(con, settings, k, cids) -> pred`, `buy_again(...)` (own recent items first, filled
  with popularity), `rules(...)` (buy-again + co-purchase + age-group popularity: the strong hand-made reference).
- `candidates.py` `generate(con, settings, k, cids, retrieval=None) -> DataFrame` with one row per `(cid, aid)`, plus per-source
  rank/score columns (null when that source did not return the item). Sources: own past items, co-purchase
  item-to-item, popularity, age-group popularity, other colours of the same `product_code`, two-tower.
- `twotower.py` user tower = pooled embeddings of recent purchases + age; item tower = id embedding + attribute
  embeddings; in-batch softmax with logQ correction. `train(con, settings, k, device) -> model`, saved to `artifacts/twotower_w{k}.pt`;
  `retrieve(model, con, settings, k, cids, topn) -> (cid, aid, score, rank)` by exact dot product. One model per cutoff.
  A training pair counts half as much for every 7 days before the cutoff (`pair_half_life_days`), so the model follows
  current taste. `pair_scores(model, con, settings, k, pairs)` gives three ranking features for every candidate, whichever source
  found it: how well it matches the customer, their newest item and their recent items.
- `features.py` `add_features(con, settings, k, cands) -> DataFrame`; `FEATURES` list (77). SQL-first in DuckDB.
  One `sql/feat_*.sql` file per group: customer, item and pair history, recent item and product trends, sales within the age group,
  who buys the item, what is bought next after the customer's recent items, and what is bought on the same day.
- `ranker.py` `train(...)`, `predict(...)`: LightGBM lambdarank, grouped by (week, customer); all positives plus sampled negatives in
  training, all candidates when scoring. Rows for customers whose candidates hold no positive are dropped from training only.
- `pipeline.py` CLI: `python -m recsys.pipeline {build,retrieval,tune,final,report} [--sample]`. Each step is resumable and
  writes JSON to `reports/`. `final` is the only code that scores w0 and refuses to run twice unless `--force`.
- `app/api.py` FastAPI: `GET /health`, `GET /recommend/{customer_id}?k=12`; unknown customers get popularity.
  `app/demo.py` Streamlit: a customer's history next to their recommendations, with the reason each item was retrieved.

## Pass mark

On w0 the full system beats popularity **and** buy-again on MAP@12 with the bootstrap 95% interval of the difference above zero.
References: 0.021 for a well-known rule-based entry and 0.038 for first place on Kaggle's hidden week, which is a different week, so
they are context and not a like-for-like comparison.

## Version 2, and how it was accepted

The test week had already been scored once when version 2 was built, so it could not be used to decide anything. The rule:
version 2 replaces version 1 only if it is better on **both** w1 and w2, with rankers trained on earlier weeks only.

- w1: trained on w5 to w2, with the number of trees chosen on w1.
- w2: trained on w5 to w3 with that same number of trees, so no ranker choice was fitted to w2.
- One choice did see w2: the 7-day half-life was picked by retrieval recall on w2 and w3. Both weeks preferred it.
- Version 2 is judged as one bundle (newer purchases weigh more, 30 more features, a sparser ranker) by a paired bootstrap over
  customers. Further changes on top of it that were not clearly better on both weeks were left out.

The outcome is in `reports/improvement.json`, and `experiments/compare_versions.py` does the comparison (a tidied form of the
script that made those numbers). The test week is then scored a second time, and the README says so.
