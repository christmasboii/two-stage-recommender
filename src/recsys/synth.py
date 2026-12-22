"""Made-up data with the real files' column names, null patterns and purchase structure."""

from __future__ import annotations

import hashlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

END_DATE = date(2020, 9, 22)
N_SEGMENTS = 4  # taste groups, tied to age

_COLOURS = [(9, "Black"), (10, "White"), (73, "Dark Blue"), (43, "Dark Red"), (51, "Light Pink")]
_TYPES = [
    (253, "Vest top", "Garment Upper body", 1002, "Jersey Basic"),
    (272, "Trousers", "Garment Lower body", 1009, "Trousers"),
    (265, "Dress", "Garment Full body", 1013, "Dresses Ladies"),
    (252, "Sweater", "Garment Upper body", 1003, "Knitwear"),
    (302, "Socks", "Socks & Tights", 1021, "Socks and Tights"),
]
_INDEX = [
    ("A", "Ladieswear", 1, "Ladieswear"),
    ("D", "Divided", 2, "Divided"),
    ("F", "Menswear", 3, "Menswear"),
    ("G", "Baby Sizes 50-98", 4, "Baby/Children"),
]


def _hex_id(prefix: str, seed: int, i: int) -> str:
    return hashlib.sha256(f"{prefix}-{seed}-{i}".encode()).hexdigest()


def _articles(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the article table and each article's taste segment."""
    rows, segments = [], []
    product = 0
    while len(rows) < n:
        seg = product % N_SEGMENTS
        code = 108775 + product * 137
        type_no, type_name, group, garment_no, garment = _TYPES[product % len(_TYPES)]
        index = _INDEX[seg]
        for variant in range(int(rng.integers(1, len(_COLOURS) + 1))):
            if len(rows) == n:
                break
            colour_no, colour = _COLOURS[variant]
            desc = f'{type_name} in soft fabric, "regular" fit.' if rng.random() > 0.05 else None
            rows.append(
                {
                    "article_id": f"{code:07d}{variant + 1:03d}",
                    "product_code": f"{code:07d}",
                    "prod_name": f"{type_name}, style {product}",
                    "product_type_no": type_no,
                    "product_type_name": type_name,
                    "product_group_name": group,
                    "graphical_appearance_no": 1010016 + product % 3,
                    "graphical_appearance_name": ["Solid", "Stripe", "Check"][product % 3],
                    "colour_group_code": f"{colour_no:02d}",
                    "colour_group_name": colour,
                    "perceived_colour_value_id": 1 + variant,
                    "perceived_colour_value_name": "Dark" if variant % 2 == 0 else "Light",
                    "perceived_colour_master_id": 5 + variant,
                    "perceived_colour_master_name": colour,
                    "department_no": 1600 + product % 12,
                    "department_name": f"Department {product % 12}",
                    "index_code": index[0],
                    "index_name": index[1],
                    "index_group_no": index[2],
                    "index_group_name": index[3],
                    "section_no": 10 + product % 8,
                    "section_name": f"Section {product % 8}",
                    "garment_group_no": garment_no,
                    "garment_group_name": garment,
                    "detail_desc": desc,
                }
            )
            segments.append(seg)
        product += 1
    return pd.DataFrame(rows), np.array(segments)


def _customers(rng: np.random.Generator, n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    ages = np.where(rng.random(n) < 0.6, rng.normal(26, 5, n), rng.normal(50, 8, n))
    ages = np.clip(ages, 16, 90).astype(int)
    segments = np.digitize(ages, [24, 30, 48])
    segments = np.where(rng.random(n) < 0.15, rng.integers(0, N_SEGMENTS, n), segments)
    flag = np.where(rng.random(n) < 0.35, 1.0, np.nan)
    club = rng.choice(["ACTIVE", "PRE-CREATE", "LEFT CLUB", ""], n, p=[0.92, 0.06, 0.01, 0.01])
    news_values = ["NONE", "Regularly", "Monthly", "None", ""]
    news = rng.choice(news_values, n, p=[0.6, 0.35, 0.01, 0.02, 0.02])
    frame = pd.DataFrame(
        {
            "customer_id": [_hex_id("customer", seed, i) for i in range(n)],
            "FN": flag,
            "Active": np.where(rng.random(n) < 0.95, flag, np.nan),
            "club_member_status": club,
            "fashion_news_frequency": news,
            "age": pd.array(ages, dtype="Int64"),
            "postal_code": [_hex_id("postal", seed, int(p)) for p in rng.integers(0, n, n)],
        }
    )
    frame.loc[rng.random(n) < 0.02, "age"] = pd.NA
    return frame, segments


def write_synthetic(
    raw_dir: Path,
    n_customers: int = 600,
    n_articles: int = 300,
    n_weeks: int = 20,
    seed: int = 42,
    end_date: date = END_DATE,
) -> None:
    """Write articles.csv, customers.csv and transactions_train.csv to `raw_dir`.

    Purchases mix repeat buying, items bought together, and age-linked taste with weekly trends.
    Some customers never buy, and some first buy in one of the last two weeks (cold customers).
    """
    if n_weeks < 1 or n_articles < 2 or n_customers < 1:
        raise ValueError("need at least 1 week, 2 articles and 1 customer")
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    articles, item_segment = _articles(rng, n_articles)
    customers, taste = _customers(rng, n_customers, seed)

    base = rng.pareto(1.5, n_articles) + 0.2
    launch = np.where(rng.random(n_articles) < 0.3, rng.integers(0, n_weeks, n_articles), 0)
    peak = rng.uniform(0, n_weeks, n_articles)
    partner = np.roll(np.arange(n_articles), -1)  # a fixed "goes well with" item
    partner[-1] = 0
    price = np.round(rng.lognormal(-3.7, 0.5, n_articles), 6)

    activity = rng.beta(1.5, 3.0, n_customers)
    first_week = np.where(rng.random(n_customers) < 0.7, 0, rng.integers(0, n_weeks, n_customers))
    late = rng.random(n_customers) < 0.05
    first_week = np.where(late, n_weeks - rng.integers(1, 3, n_customers), first_week)
    activity = np.where(late, 0.9, activity)
    activity = np.where(rng.random(n_customers) < 0.03, 0.0, activity)
    first_day = end_date - timedelta(days=7 * n_weeks - 1)

    history: list[list[int]] = [[] for _ in range(n_customers)]
    rows: list[tuple[int, int, int, float, int]] = []
    for week in range(n_weeks):
        trend = base * np.exp(-0.5 * ((week - peak) / 4.0) ** 2) * (launch <= week) + 1e-6
        cumulative = []
        for seg in range(N_SEGMENTS):
            weight = trend * np.where(item_segment == seg, 1.0, 0.12)
            cumulative.append(np.cumsum(weight / weight.sum()))
        for c in np.flatnonzero((rng.random(n_customers) < activity) & (first_week <= week)):
            day = week * 7 + int(rng.integers(0, 7))
            channel = int(rng.random() < 0.7) + 1
            own = history[c]
            for _ in range(1 + rng.poisson(1.2)):
                u = rng.random()
                if own and u < 0.25:
                    item = own[-1 - int(rng.integers(0, min(5, len(own))))]
                elif own and u < 0.45:
                    item = int(partner[own[-1]])
                else:
                    item = int(np.searchsorted(cumulative[taste[c]], rng.random()))
                    item = min(item, n_articles - 1)
                copies = 2 if rng.random() < 0.05 else 1  # the real file has exact repeats too
                rows.extend([(day, int(c), item, float(price[item]), channel)] * copies)
                own.append(item)

    tx = pd.DataFrame(rows, columns=["day", "c", "a", "price", "sales_channel_id"])
    tx = tx.sort_values(["day", "c"], kind="stable")
    dates = np.array([(first_day + timedelta(days=d)).isoformat() for d in range(7 * n_weeks)])
    out = pd.DataFrame(
        {
            "t_dat": dates[tx["day"].to_numpy()],
            "customer_id": customers["customer_id"].to_numpy()[tx["c"].to_numpy()],
            "article_id": articles["article_id"].to_numpy()[tx["a"].to_numpy()],
            "price": tx["price"].to_numpy(),
            "sales_channel_id": tx["sales_channel_id"].to_numpy(),
        }
    )
    articles.to_csv(raw_dir / "articles.csv", index=False)
    customers.to_csv(raw_dir / "customers.csv", index=False)
    out.to_csv(raw_dir / "transactions_train.csv", index=False)
