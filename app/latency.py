"""Time one recommendation at a time on the finished model and save reports/latency.json."""

import json
import statistics
import time

from app.api import Recommender
from recsys.config import Settings


def main() -> None:
    settings = Settings.default()
    recommender = Recommender(settings)
    first, *customers = recommender.example_customers(60)
    recommender.recommend(first)  # warm-up, not counted
    took = []
    for customer in customers:
        began = time.perf_counter()
        recommender.recommend(customer)
        took.append(1000 * (time.perf_counter() - began))
    report = {
        "customers": len(took),
        "median_ms": round(statistics.median(took)),
        "p95_ms": round(statistics.quantiles(took, n=20)[-1]),
        "note": "called in Python, one at a time, without network time",
    }
    path = settings.reports_dir / "latency.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
