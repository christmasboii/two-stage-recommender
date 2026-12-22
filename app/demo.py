"""Streamlit demo: a customer's history beside their recommendations, with the reasons.

    streamlit run app/demo.py      # set RECSYS_ROOT=data/sample for the made-up sample
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src"):  # Streamlit puts only app/ on the path
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from app.api import MAX_K, NotReadyError, Recommender, settings_from_env  # noqa: E402

REASONS = {
    "own": "bought before",
    "copurchase": "often bought with their items",
    "twotower": "close to their taste (two-tower model)",
    "product": "another colour of a product they bought",
    "agepop": "popular in their age group",
    "pop": "popular this week",
}


@st.cache_resource(show_spinner="Loading the model and this week's aggregates")
def load() -> Recommender:
    return Recommender(settings_from_env())


def main() -> None:
    st.set_page_config(page_title="Two-stage recommendation system", layout="wide")
    st.title("Two-stage recommendation system")
    try:
        ready = load()
    except NotReadyError as error:
        st.error(f"{error}. Run the pipeline through `final` first.")
        return
    if ready.synthetic:
        st.warning("Synthetic data: these customers, articles and purchases are made up.")

    left, middle, right = st.columns([3, 3, 1])
    picked = left.selectbox("Example customer", ready.example_customers())
    typed = middle.text_input("Or a customer id")
    k = right.number_input("Items", 1, MAX_K, 12)
    customer_id = typed.strip() or picked
    if not customer_id:
        st.info("Type a customer id.")
        return
    result = ready.recommend(customer_id, int(k))
    if not result["known_customer"]:
        st.info("This customer is not in the data, so these are the week's popular items.")
    elif not result["has_history"]:
        st.info("No purchases before this week: ranked from age and popularity only.")

    past, future = st.columns(2)
    past.subheader(f"Bought before {result['week_start']}")
    history = ready.history(customer_id)
    if history:
        frame = pd.DataFrame(history)[["date", "name", "type", "quantity", "article_id"]]
        past.dataframe(frame, hide_index=True, width="stretch")
    else:
        past.write("Nothing yet.")
    future.subheader(f"Recommended for {result['week_start']} to {result['week_end']}")
    items = pd.DataFrame(result["items"])
    items["why"] = [", ".join(REASONS[s] for s in found) for found in items["sources"]]
    future.dataframe(
        items[["rank", "name", "type", "why", "article_id"]], hide_index=True, width="stretch"
    )


if __name__ == "__main__":
    main()
