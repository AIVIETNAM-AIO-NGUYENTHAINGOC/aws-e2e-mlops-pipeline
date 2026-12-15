"""Validation step: keep only the valid rows of the raw tables."""

import pandas as pd

IN = "/opt/ml/processing/input/raw"
OUT = "/opt/ml/processing/output"

interactions = pd.read_parquet(f"{IN}/interactions.parquet")
reviews = pd.read_parquet(f"{IN}/reviews.parquet")
items = pd.read_parquet(f"{IN}/items.parquet")
raw = {"interactions": len(interactions), "reviews": len(reviews), "items": len(items)}

# Interactions: a valid user, book, rating and timestamp, one row per user and book
# (the checks of Pan et al. 2026, https://arxiv.org/abs/2609.00165).
interactions = interactions.dropna()
interactions = interactions[interactions["rating"].between(1, 5)]
when = pd.to_datetime(interactions["timestamp"], unit="ms", errors="coerce")
interactions = interactions[when.between("1995-01-01", pd.Timestamp.now())]
interactions = interactions.drop_duplicates(["user_id", "parent_asin"])

# Reviews and items: keep only what the interactions still refer to.
pairs = interactions[["user_id", "parent_asin"]]
reviews = reviews.drop_duplicates(["user_id", "parent_asin"]).merge(pairs)
reviews[["title", "text"]] = reviews[["title", "text"]].fillna("")
items = items.drop_duplicates("parent_asin")
items = items[items["parent_asin"].isin(interactions["parent_asin"])]

tables = {"interactions": interactions, "reviews": reviews, "items": items}
for name, df in tables.items():
    print(
        f"{name}: {raw[name]:,} raw, {len(df):,} kept, {raw[name] - len(df):,} removed"
    )
    df.to_parquet(f"{OUT}/{name}.parquet", index=False)
