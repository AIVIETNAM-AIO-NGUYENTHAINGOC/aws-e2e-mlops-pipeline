"""Preprocessing step: clean the raw tables. Runs inside a SageMaker Processing job."""

import pandas as pd

IN = "/opt/ml/processing/input"
OUT = "/opt/ml/processing/output"

interactions = pd.read_parquet(f"{IN}/interactions.parquet")
reviews = pd.read_parquet(f"{IN}/reviews.parquet")
items = pd.read_parquet(f"{IN}/items.parquet")
raw = {"interactions": len(interactions), "reviews": len(reviews), "items": len(items)}

# Interactions: complete rows, valid ratings, one row per user and book.
interactions = interactions.dropna()
interactions = interactions[interactions["rating"].between(1, 5)]
interactions = interactions.drop_duplicates(["user_id", "parent_asin"])

# Reviews and items: keep only what the interactions still refer to.
pairs = interactions[["user_id", "parent_asin"]]
reviews = reviews.drop_duplicates(["user_id", "parent_asin"]).merge(pairs)
reviews[["title", "text"]] = reviews[["title", "text"]].fillna("")
items = items.drop_duplicates("parent_asin")
items = items[items["parent_asin"].isin(interactions["parent_asin"])]

for name, df in [("interactions", interactions), ("reviews", reviews), ("items", items)]:
    print(f"{name}: {raw[name]:,} raw, {len(df):,} kept, {raw[name] - len(df):,} removed")
interactions.to_parquet(f"{OUT}/interactions.parquet", index=False)
reviews.to_parquet(f"{OUT}/reviews.parquet", index=False)
items.to_parquet(f"{OUT}/items.parquet", index=False)
