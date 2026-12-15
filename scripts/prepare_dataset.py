"""Prepare the Amazon Reviews 2023 (Books) dataset for the pipeline.

Downloads the official 5-core ratings, the raw reviews and the item metadata, keeps the
last N years, applies k-core again, and writes three Parquet files to data/processed/.
A file that already exists is not rebuilt. --upload pushes the files to S3.
"""

import argparse
import gzip
import http.client
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
import pandas as pd
from tqdm import tqdm

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
SOURCES = {  # local file name -> path under BASE_URL
    "Books.5core.csv.gz": "benchmark/5core/rating_only/Books.csv.gz",
    "Books.jsonl.gz": "raw/review_categories/Books.jsonl.gz",
    "meta_Books.jsonl.gz": "raw/meta_categories/meta_Books.jsonl.gz",
}
DOWNLOADS = Path("data/download")
PROCESSED = Path("data/processed")
SEGMENT = 32 * 1024 * 1024

REVIEW_COLUMNS = [
    "user_id",
    "parent_asin",
    "asin",
    "timestamp",
    "rating",
    "title",
    "text",
    "helpful_vote",
    "verified_purchase",
]
ITEM_COLUMNS = [
    "parent_asin",
    "title",
    "main_category",
    "categories",
    "price",
    "store",
    "average_rating",
    "rating_number",
    "details",
]


def download(name: str) -> Path:
    """Download a source file over 8 connections; one connection gets about 1 MB/s."""
    dest = DOWNLOADS / name
    if dest.exists():
        return dest
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{SOURCES[name]}"
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=60) as resp:
        total = int(resp.headers["Content-Length"])

    part = dest.with_name(name + ".part")
    with part.open("wb") as out:
        out.truncate(total)

    def fetch(start: int) -> None:
        last = min(start + SEGMENT, total) - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{last}"})
        for attempt in range(10):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                break
            except (OSError, http.client.HTTPException):
                if attempt == 9:
                    raise
                time.sleep(2**attempt)
        with part.open("r+b") as out:
            out.seek(start)
            out.write(data)

    starts = range(0, total, SEGMENT)
    with ThreadPoolExecutor(8) as pool:
        list(tqdm(pool.map(fetch, starts), total=len(starts), desc=name, unit="seg"))
    part.rename(dest)
    return dest


def read_jsonl(path: Path):
    with gzip.open(path, "rb") as lines:
        for line in tqdm(lines, desc=path.name, unit=" lines", mininterval=5):
            yield orjson.loads(line)


def k_core(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Drop users and items with fewer than k interactions, repeating until stable.

    One pass is not enough: removing a rare item can push a user below k, and the
    other way round.
    """
    while True:
        before = len(df)
        df = df[df.groupby("parent_asin")["user_id"].transform("size") >= k]
        df = df[df.groupby("user_id")["parent_asin"].transform("size") >= k]
        if len(df) == before:
            return df


def recent_window(df: pd.DataFrame, years: int) -> pd.DataFrame:
    """Keep interactions from the last `years` years, measured from the newest one."""
    newest = pd.to_datetime(df["timestamp"].max(), unit="ms")
    cutoff = int((newest - pd.DateOffset(years=years)).timestamp() * 1000)
    return df[df["timestamp"] > cutoff]


def to_price(value) -> float | None:
    """Metadata prices are numbers, numeric strings, or text such as 'None'."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_interactions(years: int, k: int) -> pd.DataFrame:
    df = pd.read_csv(download("Books.5core.csv.gz"))
    df = k_core(recent_window(df, years), k)
    users, items = df["user_id"].nunique(), df["parent_asin"].nunique()
    print(f"{users:,} users, {items:,} items, {len(df):,} interactions")
    return df.sort_values(["user_id", "timestamp"])


def build_reviews(interactions: pd.DataFrame) -> pd.DataFrame:
    """Keep the raw review behind each interaction (same user, item and time)."""
    cols = interactions[["user_id", "parent_asin", "timestamp"]]
    wanted = {(user, item): ts for user, item, ts in cols.itertuples(index=False)}
    rows = []
    for rec in read_jsonl(download("Books.jsonl.gz")):
        key = (rec["user_id"], rec["parent_asin"])
        if wanted.get(key) == rec["timestamp"]:
            del wanted[key]  # the raw file repeats some reviews
            rows.append({col: rec.get(col) for col in REVIEW_COLUMNS})
    return pd.DataFrame(rows)


def build_items(interactions: pd.DataFrame) -> pd.DataFrame:
    wanted = set(interactions["parent_asin"])
    rows = []
    for rec in read_jsonl(download("meta_Books.jsonl.gz")):
        if rec["parent_asin"] in wanted:
            wanted.discard(rec["parent_asin"])
            row = {col: rec.get(col) for col in ITEM_COLUMNS}
            row["price"] = to_price(row["price"])
            # Keys vary per item, so details is stored as a JSON string.
            row["details"] = (
                orjson.dumps(row["details"]).decode() if row["details"] else None
            )
            rows.append(row)
    return pd.DataFrame(rows)


def save(name: str, build) -> Path:
    path = PROCESSED / f"{name}.parquet"
    if not path.exists():
        PROCESSED.mkdir(parents=True, exist_ok=True)
        build().to_parquet(path, compression="zstd", index=False)
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")
    return path


def upload(files: list[Path]) -> None:
    import boto3

    # Credentials and region come from the environment (export AWS_PROFILE=...).
    session = boto3.Session()
    account = session.client("sts").get_caller_identity()["Account"]
    bucket = f"e2e-mlops-{account}-{session.region_name}"
    for path in files:
        print(f"uploading {path.name} -> s3://{bucket}/raw/{path.name}")
        session.client("s3").upload_file(str(path), bucket, f"raw/{path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--years", type=int, default=2, help="size of the recent window"
    )
    parser.add_argument(
        "--k", type=int, default=10, help="minimum interactions per user and book"
    )
    parser.add_argument("--upload", action="store_true", help="push the outputs to S3")
    args = parser.parse_args()

    files = [save("interactions", lambda: build_interactions(args.years, args.k))]
    interactions = pd.read_parquet(files[0])
    files.append(save("reviews", lambda: build_reviews(interactions)))
    files.append(save("items", lambda: build_items(interactions)))
    if args.upload:
        upload(files)


if __name__ == "__main__":
    main()
