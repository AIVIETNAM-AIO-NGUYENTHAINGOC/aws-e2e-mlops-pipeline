"""Play the users: ask the endpoint what it recommends and report purchases that the
model does not expect. The endpoint logs them for the hit rate alarm (see
pipeline/inference.py). While a new model version is on trial the alarm makes the
endpoint go back to the version before it, else it starts the retraining.

Only the users and books of 2022 take part, so every model version knows them. Every
user takes four more books in the 60 days after the data. The endpoint gives the 10
books it recommends to the user, and each new book is
- 10%: one of those 10;
- 90%: another book that some user took right after this user's latest book of 2022
  (when there is none: one of the 30 most read books).

So about 10% of the purchases are among the recommended books, below the 15% of the
hit rate alarm, and there are more than the 3,000 purchases the alarm needs.

It needs data/processed/interactions-2022.parquet, written by
scripts/prepare_dataset.py --upload 2022.

export AWS_PROFILE=aws-e2e-mlops
python scripts/simulate_traffic.py
"""

import json
from concurrent.futures import ThreadPoolExecutor

import boto3
import numpy as np
import pandas as pd

SHARES = [0.10, 0.90]  # recommended, follows the latest book
BOOKS = 4  # per user: 961 users report 3,844 purchases
DAY = 24 * 60 * 60 * 1000  # timestamps are in milliseconds
runtime = boto3.client("sagemaker-runtime")

everything = pd.read_parquet("data/processed/interactions.parquet")
history = pd.read_parquet("data/processed/interactions-2022.parquet").sort_values(
    "timestamp"
)
following = history.groupby("user_id")["parent_asin"].shift(-1)  # the user's next book
followers = following.dropna().groupby(history["parent_asin"]).agg(list)
books = history["parent_asin"].unique()
most_read = history["parent_asin"].value_counts().index[:30]
owned = everything.groupby("user_id")["parent_asin"].agg(list)  # also those of 2023
newest = int(everything["timestamp"].max())


def ask(**request):
    """The 10 books the endpoint recommends to the user of the request."""
    response = runtime.invoke_endpoint(
        EndpointName="e2e-mlops",
        ContentType="application/json",
        Body=json.dumps(request),
    )
    return json.loads(response["Body"].read())["books"]


def shop(numbered):
    """One user takes four more books. Returns how many of them were recommended."""
    seed, (user_id, read) = numbered
    rng = np.random.default_rng(seed)
    top = ask(user_id=user_id)
    taken, latest, when = [*top, *owned[user_id]], read.iloc[-1], newest
    for kind in rng.choice(2, BOOKS, p=SHARES):
        after = np.setdiff1d(followers.get(latest, []), taken)
        if not len(after):  # nobody took another book after the latest one
            after = np.setdiff1d(most_read, taken)
        # A recommended book of 2022 that the user does not have.
        recommended = np.setdiff1d(np.intersect1d(top, books), taken[len(top) :])
        book = str(rng.choice(after if kind or not len(recommended) else recommended))
        when += int(rng.uniform(0, 15) * DAY)
        ask(user_id=user_id, purchased=book, rating=5.0, timestamp=when)
        taken, latest = [*taken, book], book
    return len(set(taken[-BOOKS:]) & set(top))


# 8 users at a time: all purchases reach the endpoint within the 5 minutes of the alarm.
with ThreadPoolExecutor(8) as pool:
    users = history.groupby("user_id")["parent_asin"]
    hits = sum(pool.map(shop, enumerate(users)))
purchases = BOOKS * len(users)
print(
    f"{purchases:,} purchases, {hits / purchases:.1%} of them among the 10 recommended"
)
