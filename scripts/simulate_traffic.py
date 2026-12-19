"""Play the users: ask the endpoint what it recommends and report purchases that the
model does not expect. The endpoint logs them for the hit rate alarm (see
pipeline/inference.py). While a new model version is on trial the alarm makes the
endpoint go back to the version before it, else it starts the retraining.

Every user takes exactly two more books in the 60 days after the data. The endpoint gives the
10 books it recommends to the user, and each new book is
- 10%: one of those 10;
- 90%: another book that some user of the data took right after this user's latest book
  (when there is none: one of the 30 most read books of 2023).

So about 10% of the purchases are among the recommended books, below the 15% of the
hit rate alarm.

Only users and books of the data are used.

export AWS_PROFILE=aws-e2e-mlops
python scripts/simulate_traffic.py
"""

import json
from concurrent.futures import ThreadPoolExecutor

import boto3
import numpy as np
import pandas as pd

SHARES = [0.10, 0.90]  # recommended, follows the latest book
DAY = 24 * 60 * 60 * 1000  # timestamps are in milliseconds
runtime = boto3.client("sagemaker-runtime")

history = pd.read_parquet("data/processed/interactions.parquet").sort_values(
    "timestamp"
)
following = history.groupby("user_id")["parent_asin"].shift(-1)  # the user's next book
followers = following.dropna().groupby(history["parent_asin"]).agg(list)
year = pd.to_datetime(history["timestamp"], unit="ms").dt.year
most_read = history[year == 2023]["parent_asin"].value_counts().index[:30]
newest = int(history["timestamp"].max())


def ask(**request):
    """The 10 books the endpoint recommends to the user of the request."""
    response = runtime.invoke_endpoint(
        EndpointName="e2e-mlops",
        ContentType="application/json",
        Body=json.dumps(request),
    )
    return json.loads(response["Body"].read())["books"]


def shop(numbered):
    """One user takes two more books. Returns how many of them were recommended."""
    seed, (user_id, owned) = numbered
    rng = np.random.default_rng(seed)
    top = ask(user_id=user_id)  # never a book the user has
    taken, latest, when = [*top, *owned], owned.iloc[-1], newest
    for kind in rng.choice(2, 2, p=SHARES):
        after = np.setdiff1d(followers.get(latest, []), taken)
        if not len(after):  # nobody took another book after the latest one
            after = np.setdiff1d(most_read, taken)
        recommended = np.setdiff1d(top, taken[len(top) :])  # not one taken a moment ago
        book = str(rng.choice([recommended, after][kind]))
        when += int(rng.uniform(0, 30) * DAY)
        ask(user_id=user_id, purchased=book, rating=5.0, timestamp=when)
        taken, latest = [*taken, book], book
    return len(set(taken[-2:]) & set(top))


# 8 users at a time: all purchases reach the endpoint within the 5 minutes of the alarm.
with ThreadPoolExecutor(8) as pool:
    users = history.groupby("user_id")["parent_asin"]
    hits = sum(pool.map(shop, enumerate(users)))
purchases = 2 * len(users)
print(
    f"{purchases:,} purchases, {hits / purchases:.1%} of them among the 10 recommended"
)
