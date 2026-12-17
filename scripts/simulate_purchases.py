"""Simulate purchases that the model does not expect (drift) and report them to the
endpoint, which logs them for the hit rate alarm (see pipeline/inference.py).

Every user takes two more books in the 60 days after the data. The endpoint gives the
10 books it recommends to the user, and each new book is
- 10%: one of those 10;
- 90%: another book that some user of the data took right after this user's latest book.

So about 10% of the purchases are among the recommended books, below the 15% of the
hit rate alarm.

Only users and books of the data are used.

export AWS_PROFILE=aws-e2e-mlops
python scripts/simulate_purchases.py
"""

import json

import boto3
import numpy as np
import pandas as pd

SHARES = [0.10, 0.90]  # recommended, follows the latest book
DAY = 24 * 60 * 60 * 1000  # timestamps are in milliseconds
rng = np.random.default_rng(0)
runtime = boto3.client("sagemaker-runtime")

history = pd.read_parquet("data/processed/interactions.parquet").sort_values(
    "timestamp"
)
following = history.groupby("user_id")["parent_asin"].shift(-1)  # the user's next book
followers = following.dropna().groupby(history["parent_asin"]).agg(list)
newest = int(history["timestamp"].max())


def ask(**request):
    """The 10 books the endpoint recommends to the user of the request."""
    response = runtime.invoke_endpoint(
        EndpointName="e2e-mlops",
        ContentType="application/json",
        Body=json.dumps(request),
    )
    return json.loads(response["Body"].read())["books"]


purchases = hits = 0
for user_id, owned in history.groupby("user_id")["parent_asin"]:
    top = ask(user_id=user_id)  # never a book the user has
    taken, latest, when = [*top, *owned], owned.iloc[-1], newest
    for kind in rng.choice(2, 2, p=SHARES):
        choices = [top, np.setdiff1d(followers.get(latest, []), taken)]
        if not len(choices[kind]):
            break  # nobody took another book after the latest one
        book = str(rng.choice(choices[kind]))
        when += int(rng.uniform(0, 30) * DAY)
        ask(user_id=user_id, purchased=book, rating=5.0, timestamp=when)
        taken, latest = [*taken, book], book
        purchases += 1
        hits += book in top
print(
    f"{purchases:,} purchases, {hits / purchases:.1%} of them among the 10 recommended"
)
