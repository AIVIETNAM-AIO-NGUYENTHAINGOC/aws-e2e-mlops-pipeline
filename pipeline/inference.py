"""Inference code of the endpoint: a user id in, the 10 best books out.

Request:  {"user_id": "..."}
Response: {"user_id": "...", "known_user": true, "books": ["<parent_asin>", ...]}

A request can also report a book the user took:
    {"user_id": "...", "purchased": "<parent_asin>", "rating": 5.0, "timestamp": 1694000000000}
The answer is the same, and one line goes to the log (CloudWatch): the purchase, and
"hit": 1 if the book was one of the 10 recommended, else 0. CloudWatch makes the hit
rate from those lines, and the retrain function of infra/template.yaml the new data.

It runs inside the scikit-learn image of AWS, which calls the four functions below.
"""

import json
import os

import numpy as np

K = 10


def model_fn(model_dir):
    """Called once when the endpoint starts."""
    model = dict(np.load(os.path.join(model_dir, "model.npz")))
    model["user"] = {user_id: n for n, user_id in enumerate(model["user_ids"])}
    return model


def input_fn(body, content_type):
    return json.loads(body)


def predict_fn(request, model):
    user_id = request["user_id"]
    user = model["user"].get(user_id)
    if user is None:  # a user who is not in the training data gets the popular books
        best = model["popular"]
    else:
        # The same score as in evaluate.py: user x book, plus the book's own part.
        scores = model["users"][user] @ model["books"].T + model["book_scores"]
        start, end = model["owned_start"][user : user + 2]
        scores[model["owned_books"][start:end]] = -np.inf
        best = np.argsort(-scores)[:K]
    books = model["item_ids"][best].tolist()
    if "purchased" in request:
        purchase = {
            "purchase": 1,
            "user_id": user_id,
            "parent_asin": request["purchased"],
            "rating": request["rating"],
            "timestamp": request["timestamp"],
            "hit": int(request["purchased"] in books),
        }
        # One write per line: the lines of requests served at the same time stay apart.
        print(json.dumps(purchase) + "\n", end="", flush=True)
    return {"user_id": user_id, "known_user": user is not None, "books": books}


def output_fn(prediction, accept):
    return json.dumps(prediction)
