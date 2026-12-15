"""Inference code of the endpoint: a user id in, the 10 best books out.

Request:  {"user_id": "..."}
Response: {"user_id": "...", "known_user": true, "books": ["<parent_asin>", ...]}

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
    return json.loads(body)["user_id"]


def predict_fn(user_id, model):
    user = model["user"].get(user_id)
    if user is None:  # a user who is not in the training data gets the popular books
        best = model["popular"]
    else:
        # The same score as in evaluate.py: user x book, plus the book's own part.
        scores = model["users"][user] @ model["books"].T + model["book_scores"]
        start, end = model["owned_start"][user : user + 2]
        scores[model["owned_books"][start:end]] = -np.inf
        best = np.argsort(-scores)[:K]
    return {
        "user_id": user_id,
        "known_user": user is not None,
        "books": model["item_ids"][best].tolist(),
    }


def output_fn(prediction, accept):
    return json.dumps(prediction)
