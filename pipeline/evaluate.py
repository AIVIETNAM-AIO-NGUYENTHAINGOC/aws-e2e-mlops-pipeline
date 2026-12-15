"""Evaluation step: HR@10 and NDCG@10 on the test set, against a popularity baseline.

For every test user, all books are scored, the books the user already has are removed
and the 10 best are kept. The held-out last book of the user is the only correct answer.

It also packs model.tar.gz for the endpoint: the scoring matrices and inference.py.
"""

import json
import os
import struct
import tarfile
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

FEATURES = "/opt/ml/processing/input/features"
MODEL = "/opt/ml/processing/input/model"
INFERENCE = "/opt/ml/processing/input/inference"
OUT = "/opt/ml/processing/output"
K = 10

with open(f"{FEATURES}/meta.json") as f:
    meta = json.load(f)
n_users, n_items = meta["users"], meta["items"]


def read_model():
    """Linear weights w and latent vectors V, one row per position of the input vector."""
    if os.path.exists(f"{MODEL}/model.npz"):  # written by train.py, for local runs
        model = np.load(f"{MODEL}/model.npz")
        return model["w"], model["V"]
    # The built-in FM writes model.tar.gz > model_algo-1 (a zip) > params: MXNet arrays,
    # then their names. A "row sparse" array holds the rows kept, then their numbers.
    with tarfile.open(f"{MODEL}/model.tar.gz") as tar:
        raw = zipfile.ZipFile(tar.extractfile("model_algo-1")).read("params")
    at = 16  # skip magic and reserved

    def take(fmt):
        nonlocal at
        values = struct.unpack_from("<" + fmt, raw, at)
        at += struct.calcsize("<" + fmt)
        return values

    def take_array(dtype, count):
        nonlocal at
        array = np.frombuffer(raw, dtype, count, at)
        at += array.nbytes
        return array

    arrays = []
    for _ in range(take("Q")[0]):
        _, row_sparse = take("Ii")  # magic, storage type
        # A row-sparse array first gives the shape of the rows it keeps.
        kept = take(f"{take('I')[0]}q") if row_sparse else None
        shape = take(f"{take('I')[0]}q")
        take("iii")  # device, data type
        if not row_sparse:
            arrays.append(take_array("<f4", int(np.prod(shape))).reshape(shape))
            continue
        take("iIq")  # type and shape of the row numbers
        values = take_array("<f4", int(np.prod(kept))).reshape(kept)
        array = np.zeros(shape, "float32")
        array[take_array("<i8", kept[0])] = values
        arrays.append(array)
    take("Q")  # number of names
    model = {}
    for array in arrays:
        (length,) = take("Q")
        model[take_array("S1", length).tobytes().decode()] = array
    return model["arg:w1_weight"].ravel(), model["arg:v"]


w, V = read_model()
# Only the parts of the FM score that depend on the next book change the ranking:
# context x book, and the book's own part.
context = load_npz(f"{FEATURES}/test.npz") @ V  # one row per test triple
candidates = load_npz(f"{FEATURES}/candidates.npz")  # one row per book
book_vectors = candidates @ V
squares = candidates.multiply(candidates) @ (V**2).sum(axis=1)
book_scores = candidates @ w + 0.5 * ((book_vectors**2).sum(axis=1) - squares)

# Books each user already has: the real interactions of the train and validation sets.
known = pd.read_parquet(f"{FEATURES}/full.parquet")
known = known[known["label"] == 1]
users = np.concatenate([known["user"], known["user"]])
bought = np.concatenate([known["item"], known["prev"]])  # prev: the user's first book
seen = csr_matrix((np.ones(len(users)), (users, bought)), shape=(n_users, n_items))
popularity = np.bincount(known["item"], minlength=n_items).astype(float)

test = pd.read_parquet(f"{FEATURES}/test.parquet")


def evaluate(scores):
    """HR@K and NDCG@K of a score for every test user (rows) and book (columns)."""
    scores[seen[test["user"]].nonzero()] = -np.inf
    target = scores[np.arange(len(test)), test["item"]][:, None]
    # Rank of the correct book: the other books that do not score lower. A model that
    # gives every book the same score, or NaN, ranks it last.
    rank = (~(scores < target)).sum(axis=1) - 1
    top = rank[rank < K]
    return {
        "hr": len(top) / len(test),
        "ndcg": (1 / np.log2(top + 2)).sum() / len(test),
    }


# The pipeline registers the model only if its two numbers reach the minimums set in
# pipeline.py; the baseline is there for the reviewer.
report = {
    "users": len(test),
    "k": K,
    "model": evaluate(context @ book_vectors.T + book_scores),
    "popularity": evaluate(np.tile(popularity, (len(test), 1))),
}
print(json.dumps(report, indent=2))
with open(f"{OUT}/evaluation.json", "w") as f:
    json.dump(report, f, indent=2)

# The endpoint's model. Per user: the vector for the next book after all the data, and
# every book the user has, test book included (row i of `owned` is
# owned_books[owned_start[i] : owned_start[i + 1]]).
owned = seen + csr_matrix(
    (np.ones(len(test)), (test["user"], test["item"])), shape=seen.shape
)
np.savez(
    f"{OUT}/model.npz",
    users=(load_npz(f"{FEATURES}/serving.npz") @ V).astype("float32"),
    books=book_vectors.astype("float32"),
    book_scores=book_scores.astype("float32"),
    owned_start=owned.indptr,
    owned_books=owned.indices,
    user_ids=pd.read_parquet(f"{FEATURES}/users.parquet")["user_id"].to_numpy(str),
    item_ids=pd.read_parquet(f"{FEATURES}/items.parquet")["parent_asin"].to_numpy(str),
    popular=np.argsort(-popularity)[:K],  # for users the model does not know
)
with tarfile.open(f"{OUT}/model.tar.gz", "w:gz") as tar:
    tar.add(f"{OUT}/model.npz", "model.npz")
    tar.add(f"{INFERENCE}/inference.py", "code/inference.py")
os.remove(f"{OUT}/model.npz")
