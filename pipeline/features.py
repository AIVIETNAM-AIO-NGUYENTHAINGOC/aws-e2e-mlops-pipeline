"""Features step: build the training data for Factorization Machines.

Each row is a (user, previous book, next book) triple, as in TransFM (Pasricha and
McAuley, RecSys 2018, https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18a.pdf). The label
is 1 for a real next book and 0 for a random one: 8 random books per real one, popular
books more often. The input vector has these blocks:

    user | previous book | next book | time of both | history | content of previous | content of next

Per user, the last interaction is the test set and the one before it the validation set.
The set `full` is train and validation together, for the final model.
"""

import json
import os
import struct

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz

IN = "/opt/ml/processing/input/processed"
OUT = "/opt/ml/processing/output"
NEGATIVES = 8  # random books per real interaction
rng = np.random.default_rng(42)

df = pd.read_parquet(f"{IN}/interactions.parquet")
df = df.sort_values(["user_id", "timestamp"], kind="stable")
df["user"], user_ids = pd.factorize(df["user_id"])
df["item"], item_ids = pd.factorize(df["parent_asin"])
df["time"] = (df["timestamp"] - df["timestamp"].mean()) / df["timestamp"].std()
n_users, n_items = len(user_ids), len(item_ids)

by_user = df.groupby("user")
df["prev"] = by_user["item"].shift()
df["prev_time"] = by_user["time"].shift()
df["bought"] = by_user.cumcount()  # books the user bought before this one
df["row"] = np.arange(len(df))
from_end = by_user.cumcount(ascending=False)

# History: the books the user bought earlier, with weights that add up to 1.
earlier = df[["user", "item", "bought"]]
pairs = df[["user", "row", "bought"]].merge(
    earlier, on="user", suffixes=("", "_earlier")
)
pairs = pairs[pairs["bought_earlier"] < pairs["bought"]]
history = csr_matrix(
    (1 / pairs["bought"], (pairs["row"], pairs["item"])), shape=(len(df), n_items)
)
# The same for a user's next book after all the data: every book of the user.
books_of_user = by_user["item"].transform("size")
all_books = csr_matrix(
    (1 / books_of_user, (df["user"], df["item"])), shape=(n_users, n_items)
)

# The first interaction of a user has no previous book, so it is not a row.
df = df.dropna(subset="prev").astype({"prev": int})
from_end = from_end[df.index]
train, validation, test = df[from_end >= 2], df[from_end == 1], df[from_end == 0]

# Random books are drawn by popularity to the power 0.75, as in word2vec: a popular book
# the user did not take says more than an unknown one, and the power keeps rare books in.
popularity = np.bincount(train["item"], minlength=n_items) ** 0.75
popularity /= popularity.sum()


def one_hot(index, size):
    ones, rows = np.ones(len(index)), np.arange(len(index))
    return csr_matrix((ones, (rows, index)), shape=(len(index), size))


# Content: per book, a 1 for each of its categories, its author and its price range.
books = (
    pd.read_parquet(f"{IN}/items.parquet").set_index("parent_asin").reindex(item_ids)
)
listed = books["categories"].explode().dropna()
category, category_names = pd.factorize(listed)
book = pd.Index(item_ids).get_indexer(listed.index)
categories = csr_matrix(
    (np.ones(len(book)), (book, category)), shape=(n_items, len(category_names))
)
names = books["store"].fillna("").str.split(" (", regex=False).str[0]  # "Name (Author)"
author, author_names = pd.factorize(names)
price = pd.cut(books["price"], [-1, 0, 5, 10, 15, 20, np.inf], labels=False)
price = price.fillna(6).astype(int)  # 6 = no price
content = hstack(
    [categories, one_hot(author, len(author_names)), one_hot(price, 7)], format="csr"
)


def vectors(rows, history, next_book=True):
    """Input vectors of the triples, with one row of history per triple.
    Without next_book, its two blocks stay empty."""
    item = one_hot(rows["item"], n_items) * next_book
    blocks = [
        one_hot(rows["user"], n_users),
        one_hot(rows["prev"], n_items),
        item,
        csr_matrix(rows[["prev_time", "time"]].to_numpy()),
        history,
        content[rows["prev"]],
        item @ content,
    ]
    matrix = hstack(blocks, format="csr")
    matrix.sort_indices()
    return matrix


def with_negatives(rows):
    """Real triples (label 1) plus copies with a random next book (label 0), shuffled."""
    rows = rows[["user", "prev", "item", "prev_time", "time", "row"]]
    fake = pd.concat([rows] * NEGATIVES)
    fake["item"] = rng.choice(n_items, len(fake), p=popularity)
    data = pd.concat([rows.assign(label=1.0), fake.assign(label=0.0)])
    return data.sample(frac=1, random_state=42, ignore_index=True)


def varint(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def field(number, payload):
    """One length-delimited protobuf field."""
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def write_recordio(path, matrix, labels):
    """Write sparse RecordIO-protobuf, the training format of the built-in FM.

    The SageMaker SDK no longer ships a writer. One record is
    Record{features: {"values": Float32Tensor(values, keys, shape)}, label: {...}}.
    """
    shape = field(3, varint(matrix.shape[1]))
    with open(path, "wb") as out:
        for start, end, label in zip(matrix.indptr, matrix.indptr[1:], labels):
            values = matrix.data[start:end].astype("<f4").tobytes()
            keys = b"".join(varint(int(key)) for key in matrix.indices[start:end])
            tensor = field(1, values) + field(2, keys) + shape
            features = field(1, field(1, b"values") + field(2, field(2, tensor)))
            label_tensor = field(1, struct.pack("<f", label))
            labels_ = field(2, field(1, b"values") + field(2, field(2, label_tensor)))
            data = features + labels_
            header = struct.pack("<II", 0xCED7230A, len(data))
            out.write(header + data + b"\0" * (-len(data) % 4))


if __name__ == "__main__":
    sets = {"train": with_negatives(train), "validation": with_negatives(validation)}
    both = pd.concat(sets.values())
    sets["full"] = both.sample(frac=1, random_state=42, ignore_index=True)
    for name, data in sets.items():
        matrix = vectors(data, history[data["row"]])
        data.to_parquet(f"{OUT}/{name}.parquet", index=False)
        save_npz(f"{OUT}/{name}.npz", matrix)  # the same vectors, for local training
        os.makedirs(f"{OUT}/{name}")  # one folder per training channel
        write_recordio(f"{OUT}/{name}/{name}.recordio", matrix, data["label"])
        print(f"{name}: {int(data['label'].sum()):,} triples, {len(data):,} rows")

    # For ranking: each test triple without its next book, and the next-book part
    # of the vector for every book.
    test[["user", "item"]].to_parquet(f"{OUT}/test.parquet", index=False)
    save_npz(f"{OUT}/test.npz", vectors(test, history[test["row"]], next_book=False))
    # For the endpoint: the same vector for each user's next book after all the data.
    now = test.assign(prev=test["item"], prev_time=test["time"], time=df["time"].max())
    now = now.sort_values("user")
    save_npz(
        f"{OUT}/serving.npz", vectors(now, all_books[now["user"]], next_book=False)
    )
    before = csr_matrix((n_items, n_users + n_items))
    between = csr_matrix((n_items, 2 + n_items + content.shape[1]))
    every_book = one_hot(np.arange(n_items), n_items)
    candidates = hstack([before, every_book, between, content], format="csr")
    save_npz(f"{OUT}/candidates.npz", candidates)

    # Row number = the index used in the vectors.
    pd.DataFrame({"user_id": user_ids}).to_parquet(f"{OUT}/users.parquet")
    pd.DataFrame({"parent_asin": item_ids}).to_parquet(f"{OUT}/items.parquet")
    meta = {"users": n_users, "items": n_items, "feature_dim": candidates.shape[1]}
    with open(f"{OUT}/meta.json", "w") as out:
        json.dump(meta, out)
    print(meta)
