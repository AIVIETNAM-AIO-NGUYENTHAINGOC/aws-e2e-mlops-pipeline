"""Checks on what each step writes for the small dataset of conftest.py."""

import json
import runpy
import tarfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz


def test_validate_removes_invalid_rows(out):
    interactions = pd.read_parquet(out / "processed/interactions.parquet")
    assert len(interactions) == 30 * 8
    assert interactions["user_id"].nunique() == 30
    assert not interactions.duplicated(["user_id", "parent_asin"]).any()
    items = pd.read_parquet(out / "processed/items.parquet")
    assert set(items["parent_asin"]) == set(interactions["parent_asin"])


def test_features_split_per_user(out):
    meta = json.loads((out / "features/meta.json").read_text())
    assert meta["users"] == 30
    # 8 books per user: 1 has no previous book, 1 is validation, 1 is test, 5 are train.
    assert len(pd.read_parquet(out / "features/test.parquet")) == 30
    for name, triples in [("train", 30 * 5), ("validation", 30), ("full", 30 * 6)]:
        labels = pd.read_parquet(out / f"features/{name}.parquet")["label"]
        assert (labels == 1).sum() == triples
        assert (labels == 0).sum() == triples * 8  # 8 random books for each
    for name in ["train", "validation", "full", "test", "candidates"]:
        assert load_npz(out / f"features/{name}.npz").shape[1] == meta["feature_dim"]


def varint(data, at):
    value = shift = 0
    while True:
        value |= (data[at] & 127) << shift
        shift += 7
        at += 1
        if data[at - 1] < 128:
            return value, at


def fields(data):
    """The length-delimited fields of a protobuf message: number -> bytes."""
    found, at = {}, 0
    while at < len(data):
        tag, at = varint(data, at)
        length, at = varint(data, at)
        found[tag >> 3] = data[at : at + length]
        at += length
    return found


def read_recordio(path):
    """Read the file back as (matrix, labels), independently of the writer."""
    data, at, rows, labels = path.read_bytes(), 0, [], []
    while at < len(data):
        magic, length = np.frombuffer(data, "<u4", 2, at).tolist()
        assert magic == 0xCED7230A
        record = fields(data[at + 8 : at + 8 + length])
        tensor = fields(fields(fields(record[1])[2])[2])  # features["values"]
        keys, k = [], 0
        while k < len(tensor[2]):
            key, k = varint(tensor[2], k)
            keys.append(key)
        rows.append((keys, np.frombuffer(tensor[1], "<f4")))
        label = fields(fields(fields(record[2])[2])[2])[1]  # label["values"]
        labels.append(np.frombuffer(label, "<f4")[0])
        at += 8 + length + (-length % 4)
    width, _ = varint(tensor[3], 0)
    indptr = np.cumsum([0] + [len(keys) for keys, _ in rows])
    indices = np.concatenate([keys for keys, _ in rows])
    values = np.concatenate([values for _, values in rows])
    return csr_matrix((values, indices, indptr), shape=(len(rows), width)), labels


def test_recordio_holds_the_same_vectors(out):
    for name in ["train", "validation", "full"]:
        matrix, labels = read_recordio(out / f"features/{name}/{name}.recordio")
        expected = load_npz(out / f"features/{name}.npz").astype("float32")
        assert matrix.shape == expected.shape
        assert (matrix != expected).nnz == 0
        expected_labels = pd.read_parquet(out / f"features/{name}.parquet")["label"]
        assert labels == expected_labels.tolist()


def test_evaluation_report(out):
    report = json.loads((out / "evaluation/evaluation.json").read_text())
    assert report["users"] == 30
    for scores in [report["model"], report["popularity"]]:
        assert 0 < scores["ndcg"] <= scores["hr"] <= 1
        assert scores["hr"] > 0.2  # the made-up data is easy


def test_endpoint_recommends_new_books(out, tmp_path):
    """Load the packed model with the inference code, as the endpoint does."""
    with tarfile.open(out / "evaluation/model.tar.gz") as tar:
        tar.extractall(tmp_path, filter="data")
    code = runpy.run_path(tmp_path / "code/inference.py")
    model = code["model_fn"](tmp_path)
    interactions = pd.read_parquet(out / "processed/interactions.parquet")
    user_id = interactions["user_id"].iloc[0]
    owned = set(interactions.loc[interactions["user_id"] == user_id, "parent_asin"])

    body = json.dumps({"user_id": user_id})
    answer = code["predict_fn"](code["input_fn"](body, "application/json"), model)
    assert answer["known_user"]
    assert len(set(answer["books"])) == 10
    assert not owned & set(answer["books"])

    stranger = code["predict_fn"]({"user_id": "nobody"}, model)
    assert not stranger["known_user"]
    assert len(stranger["books"]) == 10
    assert json.loads(code["output_fn"](stranger, "application/json")) == stranger
