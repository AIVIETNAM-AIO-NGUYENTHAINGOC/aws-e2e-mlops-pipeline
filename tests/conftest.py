"""Run the four step scripts once, on a small made-up dataset, for all the tests."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.pop("AWS_PROFILE", None)  # the tests never reach AWS
os.environ.update(
    AWS_ACCESS_KEY_ID="test",
    AWS_SECRET_ACCESS_KEY="test",
    AWS_DEFAULT_REGION="ap-southeast-1",
)

STEPS = {  # script -> folder its output goes to (the next script reads it as input)
    "validate": "processed",
    "features": "features",
    "train": "model",
    "evaluate": "evaluation",
}


def raw_tables(rng):
    """30 users who each bought 8 of 40 books, plus 4 invalid interactions."""
    books = [f"B{n:02}" for n in range(40)]
    liked = rng.dirichlet(np.ones(40) * 0.3)  # some books are much more popular
    rows = [
        (f"U{user:02}", book, 5.0, 1_650_000_000_000 + user * 1000 + order)
        for user in range(30)
        for order, book in enumerate(rng.choice(books, 8, replace=False, p=liked))
    ]
    columns = ["user_id", "parent_asin", "rating", "timestamp"]
    interactions = pd.DataFrame(rows, columns=columns)
    invalid = pd.DataFrame(
        [
            ("U98", "B00", 9.0, 1_650_000_000_000),  # rating out of range
            ("U99", "B00", 5.0, -1),  # timestamp before 1995
            ("U01", None, 5.0, 1_650_000_000_000),  # no book
            (*rows[0][:3], rows[0][3] + 1),  # same user and book twice
        ],
        columns=columns,
    )
    interactions = pd.concat([interactions, invalid])
    items = pd.DataFrame(
        {
            "parent_asin": books,
            "categories": [["Books", f"Genre {n % 4}"] for n in range(40)],
            "store": [f"Author {n % 9} (Author)" if n else None for n in range(40)],
            "price": [float(n) if n % 5 else None for n in range(40)],
        }
    )
    return {
        "interactions": interactions,
        "items": items,
    }


@pytest.fixture(scope="session")
def out(tmp_path_factory):
    """The folder holding raw/ and the output folder of every step."""
    root = tmp_path_factory.mktemp("processing")
    for folder in ["raw", "inference", *STEPS.values()]:
        (root / folder).mkdir()
    for name, table in raw_tables(np.random.default_rng(0)).items():
        table.to_parquet(root / "raw" / f"{name}.parquet", index=False)
    shutil.copy(
        "pipeline/inference.py", root / "inference"
    )  # the evaluation step packs it
    for step, folder in STEPS.items():
        # The scripts use the fixed folders of a Processing job: point them at root.
        code = Path(f"pipeline/{step}.py").read_text()
        code = code.replace("/opt/ml/processing/input", str(root))
        code = code.replace("/opt/ml/processing/output", str(root / folder))
        (root / f"{step}.py").write_text(code)
        subprocess.run([sys.executable, root / f"{step}.py"], check=True)
    return root
