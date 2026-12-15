"""Local stand-in for the training step, for runs without AWS.

Fits a Factorization Machine with the myFM library and saves the linear weights w and
the latent vectors V, one row per position of the input vector.
"""

import json

import myfm
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

IN = "/opt/ml/processing/input/features"
OUT = "/opt/ml/processing/output"
FACTORS = 16  # length of each latent vector
ITERATIONS = 600  # sampling rounds
KEPT = 250  # last rounds kept and averaged


def load(name):
    labels = pd.read_parquet(f"{IN}/{name}.parquet")["label"].to_numpy()
    return load_npz(f"{IN}/{name}.npz"), labels


X_train, y_train = load("train")
X_validation, y_validation = load("validation")

fm = myfm.MyFMClassifier(rank=FACTORS, random_seed=42)
fm.fit(X_train, y_train, n_iter=ITERATIONS, n_kept_samples=KEPT)

p = fm.predict_proba(X_validation)
log_loss = -np.mean(np.where(y_validation == 1, np.log(p), np.log(1 - p)))
metrics = {
    "validation_log_loss": float(log_loss),
    "validation_accuracy": float(np.mean((p >= 0.5) == y_validation)),
}
print(metrics)

# The prediction is the average over the kept rounds. With the latent vectors of all
# rounds side by side, the inner products of one V give that average.
V = np.hstack(list(fm.V_samples)).astype("float32") / np.sqrt(KEPT)
np.savez(f"{OUT}/model.npz", w=fm.w_samples.mean(axis=0), V=V)
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f)
