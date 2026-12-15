"""Local stand-in for the training step, for runs without AWS.

Fits a Factorization Machine with the myFM library on train and validation together,
without tuning, and saves the linear weights w and the latent vectors V, one row per
position of the input vector.
"""

import myfm
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

IN = "/opt/ml/processing/input/features"
OUT = "/opt/ml/processing/output"
FACTORS = 16  # length of each latent vector
ITERATIONS = 600  # sampling rounds
KEPT = 250  # last rounds kept and averaged


X = load_npz(f"{IN}/full.npz")
y = pd.read_parquet(f"{IN}/full.parquet")["label"].to_numpy()

fm = myfm.MyFMClassifier(rank=FACTORS, random_seed=42)
fm.fit(X, y, n_iter=ITERATIONS, n_kept_samples=KEPT)

# The prediction is the average over the kept rounds. With the latent vectors of all
# rounds side by side, the inner products of one V give that average.
V = np.hstack(list(fm.V_samples)).astype("float32") / np.sqrt(KEPT)
np.savez(f"{OUT}/model.npz", w=fm.w_samples.mean(axis=0), V=V)
