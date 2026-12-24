"""MNIST digit classification with K-Nearest Neighbors (KNN).

The value of ``k`` is selected on a validation split (the 9 nearest
neighbors are computed once and the vote is evaluated for every candidate
``k``), then a ``KNeighborsClassifier`` with the best ``k`` is refit on
train+validation and evaluated once on a held-out test subsample.

Data: canonical MNIST split (60,000 train / 10,000 test), downloaded once
as ``mnist.npz`` and cached outside the repository.  KNN prediction cost
grows with the training-set size, so a subsample is used; exact sizes are
recorded in ``artifacts/metrics.json`` and in the README.

Usage:
    python MNIST-Digit-Classification-KNN.py
    python MNIST-Digit-Classification-KNN.py --train-size 5000 --test-size 1000
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
ROOT = Path(__file__).resolve().parent
CANDIDATE_KS = [1, 3, 5, 7, 9]


def load_mnist(cache_dir: str | Path | None = None):
    """Download (once) and load MNIST. Returns uint8 images and int labels."""
    cache = Path(
        cache_dir or os.environ.get("MNIST_DATA_HOME", Path.home() / ".cache" / "mnist")
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "mnist.npz"
    if not path.exists():
        print(f"Downloading MNIST to {path} ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def subsample(X, y, n, rng):
    idx = rng.permutation(len(X))[:n]
    return X[idx], y[idx]


def flatten_scale(X):
    """uint8 (N, 28, 28) -> float32 (N, 784) in [0, 1]."""
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


def vote_predict(neighbor_labels, k):
    """Majority vote among the first ``k`` neighbors.

    neighbor_labels: (N, K) labels ordered by increasing distance.
    Ties are broken toward the smallest digit (np.argmax behaviour).
    """
    votes = np.zeros((len(neighbor_labels), 10), dtype=int)
    for d in range(10):
        votes[:, d] = (neighbor_labels[:, :k] == d).sum(axis=1)
    return votes.argmax(axis=1)


def select_k(X_train, y_train, X_val, y_val, candidate_ks=CANDIDATE_KS):
    """Pick k by validation accuracy, computing neighbors only once."""
    knn = KNeighborsClassifier(n_neighbors=max(candidate_ks), algorithm="brute")
    knn.fit(X_train, y_train)
    neighbor_idx = knn.kneighbors(X_val, return_distance=False)
    neighbor_labels = y_train[neighbor_idx]
    scores = {
        k: float(accuracy_score(y_val, vote_predict(neighbor_labels, k)))
        for k in candidate_ks
    }
    best_k = max(scores, key=scores.get)
    return best_k, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = load_mnist()
    X_pool, y_pool = subsample(x_train, y_train, args.train_size + args.val_size, rng)
    X_tr = flatten_scale(X_pool[: args.train_size]); y_tr = y_pool[: args.train_size].astype(int)
    X_val = flatten_scale(X_pool[args.train_size:]); y_val = y_pool[args.train_size:].astype(int)
    X_te_raw, y_te = subsample(x_test, y_test, args.test_size, rng)
    X_te, y_te = flatten_scale(X_te_raw), y_te.astype(int)
    print(f"train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}"
          f"  (subsampled from 60,000 / 10,000)")

    start = time.time()
    best_k, val_scores = select_k(X_tr, y_tr, X_val, y_val)
    for k, score in val_scores.items():
        print(f"  k={k}: validation accuracy {score:.4f}")
    print(f"best k = {best_k}")

    # Refit on train+validation with the chosen k, evaluate on test once.
    X_fit = np.vstack([X_tr, X_val]); y_fit = np.concatenate([y_tr, y_val])
    model = KNeighborsClassifier(n_neighbors=best_k, algorithm="brute")
    model.fit(X_fit, y_fit)
    y_pred = model.predict(X_te)
    runtime = time.time() - start
    test_acc = float(accuracy_score(y_te, y_pred))
    print(f"test accuracy (k={best_k}): {test_acc:.4f}   runtime: {runtime:.1f}s")
    print(classification_report(y_te, y_pred, digits=4))

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with open(artifacts / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    metrics = {
        "model": "sklearn KNeighborsClassifier (Euclidean, brute force), k selected on validation",
        "dataset": "MNIST canonical split (60,000 train / 10,000 test), subsampled as below",
        "train_size": int(len(X_tr)), "val_size": int(len(X_val)),
        "refit_size": int(len(X_fit)), "test_size": int(len(X_te)),
        "seed": args.seed,
        "validation_accuracy_by_k": {str(k): round(v, 4) for k, v in val_scores.items()},
        "best_k": int(best_k),
        "test_accuracy": round(test_acc, 4),
        "per_class_test_accuracy": {
            str(d): round(float((y_pred[y_te == d] == d).mean()), 4) for d in range(10)
        },
        "runtime_seconds": round(runtime, 1),
    }
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {artifacts / 'metrics.json'} and model.pkl")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(list(val_scores), list(val_scores.values()), marker="o")
        ax.axvline(best_k, color="gray", linestyle="--", label=f"best k={best_k}")
        ax.set_xlabel("k"); ax.set_ylabel("validation accuracy")
        ax.legend(); ax.grid(alpha=0.3); ax.set_title("KNN: validation accuracy vs k")
        fig.tight_layout(); fig.savefig(artifacts / "k_selection.png", dpi=120)
    except ImportError:
        print("matplotlib not installed; skipping plot")


if __name__ == "__main__":
    main()
