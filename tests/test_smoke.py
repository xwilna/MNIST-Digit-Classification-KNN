import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "main_module", ROOT / "MNIST-Digit-Classification-KNN.py")
mod = importlib.util.module_from_spec(_spec)
sys.modules["main_module"] = mod
_spec.loader.exec_module(mod)

import numpy as np


def test_vote_predict():
    neighbors = np.array([[3, 3, 5, 5, 5], [1, 2, 2, 2, 1]])
    assert mod.vote_predict(neighbors, 1).tolist() == [3, 1]
    assert mod.vote_predict(neighbors, 3).tolist() == [3, 2]
    assert mod.vote_predict(neighbors, 5).tolist() == [5, 2]


def test_select_k_on_separable_data():
    rng = np.random.default_rng(0)
    centers = rng.random((10, 784)).astype(np.float32)
    y = np.repeat(np.arange(10), 30)
    X = centers[y] + rng.normal(0, 0.01, (300, 784)).astype(np.float32)
    order = rng.permutation(300)
    X, y = X[order], y[order]
    best_k, scores = mod.select_k(X[:200], y[:200], X[200:], y[200:])
    assert best_k in mod.CANDIDATE_KS
    assert scores[best_k] > 0.9
    assert set(scores) == set(mod.CANDIDATE_KS)


def test_flatten_scale():
    X = np.full((4, 28, 28), 255, dtype=np.uint8)
    out = mod.flatten_scale(X)
    assert out.shape == (4, 784) and out.max() == 1.0 and out.dtype == np.float32
