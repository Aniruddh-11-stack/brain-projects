import numpy as np

from core.sleep_data import NIGHTS, benchmark_split, crop_wake
from core.sleep_features import band_powers


def test_split_is_a_partition_with_31_test_nights():
    split = benchmark_split()
    assert len(split["test"]) == 31  # as in Meta's report
    assert sorted(sum(split.values(), [])) == NIGHTS


def test_crop_wake_keeps_30_minutes_each_side():
    labels = np.r_[np.zeros(200, int), np.full(100, 2), np.zeros(10, int), np.full(5, 4), np.zeros(200, int)]
    starts, kept = crop_wake(np.arange(len(labels)) * 30.0, labels)
    assert len(kept) == 60 + 115 + 60 and starts[0] == 140 * 30


def test_band_powers_find_a_spindle_frequency():
    t = np.arange(6000) / 200
    x = np.sin(2 * np.pi * 14 * t)[None, None] + 0.01 * np.random.default_rng(0).normal(size=(1, 1, 6000))
    assert band_powers(x)[0, 0].argmax() == 3


def test_gpu_classifier_matches_scikit_learn():
    import torch
    from sklearn.linear_model import LogisticRegression

    from core.linear import balanced_accuracy, confusion, fit, predict

    rng = np.random.default_rng(0)
    y = rng.choice(5, 1500, p=[0.4, 0.1, 0.3, 0.1, 0.1])
    x = rng.normal(size=(1500, 20)) + 0.5 * rng.normal(size=(5, 20))[y]
    theirs = LogisticRegression(alpha=100, class_weight="balanced", max_iter=5000, tol=1e-8).fit(x, y)
    w = fit(torch.from_numpy(x), torch.from_numpy(y), alpha=100).numpy()
    assert np.allclose(w[:-1].T, theirs.coef_, atol=1e-3)
    p = predict(torch.from_numpy(x), torch.from_numpy(w)).numpy()
    from sklearn.metrics import balanced_accuracy_score
    assert np.isclose(balanced_accuracy(confusion(y, p)), balanced_accuracy_score(y, p))
