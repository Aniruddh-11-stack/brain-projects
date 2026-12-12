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
