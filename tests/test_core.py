import numpy as np

from core.decode import binned, blocked_splits, few_examples, scores
from core.features import spread_sensors


def test_blocked_splits_cover_once_and_keep_a_gap():
    seen = []
    for train, test in blocked_splits(289, gap=2):
        assert np.abs(train[:, None] - test[None]).min() > 2
        seen.extend(test)
    assert seen == list(range(289))


def test_few_examples_balanced_and_from_train_only():
    labels = np.tile(np.arange(4), 50)
    train = np.arange(100)
    picked = few_examples(train, labels, 5, np.random.default_rng(0))
    assert set(picked) <= set(train) and len(set(picked)) == 20
    assert np.bincount(labels[picked]).tolist() == [5] * 4


def test_spread_sensors_unique_even_when_colocated():
    positions = np.repeat(np.random.default_rng(0).normal(size=(10, 3)), 3, axis=0)
    picked = spread_sensors(positions, 10, np.random.default_rng(1))
    assert len(np.unique(picked // 3)) == 10  # one per location first
    assert len(np.unique(spread_sensors(positions, 30, np.random.default_rng(1)))) == 30


def test_binned():
    assert binned(np.ones((2, 3, 205))).shape == (2, 3, 20)


def test_decoder_is_at_chance_on_noise():
    rng = np.random.default_rng(0)
    s = scores(rng.normal(size=(400, 30)), rng.integers(0, 4, 400), blocked_splits(400))
    assert 0.15 < s.mean() < 0.35
