import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from core.things_data import _PlainNumpy, events, open_recording
from p3_images.experiments import GROUPS, as_bins, interval, ranks

REPORT = json.loads((Path(__file__).parents[1] / "p3_images" / "results" / "test.json").read_text())


def save_like_the_dataset(file, fields):
    """An .npy holding a pickled dictionary, naming numpy's modules as older versions did."""
    content = pickle.dumps(np.array(fields, dtype=object), protocol=3)
    with open(file, "wb") as out:
        np.lib.format.write_array_header_1_0(out, dict(descr="|O", fortran_order=False, shape=()))
        out.write(content.replace(b"numpy._core", b"numpy.core"))


def test_recording_is_read_without_loading_the_samples(tmp_path):
    samples = np.random.default_rng(0).normal(size=(3, 5000))
    samples[2] = 0
    samples[2, [100, 300, 4000]] = [7, 99999, 200]
    names = ["Oz", "O1", "stim"]
    save_like_the_dataset(tmp_path / "raw.npy", dict(raw_eeg_data=samples, ch_names=names, sfreq=1000))
    data, fields = open_recording(tmp_path / "raw.npy")
    assert isinstance(data, np.memmap) and np.array_equal(data, samples)
    assert fields == dict(ch_names=names, sfreq=1000)
    at, codes = events(data, fields)
    assert at.tolist() == [100, 300, 4000] and codes.tolist() == [7, 99999, 200]


def test_recordings_cannot_run_code(tmp_path):
    (tmp_path / "bad").write_bytes(pickle.dumps(print))
    with open(tmp_path / "bad", "rb") as file, pytest.raises(pickle.UnpicklingError):
        _PlainNumpy(file).load()


def test_ranks_find_the_true_photo():
    candidates = torch.eye(4)
    predicted = torch.tensor([[5.0, 1, 0, 0], [3, 2, 1, 0]])  # length must not matter
    assert ranks(predicted, candidates, torch.tensor([0, 2]))[0].tolist() == [0, 2]


def test_bins_are_50_ms_averages():
    signal = np.repeat(np.arange(20.0), 10)[None, None].repeat(63, 1)  # 200 readings per second
    assert np.array_equal(as_bins(signal)[0, 5], np.arange(20))


def test_interval_surrounds_the_mean():
    low, high = interval(np.r_[np.zeros(100), np.full(100, 100.0)])
    assert 40 < low < 50 < high < 60


def test_each_test_photo_has_one_group():
    listed = [name for names in GROUPS.values() for name in names.split()]
    assert len(listed) == len(set(listed)) and set(listed) <= set(REPORT["names"])


def test_saved_guesses_match_saved_ranks():
    for entry in REPORT["methods"].values():
        found = (np.array(entry["all_views_top5"]) == np.arange(200)[:, None]).any(1)
        assert np.array_equal(found, np.array(entry["all_views_rank"]) < 5)
