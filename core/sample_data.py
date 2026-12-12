"""The MNE sample recording: one person, four kinds of stimulus, EEG and MEG together."""
import mne
import numpy as np

STIMULI = ["left tone", "right tone", "left checkerboard", "right checkerboard"]


def load_sample():
    """Path of the recording, stimulus onsets (s from the first sample), labels 0-3."""
    path = mne.datasets.sample.data_path() / "MEG" / "sample" / "sample_audvis_raw.fif"
    raw = mne.io.read_raw_fif(path, verbose=False)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    events = events[np.isin(events[:, 2], [1, 2, 3, 4])]
    onsets = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    return path, onsets, events[:, 2] - 1
