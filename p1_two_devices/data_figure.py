"""README figure: a few seconds of the recording, and the one-second examples cut from it."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from core.sample_data import STIMULI, load_sample

INK, MUTED = "#191919", "#666666"
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
SHOWN = 5.0  # s

if __name__ == "__main__":
    path, onsets, labels = load_sample()
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False).pick(["eeg", "mag"])
    raw.drop_channels(raw.info["bads"]).del_proj()
    raw.filter(1, 40, verbose=False)
    rate = raw.info["sfreq"]
    # of the stretches with all four stimuli, the calmest: no blink to mistake for a response
    starts = [o - 0.4 for o in onsets if len(set(labels[(onsets >= o) & (onsets < o + SHOWN - 1.4)])) == 4]
    eeg = raw.get_data("eeg")
    start = min(starts, key=lambda s: np.abs(eeg[:, int(s * rate) : int((s + SHOWN) * rate)]).max())
    first = int(start * rate)
    times = np.arange(int(SHOWN * rate)) / rate

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    inside = [(o - start, l) for o, l in zip(onsets, labels) if 0 <= o - start < SHOWN]
    for ax, kind, name in zip(axes, ("eeg", "mag"), ("EEG: 5 of 60 sensors", "MEG: 5 of 306 sensors")):
        picks = mne.pick_types(raw.info, meg=kind == "mag", eeg=kind == "eeg")
        picks = picks[np.linspace(0, len(picks) - 1, 5).astype(int)]
        data = raw.get_data(picks, first, first + len(times))
        data = (data - data.mean(1, keepdims=True)) / data.std()
        for i, trace in enumerate(data):
            ax.plot(times, trace - 5 * i, color="#4a4a4a", lw=0.9)
        top, bottom = 5.5, -5 * 4 - 4.5
        ax.axvspan(inside[0][0], inside[0][0] + 1, color=COLORS[inside[0][1]], alpha=0.12, lw=0)
        for when, label in inside:
            ax.axvline(when, color=COLORS[label], lw=2)
            if ax is axes[0]:
                ax.text(when, top + 0.6, STIMULI[label].replace(" ", "\n"), ha="center", va="bottom", fontsize=9)
        ax.set(ylim=(bottom, top), xlim=(0, SHOWN), yticks=[])
        ax.set_ylabel(name)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].text(inside[0][0] + 0.5, axes[0].get_ylim()[0] + 0.4, "1 example", ha="center", fontsize=9)
    axes[1].set_xlabel("Seconds")
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "results" / "data.png", dpi=150, facecolor="white", bbox_inches="tight")
    print("from", round(start, 1), "s;", [(round(w, 2), STIMULI[l]) for w, l in inside])
    print("counts", np.bincount(labels), "recording", round(raw.times[-1], 1), "s at", round(rate, 1), "Hz",
          "median gap", round(float(np.median(np.diff(onsets))), 2))
