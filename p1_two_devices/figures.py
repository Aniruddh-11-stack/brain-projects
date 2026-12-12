"""README figures: the average brain responses, and which stimuli get confused."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from core.decode import binned, blocked_splits, classifier
from core.features import encode, prepare
from core.sample_data import STIMULI, load_sample

RESULTS = Path(__file__).parent / "results"
INK, MUTED = "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def responses(path, onsets, labels):
    """Scalp maps of the average response, each at its own strongest moment."""
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False).pick(["eeg", "mag"])
    raw.drop_channels(raw.info["bads"])  # one broken electrode; maps only
    raw.filter(1, 40, verbose=False).set_eeg_reference("average", projection=False, verbose=False)
    raw.del_proj()
    samples = raw.first_samp + np.round(onsets * raw.info["sfreq"]).astype(int)
    events = np.c_[samples, np.zeros_like(samples), labels + 1]
    epochs = mne.Epochs(raw, events, {s: i + 1 for i, s in enumerate(STIMULI)}, -0.1, 0.4,
                        baseline=(None, 0), reject=dict(eeg=150e-6), preload=True, verbose=False)
    print("trials kept for the maps:", len(epochs), "of", len(events))
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    # the head circle: (x, y, z, radius) in metres; MEG sensors sit further out
    kinds = (("eeg", 1e6, "µV", (0, 0.01, 0.04, 0.1)), ("mag", 1e15, "fT", (0, 0.0, 0.0, 0.16)))
    for row, (kind, scale, unit, sphere) in zip(axes, kinds):
        averages = [epochs[s].average(picks=kind) for s in STIMULI]
        window = (averages[0].times >= 0.05) & (averages[0].times <= 0.25)
        peaks = [np.flatnonzero(window)[a.data[:, window].std(0).argmax()] for a in averages]
        maps = [a.data[:, p] * scale for a, p in zip(averages, peaks)]
        limit = max(np.abs(m).max() for m in maps)
        for ax, a, p, m, stimulus in zip(row, averages, peaks, maps, STIMULI):
            image, _ = mne.viz.plot_topomap(m, a.info, axes=ax, show=False, cmap=DIVERGING,
                                            vlim=(-limit, limit), contours=4, sensors="k.", sphere=sphere)
            ax.set_title(f"{stimulus}\n{1000 * a.times[p]:.0f} ms", fontsize=10, color=INK)
        bar = fig.colorbar(image, ax=row, shrink=0.7, pad=0.02)
        bar.set_label(f"{'EEG' if kind == 'eeg' else 'MEG'} ({unit})")
        bar.outline.set_visible(False)
    fig.savefig(RESULTS / "responses.png", dpi=150, bbox_inches="tight", facecolor="white")


def confusions(path, onsets, labels):
    """Share of each stimulus's trials decoded as each stimulus."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), sharey=True)
    saved = {}
    for i, device in enumerate(("eeg", "meg")):
        inputs = prepare(path, onsets, device)
        for j, (name, x) in enumerate((("averaged signal", binned(inputs["x"])),
                                       ("Meta model", encode(inputs, device)))):
            x, predicted = x.reshape(len(x), -1), np.empty_like(labels)
            for train, test in blocked_splits(len(labels)):
                predicted[test] = classifier().fit(x[train], labels[train]).predict(x[test])
            counts = np.zeros((4, 4), int)
            np.add.at(counts, (labels, predicted), 1)
            saved[f"{device}, {name}"] = counts.tolist()
            share = 100 * counts / counts.sum(1, keepdims=True)
            ax = axes[2 * i + j]
            ax.imshow(share, cmap=BLUES, vmin=0, vmax=100)
            for r in range(4):
                for c in range(4):
                    ax.text(c, r, f"{share[r, c]:.0f}", ha="center", va="center",
                            color="white" if share[r, c] > 45 else INK)
            ax.set_title(f"{device.upper()}, {name}", loc="left", fontweight="semibold", color=INK)
            ax.set_xticks(range(4), [s.replace(" ", "\n").replace("checkerb", "checker-\nb") for s in STIMULI], fontsize=9)
            ax.set_yticks(range(4), STIMULI)
            ax.set_xlabel("Decoded as")
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Shown or played")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusions.png", dpi=150, bbox_inches="tight", facecolor="white")
    (RESULTS / "confusions.json").write_text(json.dumps(saved, indent=1))
    for name, c in saved.items():
        c = np.array(c)
        sense = c[:2, 2:].sum() + c[2:, :2].sum()
        side = c.sum() - np.trace(c) - sense
        print(f"{name}: {np.trace(c)}/{c.sum()} right, wrong sense {sense}, right sense but wrong side {side}")


if __name__ == "__main__":
    recording = load_sample()
    responses(*recording)
    confusions(*recording)
