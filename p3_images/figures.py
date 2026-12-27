"""Figures for the README: the recording and the scores. Also prints the table of guesses.

The photos may not be shared, so the figures use their names only.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from core.things_data import FOLDER, events, open_recording

RESULTS = Path(__file__).parent / "results"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#ececec"
SENSORS = ["PO7", "O1", "Oz", "O2", "PO8"]  # the back of the head, where vision is
SHOWN = 2.4  # s
METHODS = (("simple", ORANGE, "s", "Simple method"), ("model", BLUE, "o", "Meta's model"))
plt.rcParams.update({"font.family": ["Segoe UI", "Selawik", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def clean(ax, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=1)


def title(ax, text):
    ax.set_title(text, loc="left", fontweight="semibold", color=INK)


def readable(name):
    return name.rstrip("0123456789").replace("_", " ")


def data(names):
    """The calmest stretch of the first test session, and every look at one of its photos."""
    recording, fields = open_recording(FOLDER / "sub-01" / "ses-01" / "raw_eeg_test.npy")
    at, codes = events(recording, fields)
    rate = int(fields["sfreq"])
    rows = [fields["ch_names"].index(s) for s in SENSORS]
    signal = mne.filter.filter_data(np.array(recording[rows]), rate, 1, 40, verbose="ERROR") * 1e6
    length, lead = int(SHOWN * rate), int(0.1 * rate)
    # stretches of photos only: no pause, and no attention-task picture (99999)
    count = int(SHOWN * 5)
    starts = [i for i in range(len(at) - count) if (codes[i:i + count] < 99999).all()
              and np.diff(at[i:i + count + 1]).max() < 0.25 * rate]
    i = min(starts, key=lambda i: np.abs(signal[:, at[i] - lead:at[i] - lead + length]).max())
    first = at[i] - lead
    inside = [(a - first, c) for a, c in zip(at, codes) if first <= a < first + length]
    chosen = 2  # the shaded example
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw=dict(height_ratios=[1.45, 1]))
    piece = signal[:, first:first + length]
    step = 1.1 * np.ptp(piece, axis=1).max()
    for row, trace in enumerate(piece):
        top.plot(np.arange(length) / rate, trace - trace.mean() - row * step, color="#4a4a4a", lw=0.9)
    top.set(xlim=(0, SHOWN), ylim=(-4.75 * step, 0.7 * step), xlabel="Seconds")
    top.set_yticks([-r * step for r in range(5)], SENSORS)
    for n, (when, code) in enumerate(inside):
        color = BLUE if n == chosen else "#b0b0b0"
        top.axvline(when / rate, color=color, lw=2 if n == chosen else 1.2, zorder=0)
        top.annotate(readable(names[code - 1]), (when / rate, 1), (0, 4), xycoords=("data", "axes fraction"),
                     textcoords="offset points", rotation=35, ha="left", va="bottom", fontsize=9,
                     color=BLUE if n == chosen else INK)
    when, code = inside[chosen]
    top.axvspan(when / rate, when / rate + 1, color=BLUE, alpha=0.1, lw=0)
    top.text(when / rate + 0.5, -4.7 * step, "1 example", ha="center", va="bottom", fontsize=9)
    clean(top)
    top.grid(False)
    looks = np.array([signal[2, a:a + rate] for a in at[codes == code]])
    seconds = np.arange(rate) / rate
    bottom.plot(seconds, looks.T, color="#c4c4c4", lw=0.6)
    bottom.plot(seconds, looks.mean(0), color=BLUE, lw=2.2)
    limit = np.percentile(np.abs(looks), 99.7)
    bottom.set(xlim=(0, 1), ylim=(-limit, limit), xlabel="Seconds after the photo appears", ylabel="Microvolts")
    title(bottom, f"The same photo ({readable(names[code - 1])}), {len(looks)} looks: each one in grey, their average in blue (sensor Oz)")
    clean(bottom)
    fig.tight_layout()
    fig.savefig(RESULTS / "data.png", dpi=160)
    print("data figure:", [readable(names[c - 1]) for _, c in inside], "from", round(first / rate, 1), "s;",
          len(looks), "looks; size of one look", round(looks.std(), 1), "of the average", round(looks.mean(0).std(), 1), "microvolts")


def scores(report):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for method, color, marker, name in METHODS:
        views = report["methods"][method]["views"]
        x = [int(v) for v in views]
        y = [v["top5"] for v in views.values()]
        low, high = zip(*(v["top5_interval"] for v in views.values()))
        left.fill_between(x, low, high, color=color, alpha=0.12, lw=0)
        left.plot(x, y, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=name)
    for v in x:
        pair = {m: report["methods"][m]["views"][str(v)]["top5"] for m, *_ in METHODS}
        for method, value in pair.items():
            above = value == max(pair.values())
            left.annotate(f"{value:.0f}", (v, value), (0, 8 if above else -8), textcoords="offset points",
                          ha="center", va="bottom" if above else "top", color=INK)
    left.axhline(2.5, color="#9c9c9c", lw=1, ls=(0, (4, 3)))
    left.text(80, 3.5, "chance", ha="right", va="bottom", color=MUTED, fontsize=9)
    left.set_xscale("log")
    left.set_xticks(x, [str(v) for v in x])
    left.minorticks_off()
    left.set(ylim=(0, 85), xlabel="Looks at each photo, averaged", ylabel="Right photo in the top 5 (%)")
    title(left, "More looks, better guesses")
    clean(left)
    left.legend(loc="upper left", frameon=False)

    groups = np.array(report["groups"])
    sizes = np.array([(groups == g).sum() for g in groups])
    bars = [("Luck", 100 / len(groups), 100 * np.mean((sizes - 1) / len(groups)))]
    for method, *_, name in METHODS[::-1]:
        v = report["methods"][method]["views"]["80"]
        bars.append((name, v["top1"], (100 - v["top1"]) * v["wrong_same_group"] / 100))
    for row, (name, exact, kind) in enumerate(bars):
        start = 0
        for value, color, ink in ((exact, "#0f3f78", "white"), (kind, "#8dbcf0", INK), (100 - exact - kind, "#e4e4e4", INK)):
            right.barh(row, value, left=start, height=0.56, color=color, edgecolor="white", lw=1.5)
            if value > 3:
                right.text(start + value / 2, row, f"{value:.0f}", ha="center", va="center", color=ink)
            start += value
        print(name, "exact", round(exact, 1), "same kind", round(kind, 1))
    right.set_yticks(range(3), [b[0] for b in bars], color=INK)
    right.set(xlim=(0, 100), ylim=(-0.6, 3.0), xlabel="First guesses with 80 looks (%)")
    title(right, "Wrong guesses are often close")
    clean(right, "x")
    right.grid(False)
    for x0, color, text in ((0, "#0f3f78", "Right photo"), (30, "#8dbcf0", "Same kind of thing"), (71, "#cfcfcf", "Another kind")):
        right.text(x0, 2.72, "■", color=color, va="center", fontsize=11)
        right.text(x0 + 4.5, 2.72, text, va="center", fontsize=9)
    fig.text(0.01, 0.01, "One person, 200 photos of things never used for learning. Bands: 95% intervals over the photos.",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1), w_pad=3)
    fig.savefig(RESULTS / "scores.png", dpi=160)


def guesses(report, count=8):
    """README table: the simple method's top five for photos drawn at random, not hand-picked."""
    names, entry = report["names"], report["methods"]["simple"]
    print("| Photo shown | The computer's first five guesses | Place of the right one |\n|---|---|--:|")
    for i in np.random.default_rng(0).choice(len(names), count, replace=False):
        five = [f"**{readable(names[j])}**" if j == i else readable(names[j]) for j in entry["all_views_top5"][i]]
        print(f"| {readable(names[i])} | {', '.join(five)} | {entry['all_views_rank'][i] + 1} |")


if __name__ == "__main__":
    report = json.loads((RESULTS / "test.json").read_text())
    scores(report)
    guesses(report)
    data(report["names"])
