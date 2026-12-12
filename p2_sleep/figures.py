"""Figures for the README: the data, the scores, the mistakes, and one test night."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from core.linear import fit, predict
from core.sleep_data import EPOCH, benchmark_split, load_night
from core.sleep_features import night_features
from experiments import ALL, METHODS, SETS, SIZES, load

RESULTS = Path(__file__).parent / "results"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#ececec"
NAMES = ["Awake", "Light (N1)", "Medium (N2)", "Deep (N3)", "Dream (REM)"]
DEPTH = np.array([4, 2, 1, 0, 3])  # plotted height of W, N1, N2, N3, R
PLACES = {ALL: "All 4", "F4-O2": "2: front + back", "F4": "1: front right", "C4": "1: top right",
          "C3": "1: top left", "O2": "1: back right"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def clean(ax, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=1)


def title(ax, text):
    ax.set_title(text, loc="left", fontweight="semibold", color=INK)


def staircase(ax, starts, labels, color):
    hours = (starts - starts[0]) / 3600
    ax.step(hours, DEPTH[labels], where="post", color=color, lw=1.4)
    ax.set_yticks(DEPTH, NAMES)
    ax.set(ylim=(-0.4, 4.4), xlim=(0, hours[-1]))
    clean(ax)


def data(seconds=15):
    """The expert's stages, and a stretch of signal in each, on the training night with the
    most even mix of stages (so every stage is easy to see)."""
    share = {n: np.bincount(night_features(n)["labels"], minlength=5) for n in benchmark_split()["train"]}
    night = max(share, key=lambda n: share[n].min() / share[n].sum())
    print("data figure:", night, share[night])
    raw, starts, labels = load_night(night)
    rate = raw.info["sfreq"]
    signal = raw.copy().load_data(verbose="ERROR").filter(0.3, 35, verbose="ERROR").get_data(["C4"])[0] * 1e6
    fig = plt.figure(figsize=(10, 7.6))
    top = fig.add_axes([0.11, 0.70, 0.87, 0.25])
    rows = [fig.add_axes([0.11, 0.07 + 0.104 * (4 - i), 0.87, 0.104]) for i in range(5)]
    staircase(top, starts, labels, INK)
    top.set_xlabel("Hours from the start")
    title(top, "One whole night, scored by an expert every 30 seconds")
    for ax, stage in zip(rows, (0, 1, 2, 3, 4)):
        here = np.flatnonzero(labels == stage)
        inner = here[(here > 0) & (here < len(labels) - 1)]
        inner = inner[(labels[inner - 1] == stage) & (labels[inner + 1] == stage)]
        here = inner if len(inner) else here
        pieces = np.array([signal[int(starts[i] * rate):int((starts[i] + EPOCH) * rate)] for i in here])
        spread = pieces.std(1)
        pick = np.argmin(abs(spread - np.median(spread)))  # the epoch of median size
        ax.plot(np.arange(int(seconds * rate)) / rate, pieces[pick][:int(seconds * rate)], color=INK, lw=0.7, clip_on=False)
        ax.set(ylim=(-75, 75), xlim=(0, seconds), yticks=[])
        ax.set_ylabel(NAMES[stage], rotation=0, ha="right", va="center", color=INK)
        clean(ax, "x")
        if stage != 4:
            ax.tick_params(labelbottom=False)
            ax.spines["bottom"].set_visible(False)
    title(rows[0], "What the brain signal looks like in each stage (one electrode, same scale)")
    rows[-1].set_xlabel("Seconds")
    fig.savefig(RESULTS / "data.png", dpi=160)


def scores(report):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1.05, 1]))
    results = report["results"]
    for method, color, marker, name in (("model", BLUE, "o", "Meta's model"), ("bands", ORANGE, "s", "Simple method")):
        rows = [results[f"{ALL}|{n}"][method] for n in SIZES]
        left.fill_between(SIZES, [min(r["per_draw"]) for r in rows], [max(r["per_draw"]) for r in rows],
                          color=color, alpha=0.14, lw=0)
        left.plot(SIZES, [r["balanced"] for r in rows], color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=name)
        for n, r in zip(SIZES, rows):
            above = method == "model"
            left.annotate(f"{r['balanced']:.0f}", (n, max(r["per_draw"]) if above else min(r["per_draw"])),
                          (0, 6 if above else -6), textcoords="offset points", ha="center", va="bottom" if above else "top", color=INK)
    left.axhline(20, color="#9c9c9c", lw=1, ls=(0, (4, 3)))
    left.text(90, 21, "chance", ha="right", va="bottom", color=MUTED, fontsize=9)
    left.set_xscale("log")
    left.set_xticks(SIZES, [str(n) for n in SIZES])
    left.minorticks_off()
    left.set(ylim=(10, 90), xlabel="Labelled nights to learn from", ylabel="Balanced accuracy (%)")
    title(left, "Fewer labelled nights (4 channels)")
    clean(left)
    for y, (channels, place) in enumerate(reversed(PLACES.items())):
        pair = {m: results[f"{channels}|90"][m]["balanced"] for m in ("bands", "model")}
        right.plot(list(pair.values()), [y, y], color="#d0d0d0", lw=2, zorder=1)
        for method, color, marker, side in (("bands", ORANGE, "s", "right"), ("model", BLUE, "o", "left")):
            right.scatter(pair[method], y, s=80, color=color, marker=marker, edgecolor="white", lw=1.5, zorder=2)
            right.annotate(f"{pair[method]:.0f}", (pair[method], y), (-9 if side == "right" else 9, 0),
                           textcoords="offset points", ha=side, va="center", color=INK)
    right.set_yticks(range(len(PLACES)), list(reversed(PLACES.values())), color=INK)
    right.set(xlim=(54, 80), ylim=(-0.5, len(PLACES) - 0.5), xlabel="Balanced accuracy (%), axis starts at 54")
    title(right, "Fewer channels (90 nights)")
    clean(right, "x")
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False)
    fig.text(0.01, 0.01, "31 test nights, none used for training. Left bands: lowest to highest over 5 random picks of "
             "training nights (not a confidence interval).", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.94), w_pad=3)
    fig.savefig(RESULTS / "scores.png", dpi=160)


def mistakes(report):
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#0f3f78"])
    short = ["Awake", "Light", "Medium", "Deep", "Dream"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    for ax, (method, name) in zip(axes, (("bands", "Simple method"), ("model", "Meta's model"))):
        table = np.array(report["results"][f"{ALL}|90"][method]["confusion"])
        share = 100 * table / table.sum(1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=100)
        for (i, j), v in np.ndenumerate(share):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 45 else INK,
                    fontweight="semibold" if i == j else "normal")
        ax.set_xticks(range(5), short)
        ax.set_yticks(range(5), short)
        ax.set_xticks(np.arange(-0.5, 5), minor=True)
        ax.set_yticks(np.arange(-0.5, 5), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Computer's answer")
        title(ax, f"{name} (% of each row)")
    axes[0].set_ylabel("Expert's answer")
    fig.tight_layout()
    fig.savefig(RESULTS / "mistakes.png", dpi=160)


def one_night(report):
    """The test night on which the model's score is the median, so neither best nor worst."""
    entry = report["results"][f"{ALL}|90"]["model"]
    order = np.argsort(entry["per_night"])
    night = report["nights"][order[len(order) // 2]]
    chosen = json.loads((RESULTS / "chosen.json").read_text())[f"{ALL}|90"]["model"]
    variant, scaling = chosen["scaling"].split(", ")
    args = SETS[0], METHODS["model"][variant], scaling == "per night"
    x, y, _ = load(benchmark_split()["train"], *args)
    xt, yt, _ = load([night], *args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = x.mean(0), x.std(0) + 1e-6
    to = lambda a: torch.from_numpy((a - mean) / std).to(device)
    w = fit(to(x), torch.from_numpy(y.astype("int64")).to(device), chosen["alpha"], tolerance=1e-4)
    p = predict(to(xt), w).cpu().numpy()
    _, starts, labels = load_night(night)
    assert (labels == yt).all()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    staircase(axes[0], starts, yt, INK)
    staircase(axes[1], starts, p, BLUE)
    title(axes[0], "The expert")
    title(axes[1], f"Meta's model: same answer for {100 * np.mean(p == yt):.0f}% of this night")
    axes[1].set_xlabel("Hours from the start")
    fig.tight_layout()
    fig.savefig(RESULTS / "one_night.png", dpi=160)
    print("night shown:", night, "balanced", np.sort(entry["per_night"])[len(order) // 2])


if __name__ == "__main__":
    report = json.loads((RESULTS / "test.json").read_text())
    data()
    scores(report)
    mistakes(report)
    one_night(report)
