"""Accuracy against number of sensors and number of training examples, per device."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).parent / "results"
COLORS = {"model": "#257de0", "signal, 50 ms bins": "#f47230", "signal": "#00b894"}
MARKERS = {"model": "o", "signal, 50 ms bins": "s", "signal": "^"}
LABELS = {"model": "Meta model (tiny)", "signal, 50 ms bins": "Signal, averaged in 50 ms bins",
          "signal": "Raw signal"}
INK, MUTED = "#191919", "#666666"

rows = json.loads((RESULTS / "experiments.json").read_text())
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharey=True)
for i, device in enumerate(("eeg", "meg")):
    for j, (experiment, xlabel) in enumerate(
        (("sensors", "Sensors used (log scale)"), ("examples", "Training examples per class (log scale)"))
    ):
        ax = axes[i, j]
        here = [r for r in rows if r["device"] == device and r["experiment"] == experiment]
        amounts = sorted({r["amount"] for r in here})
        for name, color in COLORS.items():
            runs = [[100 * r["accuracy"] for r in here if r["amount"] == a and r["input"] == name]
                    for a in amounts]
            ax.fill_between(amounts, [min(v) for v in runs], [max(v) for v in runs],
                            color=color, alpha=0.12, lw=0)
            ax.plot(amounts, [np.mean(v) for v in runs], color=color, lw=2, marker=MARKERS[name],
                    ms=8, mec="white", mew=1.5, label=LABELS[name])
        ax.axhline(25, color="#9c9c9c", lw=1, ls=(0, (4, 3)))
        ax.text(amounts[-1], 26, "chance", ha="right", va="bottom", color=MUTED, fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(amounts, [str(a) for a in amounts])
        ax.minorticks_off()
        ax.set(ylim=(15, 100), xlabel=xlabel)
        ax.set_title(f"{device.upper()}: fewer {experiment}", loc="left", fontweight="semibold", color=INK)
        ax.grid(axis="y", color="#ececec", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#d0d0d0")
    axes[i, 0].set_ylabel("Accuracy, 4 stimuli (%)")
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", ncols=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, "One participant. Lines: mean. Bands: lowest to highest over 5 random sensor layouts or "
         "training draws (not a confidence interval).", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.025, 1, 0.95))
fig.savefig(RESULTS / "experiments.png", dpi=160)
