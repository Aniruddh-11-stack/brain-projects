"""Step 2: our own test. How does accuracy fall with fewer sensors or fewer examples?

Four-way decoding (chance 25%), contiguous folds with a gap, one participant.
"""
import json
from pathlib import Path

import numpy as np

from core.decode import binned, blocked_splits, few_examples, scores
from core.features import encode, prepare, spread_sensors
from core.sample_data import load_sample

SENSORS = {"eeg": [2, 4, 8, 16, 32, 60], "meg": [2, 4, 8, 16, 32, 64, 128, 306]}
PER_CLASS = [2, 5, 10, 20, 40]
LAYOUTS = 5  # random sensor layouts per count
DRAWS = 5  # random training draws per fold


def inputs_for(inputs, device, channels=None):
    x = inputs["x"] if channels is None else inputs["x"][:, channels]
    return {"signal": x, "signal, 50 ms bins": binned(x), "model": encode(inputs, device, channels=channels)}


if __name__ == "__main__":
    path, onsets, labels = load_sample()
    splits = list(blocked_splits(len(labels)))
    rows = []

    def add(experiment, device, amount, name, repeat, values):
        rows.append(dict(experiment=experiment, device=device, amount=amount, input=name,
                         repeat=repeat, accuracy=float(np.mean(values))))

    for device, counts in SENSORS.items():
        inputs = prepare(path, onsets, device)
        positions = inputs["channel_positions"][0, :, :3]
        total = len(positions)
        for k in counts:
            for layout in range(1 if k == total else LAYOUTS):
                rng = np.random.default_rng([k, layout])
                channels = None if k == total else spread_sensors(positions, k, rng)
                for name, values in inputs_for(inputs, device, channels).items():
                    add("sensors", device, k, name, layout, scores(values, labels, splits))
            print(device, "sensors", k, {r["input"]: round(float(np.mean(
                [q["accuracy"] for q in rows if (q["experiment"], q["device"], q["amount"], q["input"])
                 == ("sensors", device, k, r["input"])])), 3) for r in rows[-3:]}, flush=True)
        everything = inputs_for(inputs, device)
        for k in PER_CLASS:
            for draw in range(DRAWS):
                rng = np.random.default_rng([k, draw])
                small = [(few_examples(tr, labels, k, rng), te) for tr, te in splits]
                for name, values in everything.items():
                    add("examples", device, k, name, draw, scores(values, labels, small))
            print(device, "examples", k, {r["input"]: round(r["accuracy"], 3) for r in rows[-3:]}, flush=True)

    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "experiments.json").write_text(json.dumps(rows, indent=1))
