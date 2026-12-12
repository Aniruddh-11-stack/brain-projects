"""Step 1: do we get the scores Meta published in its tutorial?"""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from core.decode import scores
from core.features import encode, prepare
from core.sample_data import load_sample

# outputs saved in tutorials/eeg_meg_decoding.ipynb (accuracy, %)
PUBLISHED = {
    ("4 stimuli", "meg"): (87.2, 91.0), ("4 stimuli", "eeg"): (68.2, 77.9),
    ("tone side", "meg"): (80.7, 89.7), ("tone side", "eeg"): (55.9, 68.3),
    ("checkerboard side", "meg"): (87.5, 93.7), ("checkerboard side", "eeg"): (77.1, 90.3),
}

if __name__ == "__main__":
    path, onsets, labels = load_sample()
    tasks = {"4 stimuli": labels >= 0, "tone side": labels < 2, "checkerboard side": labels >= 2}
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    rows = []
    for device in ("eeg", "meg"):
        inputs = prepare(path, onsets, device)
        features = {"signal": inputs["x"], "model": encode(inputs, device)}
        print(device, {k: v.shape for k, v in features.items()}, flush=True)
        for task, keep in tasks.items():
            splits = list(folds.split(np.zeros(keep.sum()), labels[keep]))
            for (name, values), published in zip(features.items(), PUBLISHED[task, device]):
                ours = 100 * scores(values[keep], labels[keep], splits).mean()
                rows.append(dict(device=device, task=task, input=name,
                                 ours=round(float(ours), 1), published=published))
                print(f"{device} {task:18} {name:7} ours {ours:5.1f}  published {published}", flush=True)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "reproduce.json").write_text(json.dumps(rows, indent=1))
