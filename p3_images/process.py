"""Features of the photos and of one person's four sessions."""
import time

import numpy as np

from core.things_features import brain_features, photo_features

for split in ("train", "test"):
    began = time.time()
    print("photos", split, photo_features(split).shape, f"{time.time() - began:.0f} s", flush=True)
for session in (1, 2, 3, 4):
    for run in ("training", "test"):
        began = time.time()
        f = brain_features(1, session, run)
        print(session, run, {k: f[k].shape for k in f.files}, "largest", {k: round(float(abs(f[k]).max()), 1) for k in ("signal", "model")},
              f"{time.time() - began:.0f} s", flush=True)
print("features done", flush=True)
