"""Features of all 151 nights, for every channel set. Safe to stop and run again."""
import sys
import time

import numpy as np

from core.sleep_data import NIGHTS
from core.sleep_features import night_features

failed = []
for night in NIGHTS:
    began = time.time()
    try:
        f = night_features(night)
        assert all(np.isfinite(v).all() for v in f.values()), "not finite"
        print(night, np.bincount(f["labels"], minlength=5).tolist(), f"{time.time() - began:.0f} s", flush=True)
    except Exception as error:
        failed.append(night)
        print(f"{night} FAILED {error!r}", flush=True)
print(f"{len(NIGHTS) - len(failed)} nights done; failed: {failed}")
sys.exit(bool(failed))
