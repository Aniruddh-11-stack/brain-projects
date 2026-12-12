"""Five nights end to end: does everything work? Not a measure of accuracy."""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.sleep_data import STAGES, benchmark_split, download
from core.sleep_features import night_features

if __name__ == "__main__":
    split = benchmark_split()
    print({k: len(v) for k, v in split.items()}, "test nights:", *split["test"])
    train, test = split["train"][:3], split["test"][:2]
    print("pilot: train", train, "test", test)
    download(train + test)
    nights = {}
    for night in train + test:
        began = time.time()
        nights[night] = f = night_features(night)
        print(night, {k: v.shape for k, v in f.items()},
              dict(zip(STAGES, np.bincount(f["labels"], minlength=5).tolist())),
              "finite", all(np.isfinite(v).all() for v in f.values()), f"{time.time() - began:.0f} s", flush=True)
    stack = lambda names, key: np.concatenate([nights[n][key].reshape(len(nights[n][key]), -1) for n in names])
    y_train = stack(train, "labels").ravel()
    for key in ("bands", "model"):
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, class_weight="balanced", max_iter=2000))
        model.fit(stack(train, key), y_train)
        for night in test:
            y, p = nights[night]["labels"], model.predict(stack([night], key))
            print(f"{key:6} {night} balanced accuracy {100 * balanced_accuracy_score(y, p):.1f}%  accuracy {100 * np.mean(y == p):.1f}%")
            print(confusion_matrix(y, p, labels=range(5)).tolist())
