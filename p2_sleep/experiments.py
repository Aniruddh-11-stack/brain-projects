"""Sleep stages from frozen-model features and from band powers.

Step 1, ``python p2_sleep/experiments.py choose``: every setting is scored on the 30
validation nights, and the best one per question is written to results/chosen.json.
Step 2, ``python p2_sleep/experiments.py test``: those settings, and only those, are scored
on the 31 test nights.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from core.features import CACHE
from core.linear import balanced_accuracy, confusion, fit, predict
from core.sleep_data import CHANNELS, benchmark_split
from core.sleep_features import SETS, night_features

OUT = Path(__file__).parent / "results"
ALPHAS = [100000, 10000, 1000, 100, 10]
# What each method may read. Its variant, like alpha, is chosen on the validation nights.
METHODS = {
    "bands": {"bands": ["bands"]},
    "model": {"mean": ["model"], "mean+spread": ["model", "spread"]},
    "both": {"mean+bands": ["model", "bands"], "mean+spread+bands": ["model", "spread", "bands"]},
}
SIZES = [1, 3, 10, 30, 90]  # labelled training nights
REPEATS = 5  # random draws of training nights, for sizes below 90
ALL = "-".join(CHANNELS)


def load(nights, channels, keys, per_night):
    """Features (epochs, features), stages and night index.

    ``per_night`` standardises each night by its own mean and spread. It needs no labels,
    but it does need the whole night, so it would not work live.
    """
    xs, ys, ids = [], [], []
    for i, night in enumerate(nights):
        f = night_features(night, channels=channels)
        x = np.concatenate([f[k].reshape(len(f["labels"]), -1) for k in keys], 1).astype("float32")
        if per_night:
            x = (x - x.mean(0)) / (x.std(0) + 1e-6)
        xs.append(x), ys.append(f["labels"]), ids.append(np.full(len(x), i))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def questions(train):
    """(name, channels, list of training draws): amount of labels, then channels."""
    rng = np.random.default_rng(0)
    orders = [rng.permutation(len(train)) for _ in range(REPEATS)]
    for size in SIZES:
        draws = [o[:size] for o in orders] if size < len(train) else [np.arange(len(train))]
        yield f"{ALL}|{size}", SETS[0], draws
    for channels in SETS[1:]:
        yield f"{'-'.join(channels)}|{len(train)}", channels, [np.arange(len(train))]


def run(kind, settings=None):
    """Confusion tables {question: {method: {setting: (draws, nights, 5, 5)}}}."""
    split = benchmark_split()
    train, target = split["train"], split[kind]
    tables, cached = {}, (None, None)
    for question, channels, draws in questions(train):
        # Validation takes a while, so finished questions are kept in the cache.
        saved = CACHE / f"hmc_{kind}_{question.replace('|', '_')}.pkl"
        if not settings and saved.exists():
            tables[question] = pickle.loads(saved.read_bytes())
            continue
        tables[question] = {}
        for method, variants in METHODS.items():
            found = tables[question][method] = {}
            began = time.time()
            for variant, keys in variants.items():
                for per_night in (False, True):
                    name = f"{variant}, {'per night' if per_night else 'global'}"
                    alphas = ALPHAS
                    if settings:
                        if settings[question][method]["scaling"] != name:
                            continue
                        alphas = [settings[question][method]["alpha"]]
                    key = (channels, variant, per_night)
                    if cached[0] != key:
                        cached = (None, None)
                        cached = key, (load(train, channels, keys, per_night), load(target, channels, keys, per_night))
                    (x, y, night), (xt, yt, night_t) = cached[1]
                    for draw in draws:
                        use = np.isin(night, draw)
                        # Small fits are faster on the processor: the laptop GPU clocks down.
                        device = "cuda" if len(draw) > 10 and torch.cuda.is_available() else "cpu"
                        a = torch.from_numpy(x[use]).to(device)
                        mean, std = a.mean(0), a.std(0) + 1e-6
                        a, b = (a - mean) / std, (torch.from_numpy(xt).to(device) - mean) / std
                        labels, w = torch.from_numpy(y[use].astype("int64")).to(device), None
                        for alpha in alphas:
                            w = fit(a, labels, alpha, start=w, tolerance=1e-4)
                            p = predict(b, w).cpu().numpy()
                            found.setdefault((name, alpha), []).append(
                                [confusion(yt[night_t == i], p[night_t == i]) for i in range(len(target))])
                        del a, b
            print(question, method, f"{time.time() - began:.0f} s", flush=True)
        if not settings:
            saved.write_bytes(pickle.dumps(tables[question]))
    return tables, target


def pooled(table):
    """Balanced accuracy (%) over all epochs of all nights, averaged over draws."""
    return 100 * balanced_accuracy(np.asarray(table).sum(1)).mean()


def choose():
    tables, _ = run("val")
    chosen, scores = {}, {}
    for question, methods in tables.items():
        chosen[question], scores[question] = {}, {}
        for method, found in methods.items():
            ranked = {k: pooled(v) for k, v in found.items()}
            (name, alpha), best = max(ranked.items(), key=lambda item: item[1])
            chosen[question][method] = dict(scaling=name, alpha=alpha, validation=round(float(best), 2))
            scores[question][method] = {f"{n}, alpha {a}": round(float(s), 2) for (n, a), s in ranked.items()}
        print(question, {m: (c["validation"], c["scaling"], c["alpha"]) for m, c in chosen[question].items()})
    OUT.mkdir(exist_ok=True)
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=1))
    (OUT / "validation.json").write_text(json.dumps(scores, indent=1))


def interval(tables, against=None, draws=10000):
    """95% interval of the pooled score (or of a difference), resampling test nights."""
    pick = np.random.default_rng(0).integers(tables.shape[1], size=(draws, tables.shape[1]))
    score = lambda t: 100 * np.mean([balanced_accuracy(d[pick].sum(1)) for d in t], 0)
    values = score(tables) - (score(against) if against is not None else 0)
    return [round(float(v), 2) for v in np.percentile(values, [2.5, 97.5])]


def test():
    settings = json.loads((OUT / "chosen.json").read_text())
    tables, nights = run("test", settings)
    report = {"nights": nights, "results": {}, "contrasts": {}}
    everything = {}
    for question, methods in tables.items():
        arrays = {m: np.array(next(iter(found.values()))) for m, found in methods.items()}
        everything[question] = arrays
        entry = report["results"][question] = {}
        for method, t in arrays.items():
            total = t.sum((0, 1))
            entry[method] = dict(
                balanced=round(float(pooled(t)), 2), interval=interval(t),
                accuracy=round(float(100 * np.trace(total) / total.sum()), 2),
                per_draw=np.round(100 * balanced_accuracy(t.sum(1)), 2).tolist(),
                per_night=np.round(100 * balanced_accuracy(t).mean(0), 2).tolist(),
                confusion=total.tolist(), minus_bands=round(float(pooled(t) - pooled(arrays["bands"])), 2),
                minus_bands_interval=interval(t, arrays["bands"]))
        print(question, {m: (e["balanced"], e["interval"], e["minus_bands"], e["minus_bands_interval"]) for m, e in entry.items()})
    # Meta's model with less, against band powers with everything.
    full = everything[f"{ALL}|90"]["bands"]
    for question, arrays in everything.items():
        t = arrays["model"]
        report["contrasts"][question] = dict(minus_full_bands=round(float(pooled(t) - pooled(full)), 2),
                                             interval=interval(t, full))
        print(question, report["contrasts"][question])
    (OUT / "test.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"choose": choose, "test": test}[sys.argv[1]]()
