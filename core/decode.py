"""The same linear classifier on every input, and the splits that score it."""
import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def classifier():
    return make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 6, 7)))


def binned(x, samples=10):
    """Signal averaged in bins of ``samples`` (50 ms at 200 Hz): a stronger baseline
    than the raw samples, since it removes noise without any pretraining."""
    trials, channels, times = x.shape
    usable = times - times % samples
    return x[..., :usable].reshape(trials, channels, -1, samples).mean(-1)


def scores(features, labels, splits, metric=None):
    """One score per split (accuracy unless ``metric`` is given)."""
    values = features.reshape(len(features), -1)
    out = []
    for train, test in splits:
        predicted = classifier().fit(values[train], labels[train]).predict(values[test])
        out.append(np.mean(predicted == labels[test]) if metric is None
                   else metric(labels[test], predicted))
    return np.array(out)


def blocked_splits(n, folds=5, gap=2):
    """Contiguous test blocks, dropping ``gap`` trials on each side from training.

    Trials come about every 0.75 s but windows last 1 s, so shuffled folds put
    overlapping signal in train and test. These do not.
    """
    for block in np.array_split(np.arange(n), folds):
        keep = np.ones(n, bool)
        keep[max(0, block[0] - gap) : block[-1] + gap + 1] = False
        yield np.flatnonzero(keep), block


def few_examples(train, labels, per_class, rng):
    """``per_class`` training trials of each class, drawn from ``train``."""
    return np.concatenate([
        rng.choice(train[labels[train] == c], per_class, replace=False)
        for c in np.unique(labels)
    ])


balanced = balanced_accuracy_score
