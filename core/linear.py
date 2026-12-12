"""Multinomial logistic regression on the GPU: the same objective as scikit-learn's."""
import numpy as np
import torch


def fit(x, y, alpha, classes=5, start=None, iterations=500, tolerance=1e-6):
    """Weights (features + 1, classes) of a class-balanced, L2-penalised classifier.

    Minimises mean weighted cross-entropy + alpha / (2 n) * |weights|^2, with the
    intercept (last row) not penalised. ``x`` must be standardised.
    """
    n = len(x)
    counts = torch.bincount(y, minlength=classes).clamp(min=1)
    weight = (n / ((counts > 0).sum() * counts)).to(x.dtype)
    w = (torch.zeros(x.shape[1] + 1, classes, device=x.device, dtype=x.dtype)
         if start is None else start.clone()).requires_grad_()
    solver = torch.optim.LBFGS([w], max_iter=iterations, history_size=20, tolerance_grad=tolerance,
                               tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def loss():
        solver.zero_grad()
        each = torch.nn.functional.cross_entropy(x @ w[:-1] + w[-1], y, reduction="none")
        value = (each * weight[y]).sum() / n + alpha / (2 * n) * w[:-1].square().sum()
        value.backward()
        return value

    solver.step(loss)
    return w.detach()


def predict(x, w):
    return (x @ w[:-1] + w[-1]).argmax(1)


def confusion(y, p, classes=5):
    """Counts, true stage in rows and predicted stage in columns."""
    return np.bincount(np.asarray(y) * classes + np.asarray(p), minlength=classes**2).reshape(classes, classes)


def balanced_accuracy(table):
    """Mean over the stages that occur of the share scored correctly."""
    total = table.sum(-1)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.diagonal(table, axis1=-2, axis2=-1) / total, -1)
