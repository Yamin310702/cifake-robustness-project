"""Exploratory paired intervals for validation development scores."""
import numpy as np


def mean_macro_f1(labels, predictions):
    """labels: [B,N]; binary predictions: [B,N,M,C]. Return [B,M]."""
    truth = np.asarray(labels, dtype=bool)[:, :, None, None]
    values = np.asarray(predictions, dtype=bool)
    tp = np.sum(values & truth, axis=1)
    fp = np.sum(values & ~truth, axis=1)
    fn = np.sum(~values & truth, axis=1)
    tn = values.shape[1] - tp - fp - fn
    real = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) != 0)
    fake = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tn, dtype=float), where=(2 * tn + fp + fn) != 0)
    return ((fake + real) / 2).mean(axis=-1)


def paired_score_bootstrap(labels, predictions, resamples=10000, seed=42, batch=50):
    """Resample image rows jointly across models/conditions; model 0 is reference."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.ndim != 1 or predictions.ndim != 3 or len(labels) != len(predictions):
        raise ValueError("Expected labels [N] and predictions [N,M,C]")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Expected binary labels/predictions")
    points = mean_macro_f1(labels[None], predictions[None])[0]
    rng = np.random.default_rng(seed)
    samples = np.empty((resamples, predictions.shape[1] - 1))
    for begin in range(0, resamples, batch):
        end = min(begin + batch, resamples)
        indices = rng.integers(0, len(labels), size=(end - begin, len(labels)))
        scores = mean_macro_f1(labels[indices], predictions[indices])
        samples[begin:end] = scores[:, 1:] - scores[:, :1]
    return points[1:] - points[:1], samples
