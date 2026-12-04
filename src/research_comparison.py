"""Shared fixed grid and paired, family-balanced research-question statistics."""
import numpy as np
from optical_blurs import CONDITIONS as OPTICAL
from combined_degradations import BLURS, QUALITIES, blur_batch, jpeg_batch

CONDITIONS = ([dict(name='original', group='clean')]
    + [dict(name=f'jpeg_q{q}', group='jpeg', quality=q) for q in [90, 70, 50]]
    + [dict(**b, group='gaussian') for b in BLURS if b['family'] == 'gaussian']
    + [dict(**b, group=b['family']) for b in OPTICAL if b['family'] != 'original']
    + [dict(name=f'{b["name"]}__jpeg_q{q}', group=b['family']+'_jpeg', blur=b, quality=q)
       for b in BLURS for q in QUALITIES])
GROUPS = list(dict.fromkeys(c['group'] for c in CONDITIONS))
RQ1 = ['cnn', 'mobilenet', 'resnet18', 'efficientnet_b0', 'source_original']
RQ2 = ['source_original', 'blur_ce', 'blur_consistency']
PRIMARY = list(dict.fromkeys(RQ1 + RQ2))


def pixels_for(images, condition):
    if condition['group'] == 'clean':
        return images
    if 'blur' in condition:
        return jpeg_batch(blur_batch(images, condition['blur']), condition['quality'])
    if condition['group'] == 'jpeg':
        return jpeg_batch(images, condition['quality'])
    return blur_batch(images, condition)


def aggregate(values):
    """Last dimension is conditions; equal weighting within and across families."""
    output = {g: values[..., [i for i, c in enumerate(CONDITIONS) if c['group'] == g]].mean(-1)
              for g in GROUPS}
    output['balanced_degraded'] = np.stack([output[g] for g in GROUPS if g != 'clean'], -1).mean(-1)
    return output


def scores_from_counts(tn, tp, n_fake, n_real):
    fp, fn = n_fake - tn, n_real - tp
    safe = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    return (tn + tp) / (n_fake + n_real), .5 * (safe(2*tn, 2*tn+fp+fn) + safe(2*tp, 2*tp+fp+fn))


def bootstrap_scores(labels, predictions, resamples=10000, seed=42, batch=50):
    """Joint ordinary image bootstrap; exact sufficient confusion counts via weights.

    predictions [N,M,C]. The same image multiplicities apply to every model and
    condition. Multinomial weights are equivalent to resampling N row IDs.
    """
    y, p = np.asarray(labels), np.asarray(predictions)
    if y.ndim != 1 or p.ndim != 3 or len(y) != len(p) or p.shape[-1] != len(CONDITIONS):
        raise ValueError('Expected labels [N], predictions [N,M,37]')
    if not np.isin(y, [0, 1]).all() or not np.isin(p, [0, 1]).all():
        raise ValueError('Binary labels and predictions required')
    n, m, c = p.shape
    correct_fake = ((p == 0) & (y[:, None, None] == 0)).reshape(n, -1)
    correct_real = ((p == 1) & (y[:, None, None] == 1)).reshape(n, -1)
    indicators = np.concatenate([correct_fake, correct_real, (y == 0)[:, None]], axis=1).astype(np.float64)
    totals = indicators.sum(0)
    point = scores_from_counts(totals[:m*c].reshape(m, c), totals[m*c:2*m*c].reshape(m, c), totals[-1], n-totals[-1])
    point = [aggregate(v) for v in point]
    draws = [{g: np.empty((resamples, m)) for g in point[0]} for _ in range(2)]
    rng = np.random.default_rng(seed)
    for begin in range(0, resamples, batch):
        count = min(batch, resamples-begin)
        weights = rng.multinomial(n, np.full(n, 1/n), size=count).astype(np.float64)
        counts = weights @ indicators
        nf = counts[:, -1, None, None]
        values = scores_from_counts(counts[:, :m*c].reshape(count,m,c), counts[:, m*c:2*m*c].reshape(count,m,c), nf, n-nf)
        for store, value in zip(draws, values):
            for g, v in aggregate(value).items():
                store[g][begin:begin+count] = v
    return point, draws
