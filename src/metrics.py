"""Paper definitions. Scores increase with suspicion. F1 is in percentage points."""
import numpy as np
from scipy.stats import t


def auc(score, changed, reference):
    """M against unchanged members of a binary or fractional reference."""
    pos = np.sort(score[changed])
    left, right = (np.searchsorted(pos, score, side) for side in ('left', 'right'))
    return np.average(1 - (left + right) / (2 * len(pos)), weights=reference * ~changed)


def interval(values):
    x = np.asarray(values, dtype=float)
    if len(x) != 5 or not np.isfinite(x).all():
        raise ValueError('The paired analysis requires exactly five finite observations')
    radius = t.ppf(.975, 4) * x.std(ddof=1) / np.sqrt(5)
    return x.mean(), x.mean() - radius, x.mean() + radius


def semantic(labels, graph):
    rows = np.arange(len(labels))
    votes = np.zeros((len(rows), len(graph['orig'])))
    sim = graph['sim'].astype(float)
    np.add.at(votes, (rows[:, None], labels[graph['near']]), sim)
    votes /= sim.sum(axis=1, keepdims=True) + 1e-12
    return (votes.max(1) - votes[rows, labels]).astype('f4')


def knn_reference(y, near, mass):
    disagreement = (y[near] != y[:, None]).sum(1)
    threshold = np.sort(disagreement)[-mass]
    strict = disagreement > threshold
    tied = disagreement == threshold
    h = strict + (mass - strict.sum()) / tied.sum() * tied
    np.testing.assert_allclose(h.sum(), mass)
    return h


def review(score, m, h, target):
    pop = m if target == 'recall80' else np.ones(len(m), dtype=bool)
    k = .8 * m.sum() if target == 'recall80' else int(target) * len(m) // 100
    rank = int(np.ceil(k))
    threshold = np.partition(score[pop], -rank)[-rank]
    above, tie = score > threshold, score == threshold
    alpha = (k - (above & pop).sum()) / (tie & pop).sum()
    inclusion = above + alpha * tie
    np.testing.assert_allclose(inclusion[pop].sum(), k)
    return dict(queue=100 * inclusion.mean(), precision=100 * inclusion[m].sum() / inclusion.sum(),
                recall=100 * inclusion[m].mean(), flag_H=100 * inclusion[h].mean(),
                flag_O=100 * inclusion[~(m | h)].mean())


def batch_metrics(score, seed, m, h, arrays, method):
    weights = np.maximum(.05, 1 - score)
    groups = dict(M=m, H=h, O=~(m | h))
    values = {'weight_' + key: float(weights[g].mean()) for key, g in groups.items()}
    values['eta_H_O'] = values['weight_H'] / values['weight_O']
    avg = np.zeros(len(m))
    for epoch in (4, 5):
        order = np.random.default_rng([seed, epoch, 140]).permutation(len(m))
        ordered = weights[order].astype(float)
        denom = np.add.reduceat(ordered, np.arange(0, len(m), 16))
        coef = (ordered / np.repeat(denom, 16)[:len(m)]).astype('f4')
        name = f'{method}_coef_{epoch}'
        if name in arrays:
            np.testing.assert_array_equal(coef, arrays[name])
        avg[order] += coef.astype(float) / 2
    values.update({'coef_' + key: avg[g].mean() for key, g in groups.items()})
    return values


def classification(y, pred, mapping):
    """Split 100 - macro-F1 into map-following and remaining error terms."""
    nc = len(mapping)
    den = np.bincount(y, minlength=nc) + np.bincount(pred, minlength=nc)
    correct = y == pred
    f1 = 100 * np.mean(2 * np.bincount(y[correct], minlength=nc) / den)
    cost = (100 / nc) * (1 / den[y] + 1 / den[pred])
    mapped = (~correct) & (pred == mapping[y])
    a = cost[mapped].sum()
    b = cost[~correct & ~mapped].sum()
    np.testing.assert_allclose(a + b, 100 - f1, atol=1e-10)
    return f1, a, b


def bootstrap(score, m, h, seed):
    """Original stratified percentile interval with 1,000 independent M/H draws."""
    n, k = m.sum(), h.sum()
    levels, ids = np.unique(np.r_[score[m], score[h]], return_inverse=True)
    x, y = ids[:n], ids[n:]
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(1000):
        i, j = x[rng.integers(n, size=n)], y[rng.integers(k, size=k)]
        count = np.bincount(j, minlength=len(levels))
        result.append((count.cumsum() - .5 * count)[i].mean() / k)
    return np.quantile(result, [.025, .975])
