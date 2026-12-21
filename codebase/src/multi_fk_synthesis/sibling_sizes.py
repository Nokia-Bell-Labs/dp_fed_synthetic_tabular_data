"""Assign sampled child counts to synthetic parents within identical attribute strata."""
import numpy as np
import pandas as pd


def adjust_sizes(orders, sizes, attributes, cap, noisy_total, seed):
    """Fit the sum of per-user mean pair products, in units of cap squared."""
    assigned = np.asarray(sizes).copy()
    owner, users = pd.factorize(orders.user_id)
    counts = np.bincount(owner, minlength=len(users))
    totals = np.bincount(owner, weights=assigned, minlength=len(users))
    squares = np.bincount(owner, weights=assigned.astype(float)**2, minlength=len(users))
    denominator = counts.astype(float) * (counts - 1)
    weights = np.divide(1., denominator, out=np.zeros(len(users)), where=denominator > 0)
    current = np.sum((totals**2 - squares) * weights)
    target = np.clip(noisy_total, 0, (counts >= 2).sum()) * cap**2
    strata = (orders.groupby(list(attributes), sort=False).ngroup().to_numpy()
              if attributes else np.zeros(len(orders), dtype=int))
    rng = np.random.default_rng(seed)
    swaps = 0
    before = current
    for _ in range(48):
        if abs(target - current) < 0.01:
            break
        shuffled = rng.permutation(len(orders))
        indices = shuffled[np.argsort(strata[shuffled], kind='stable')]
        for left, right in zip(indices[::2], indices[1::2]):
            a, b = owner[left], owner[right]
            if a == b or strata[left] != strata[right]:
                continue
            x, y = assigned[left], assigned[right]
            change = 2 * (y - x) * ((totals[a] - x) * weights[a] - (totals[b] - y) * weights[b])
            if abs(target - current - change) < abs(target - current):
                assigned[left], assigned[right] = y, x
                totals[a] += y - x
                totals[b] += x - y
                current += change
                swaps += 1
    return assigned, dict(swaps=swaps, before=before / cap**2, after=current / cap**2,
                          target=target / cap**2)