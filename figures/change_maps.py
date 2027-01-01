"""Maps of change in returning and transferred river water, shared colour scales and intervals."""

from style import *


def ci(v, seed=1):
    r = np.random.default_rng(seed)
    v = np.asarray(v)
    return v.mean(), *np.percentile(v[r.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5])
