"""Map of the land that causes the change in the share, and the paired bars of gained and lost water."""

from rivers import *
from scipy.ndimage import map_coordinates

HOT, ICE, LOSS = CROSS, STAY, "#d6a848"
TR, RE = CROSS, STAY  # enters another ocean, returns to its source ocean, decrease


def ci(v, seed=1):
    r = np.random.default_rng(seed)
    v = np.asarray(v)
    return v.mean(), *np.percentile(v[r.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5])


WC = lambda d: np.clip(0.16 + 0.23 * np.abs(d) ** 0.44, 0.2, 5.2)


def field25(v, wt, sig=1.0):
    """a 2.5-degree land field drawn at 0.25 degree, smoothed over land cells only"""
    pad = lambda a: np.concatenate([a] * 3, 1)
    n = gaussian_filter(pad(v * wt), sig, mode="nearest")[:, 144 - 1 : 288 + 2]
    d = gaussian_filter(pad(wt), sig, mode="nearest")[:, 144 - 1 : 288 + 2]
    g = n / np.maximum(d, 1e-9)
    la = 89.875 - 0.25 * np.arange(720)
    lo = 0.125 + 0.25 * np.arange(1440)
    Y, X = np.meshgrid((90 - la) / 2.5, lo / 2.5 + 1, indexing="ij")
    return map_coordinates(g, [Y, X], order=1)
