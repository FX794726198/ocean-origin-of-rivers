"""Course of the river basins against the vapour flux."""

from evaporation import *
from matplotlib.colors import ListedColormap

BR = ListedColormap([CROSS, mix(CROSS, 0.55), "#f1eeea", mix(STAY, 0.45), STAY])


def homemap(s):
    S = up(s)
    S /= S.sum(-1, keepdims=True)
    b = dz()["basin"][:720]
    b8 = np.repeat(np.repeat(b, 2, 0), 2, 1).astype(int)
    return np.where(b8 == 5, np.nan, np.take_along_axis(S, np.clip(b8 - 1, 0, 3)[..., None], 2)[..., 0]), b8


def basemap(F, x, y, w, s, Z, gl, **k):
    ax, h = gmap(F, x, y, w, **k)
    H, b8 = homemap(s)
    mm = up(Z["rm"], 8, 0.8)
    dry = gaussian_filter(((mm < 8) | (b8 == 5)).astype(float), 2.2) > 0.5
    im = np.ones(H.shape + (4,))
    im[..., :3] = np.array([to_rgb(c) for c in BR.colors])[
        np.digitize(np.nan_to_num(H), [0.2, 0.4, 0.6, 0.8])
    ]
    im[dry | (b8 == 5), :3] = to_rgb(NOLAND)
    im[up(gl.astype(float), 8, 0.4) > 0.4, :3] = to_rgb("#f6f6f4")
    raster(ax, im, z=2)
    coast(ax, 0.28)
    return ax, h
