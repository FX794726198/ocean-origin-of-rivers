"""Rivers drawn as fine filaments from the 5 arcmin drainage network."""

from style import *
from matplotlib.collections import LineCollection
from scipy.ndimage import zoom

_n = None


def net():
    global _n
    if _n is None:
        z = np.load(M + "network.npz")
        n = len(z["row"])
        _n = dict(
            la=(90 - (z["row"] + 0.5) / 12).astype("f4"),
            lo=(-180 + (z["col"] + 0.5) / 12).astype("f4"),
            dn=(np.arange(n) + z["step"]).astype("i4"),
            oc=z["oc"],
            q=np.load(M + "network_water.npz")["q"],
            dq=np.load(M + "network_change.npz")["dq"],
        )
    return _n


def lab(c):
    c = np.asarray(c, float)
    l = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    return (
        np.cbrt(l @ m.T)
        @ np.array(
            [
                [0.2104542553, 0.793617785, -0.0040720468],
                [1.9779984951, -2.428592205, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.808675766],
            ]
        ).T
    )


def rgb(L):
    m1 = np.array(
        [[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728], [1, -0.0894841775, -1.291485548]]
    )
    l = (L @ m1.T) ** 3
    q = (
        l
        @ np.array(
            [
                [4.0767416621, -3.3077115913, 0.2309699292],
                [-1.2684380046, 2.6097574011, -0.3413193965],
                [-0.0041960863, -0.7034186147, 1.7076147010],
            ]
        ).T
    )
    return np.clip(
        np.where(q <= 0.0031308, 12.92 * q, 1.055 * np.clip(q, 0, None) ** (1 / 2.4) - 0.055), 0, 1
    )


def blend(sh, cols, p=1.6):
    w = np.clip(sh, 0, None) ** p
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
    return rgb(w @ lab([to_rgb(c) for c in cols]))


def draw(ax, rgbf, wd, sel, z=4, alpha=1, cap="round", near=None, halo=None):
    """rgbf (n,3|4) colours, wd line widths (pt), sel boolean of cells; one segment per cell to its downstream cell"""
    N = net()
    i = np.where(sel & (N["dn"] != np.arange(len(sel))))[0]
    i = i[np.argsort(wd[i])]
    j = N["dn"][i]
    pr = ax.projection
    a = pr.transform_points(PC, N["lo"][i].astype(float), N["la"][i].astype(float))[:, :2]
    b = pr.transform_points(PC, N["lo"][j].astype(float), N["la"][j].astype(float))[:, :2]
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (np.abs(a - b).max(1) < 2e5)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ok &= (a[:, 0] > x0 - 1e5) & (a[:, 0] < x1 + 1e5) & (a[:, 1] > y0 - 1e5) & (a[:, 1] < y1 + 1e5)
    if near is not None:
        ok &= near(N["lo"][i], N["la"][i])
    s = np.stack([a, b], 1)[ok]
    c = rgbf[i][ok]
    if halo:
        ax.add_collection(
            LineCollection(
                s,
                colors=halo[0],
                linewidths=wd[i][ok] + halo[1],
                capstyle=cap,
                zorder=z - 0.1,
                transform=ax.transData,
            ),
            autolim=False,
        )
    lc = LineCollection(
        s,
        colors=c,
        linewidths=wd[i][ok],
        capstyle=cap,
        zorder=z,
        alpha=alpha,
        transform=ax.transData,
        rasterized=True,
    )
    ax.add_collection(lc, autolim=False)
    return len(s)


def shade(az=315, alt=45, k=9e-4):
    zs = np.load(M + "orography025.npz")["z"][:720].astype(float)
    zs = np.maximum(zs, 0)
    f = zoom(np.concatenate([zs[:, -8:], zs, zs[:, :8]], 1), 2, order=1)
    gy, gx = np.gradient(f)
    s = np.pi / 2 - np.arctan(k * 8 * np.hypot(gx, gy))
    a = np.arctan2(-gx, gy)
    r = np.sin(np.deg2rad(alt)) * np.sin(s) + np.cos(np.deg2rad(alt)) * np.cos(s) * np.cos(
        np.deg2rad(360 - az + 90) - a
    )
    return r[:, 16:-16], np.maximum(f, 0)[:, 16:-16]


def relief(ax, z=2, base=LAND, k=1.0):
    """pale land with soft shading of the relief"""
    ax.add_patch(PathPatch(landpath(ax), fc=base, ec="none", zorder=z, transform=ax.transData))
    r, _ = shade()
    t = r / np.sin(np.pi / 4) - 1
    im = np.ones((*r.shape, 4))
    im[..., :3] = to_rgb("#8c8473")
    im[..., 3] = np.clip(-t * 0.95, 0, 0.55) * k
    raster(ax, im, z=z + 0.1)
    im = np.ones((*r.shape, 4))
    im[..., 3] = np.clip(t * 1.6, 0, 0.7) * k
    raster(ax, im, z=z + 0.12)


def grid(ax, z=1.3, al=0.5):
    for a_ in (-30, 0, 30, 60):
        ax.plot(
            np.linspace(CL - 179.9, CL + 179.9, 300),
            np.full(300, a_),
            transform=PC,
            color="#aab4bd",
            alpha=al,
            lw=0.3,
            zorder=z,
        )
    for o_ in range(-150, 181, 30):
        ax.plot(
            np.full(100, o_),
            np.linspace(-57, 83.5, 100),
            transform=PC,
            color="#aab4bd",
            alpha=al,
            lw=0.3,
            zorder=z,
        )


_nile = None


def nile():
    """cells of the Nile basin on the river network"""
    global _nile
    if _nile is None:
        N = net()
        r = N["dn"].copy()
        for _ in range(16):
            r = r[r]
        m = np.where(
            (N["dn"] == np.arange(len(r))) & (np.abs(N["la"] - 31) < 1.5) & (np.abs(N["lo"] - 31) < 3)
        )[0]
        c = np.bincount(r, minlength=len(r))
        _nile = r == m[np.argmax(c[m])]
    return _nile


def pale(rgba):
    """lighter colour for the Nile, whose modelled runoff is far above the gauged flow"""
    r = np.array(rgba, float).copy()
    n = nile()
    r[n, :3] = r[n, :3] * 0.42 + np.array(to_rgb("#f6f3ec")) * 0.58
    return r
