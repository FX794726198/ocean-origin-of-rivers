"""Monthly vapour fluxes of the climate models on the tracer grid, from daily humidity and wind on five pressure levels.

    python cmip6_fluxes.py [worker] [workers]

For every model, experiment and year: daily vertically integrated vapour flux through the faces of a 2.5 degree grid, summed
separately by direction for each month, with monthly precipitation and evaporation. Streams from the public CMIP6 archive on
Google Cloud. Writes raw/fluxes/<model>_<experiment>_<year>.npz. Several workers can share the jobs.
"""

import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", BLOSC_NTHREADS="1")

import numpy as np

from settings import MODELS, MODELS_245, PERIOD, RE, cmip6_catalogue, member, open_cmip6, raw

LEVELS = np.array([100000, 85000, 70000, 50000, 25000.0])  # Pa
BOUNDS = np.concatenate([[103000.0], (LEVELS[:-1] + LEVELS[1:]) / 2, [20000.0]])
MASS = ((BOUNDS[:-1] - BOUNDS[1:]) / 9.80665)[None, :, None, None].astype("f4")  # kg per m2 of each layer
LV = 2.5e6  # latent heat of vaporization (J per kg)


def overlap_lat(la, d, by_area):
    """Weights that average rows at latitudes la onto nodes d degrees apart (north to south)."""
    la = np.asarray(la, float)
    up = la if la[0] < la[-1] else la[::-1]
    e = np.concatenate([[-90], (up[:-1] + up[1:]) / 2, [90]])
    f = (lambda x: np.sin(np.deg2rad(x))) if by_area else (lambda x: x)
    c = np.linspace(90, -90, int(round(180 / d)) + 1)
    hi, lo = np.clip(c + d / 2, -90, 90), np.clip(c - d / 2, -90, 90)
    W = np.minimum(f(hi)[:, None], f(e[1:])[None]) - np.maximum(f(lo)[:, None], f(e[:-1])[None])
    W = np.maximum(W, 0)
    W /= W.sum(1, keepdims=True)
    return (W if la[0] < la[-1] else W[:, ::-1]).astype("f4")


def overlap_lon(lo, d):
    lo = np.asarray(lo, float) % 360
    dl, c = 360 / len(lo), np.arange(int(round(360 / d))) * d
    x = (lo[None] - c[:, None] + 180) % 360 - 180
    W = np.maximum(np.minimum(x + dl / 2, d / 2) - np.maximum(x - dl / 2, -d / 2), 0)
    return (W / W.sum(1, keepdims=True)).astype("f4")


def linear_lon(lo, d):
    """Weights that interpolate to the eastern faces of the cells."""
    lo = np.asarray(lo, float) % 360
    dl, t = 360 / len(lo), np.arange(int(round(360 / d))) * d + d / 2
    W = np.maximum(1 - np.abs((lo[None] - t[:, None] + 180) % 360 - 180) / dl, 0)
    return (W / W.sum(1, keepdims=True)).astype("f4")


def linear_lat(la, d):
    """Weights that interpolate to the faces between rows, and the latitude of these faces."""
    la = np.asarray(la, float)
    t = np.linspace(90, -90, int(round(180 / d)) + 1)[:-1] - d / 2
    o, W = np.argsort(la), np.zeros((len(t), len(la)))
    for i, x in enumerate(t):
        k = np.clip(np.searchsorted(la[o], x), 1, len(la) - 1)
        a, b = la[o][k - 1], la[o][k]
        w = np.clip((x - a) / (b - a), 0, 1)
        W[i, o[k - 1]], W[i, o[k]] = 1 - w, w
    return W.astype("f4"), t


def to_nodes(a, la, lo, d):
    return overlap_lat(la, d, True) @ a.astype("f4") @ overlap_lon(lo, d).T


class Faces:
    """Sums of the flux (kg/s) through the eastern and southern faces of every cell, by direction and month."""

    def __init__(self, la, lo, d):
        self.rows, self.to_face = overlap_lat(la, d, False), linear_lon(lo, d).T
        (self.to_row_face, t), self.cols = linear_lat(la, d), overlap_lon(lo, d).T
        c = np.linspace(90, -90, int(round(180 / d)) + 1)
        height = np.clip(c + d / 2, -90, 90) - np.clip(c - d / 2, -90, 90)
        self.ly = (RE * np.deg2rad(height))[:, None].astype("f4")
        self.lx = (RE * np.deg2rad(d) * np.cos(np.deg2rad(t)))[:, None].astype("f4")
        n, m = len(c), self.cols.shape[1]
        self.sum = {k: np.zeros((12, n if k[1] == "X" else n - 1, m)) for k in ("FXp", "FXn", "FYp", "FYn")}

    def add(self, east, north, month):
        x = (self.rows @ east @ self.to_face) * self.ly
        y = (self.to_row_face @ north @ self.cols) * self.lx
        for k in np.unique(month):
            q = month == k
            for name, f in (("FXp", x), ("FXn", -x), ("FYp", y), ("FYn", -y)):
                self.sum[name][k] += np.maximum(f[q], 0).sum(0)


def one_year(catalogue, model, experiment, year, d=2.5):
    out = raw("fluxes", f"{model}_{experiment}_{year}.npz")
    if os.path.exists(out):
        return
    get = lambda table, v: open_cmip6(catalogue, model, member(model), experiment, table, v)
    ds = {v: get("day", v) for v in ("hus", "ua", "va")}
    q = ds["hus"]["hus"]
    la, lo = ds["hus"].lat.values, ds["hus"].lon.values
    lev = [int(np.abs(ds["hus"].plev.values - p).argmin()) for p in LEVELS]
    days = {v: np.flatnonzero(ds[v].time.dt.year.values == year) for v in ds}
    n = [len(x) for x in days.values()]
    if min(n) != max(n) or min(n) < 360:
        raise ValueError(f"incomplete year: {n}")
    month = q.time.dt.month.values[days["hus"]] - 1
    start, chunk, faces = days["hus"][0], q.encoding["chunks"][0], Faces(la, lo, d)
    i, end = start, days["hus"][-1] + 1
    while i < end:
        j = min((i // chunk + 1) * chunk, end, i + 200)
        x = []
        for v in ds:
            k = days[v][0] - start
            a = np.nan_to_num(ds[v][v].isel(time=slice(i + k, j + k)).values[:, lev].astype("f4"))
            a[np.abs(a) > 1e10] = 0
            x.append(a)
        faces.add((MASS * x[0] * x[1]).sum(1), (MASS * x[0] * x[2]).sum(1), month[i - start : j - start])
        i = j
    nd = np.bincount(month, minlength=12)[:, None, None]
    o = {k: (v / nd).astype("f4") for k, v in faces.sum.items()}
    p, h = [get("Amon", v)[v].sel(time=str(year)) for v in ("pr", "hfls")]
    o["P"] = to_nodes(p.values, p.lat.values, p.lon.values, d).astype("f4")
    o["E"] = (to_nodes(h.values, h.lat.values, h.lon.values, d) / LV).astype("f4")
    np.savez(out, **o)


if __name__ == "__main__":
    k, K = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    cat = cmip6_catalogue(["hus", "ua", "va", "pr", "hfls"], ["day", "Amon"], list(PERIOD))
    jobs = [
        (m, e, y0 + i)
        for i in range(30)
        for e, y0 in PERIOD.items()
        for m in (MODELS_245 if e == "ssp245" else MODELS)
    ]
    for j in jobs[k::K]:
        try:
            one_year(cat, *j)
            print(*j, "done", flush=True)
        except Exception as x:
            print(*j, "failed", repr(x)[:150], flush=True)
