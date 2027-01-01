"""River mouths and receiving oceans from the HydroSHEDS 5 arcmin flow directions.

Needs hyd_glo_dir_5m.zip and hyd_glo_msk_5m.zip from https://www.hydrosheds.org in raw/hydrosheds/ and the output of
ocean_map.py. Writes raw/network5.npz (every 5 arcmin land cell with its mouth), raw/drainage025.npz (the network on the 0.25
degree grid, stored as data/drain025.npz) and raw/drainage25.npz (share of the land of each 2.5 degree cell that drains to each
ocean). accumulate() carries runoff down the network for the maps.
"""

import io
import zipfile

import numpy as np
from PIL import Image

from ocean_map import ocean_of
from settings import RE, raw
from tagging import Grid

Image.MAX_IMAGE_PIXELS = None
ROWS, COLS = 1680, 4320  # 84 N to 56 S
STEPS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # codes 1, 2, 4, ... 128


def hydrosheds(kind):
    z = zipfile.ZipFile(raw("hydrosheds", f"hyd_glo_{kind}_5m.zip"))
    name = [x for x in z.namelist() if x.endswith(".tif")][0]
    return np.array(Image.open(io.BytesIO(z.read(name))))


def route():
    """Follows the flow directions to the sea or to an inland sink."""
    direction, mask = hydrosheds("dir").ravel(), hydrosheds("msk").ravel()
    idx = np.flatnonzero(mask != 255)
    r, c = np.divmod(idx, COLS)
    di, dj = np.zeros(256, int), np.zeros(256, int)
    for k, (a, b) in enumerate(STEPS):
        di[1 << k], dj[1 << k] = a, b
    d = direction[idx]
    nxt = np.arange(ROWS * COLS)
    nxt[idx] = (r + di[d]) * COLS + (c + dj[d]) % COLS
    for _ in range(25):  # pointer doubling
        n2 = nxt[nxt]
        if (n2 == nxt).all():
            break
        nxt = n2
    end = nxt[idx]
    la, lo = 84 - (r + 0.5) / 12, -180 + (c + 0.5) / 12
    er, ec = np.divmod(end, COLS)
    ela, elo = 84 - (er + 0.5) / 12, -180 + (ec + 0.5) / 12
    oc = np.where(mask[end] == 3, 5, ocean_of(ela, elo))
    oc = np.where((ela > 34) & (ela < 49) & (elo > 45.5) & (elo < 56), 5, oc)  # Caspian Sea
    oc = np.where(
        (ela > 63) & (ela < 68) & (elo > 32) & (elo < 46) & (oc < 5), 4, oc
    )  # mouths on the White Sea
    h = np.deg2rad(1 / 24)
    A = RE**2 * 2 * h * (np.sin(np.deg2rad(la) + h) - np.sin(np.deg2rad(la) - h)) / 1e12  # 10^6 km2
    ter, inv = np.unique(end, return_inverse=True)
    n = len(ter)
    tla, tlo, toc = np.zeros(n), np.zeros(n), np.zeros(n, int)
    tla[inv], tlo[inv], toc[inv] = ela, elo, oc
    return dict(idx=idx, inv=inv.astype("i4"), oc=oc.astype("i1"), la=la.astype("f4"), lo=lo.astype("f4"), A=A, ter=ter,
                ar=np.bincount(inv, A), tla=tla, tlo=tlo, toc=toc.astype("i1"))  # fmt: skip


def to_quarter_degree(h, first):
    """Each 0.25 degree cell takes the mouth that drains the largest part of it."""
    node = (
        np.clip(np.round((90 - h["la"]) * 4).astype(int), 0, 720) * 1440
        + np.round((h["lo"] % 360) * 4).astype(int) % 1440
    )
    n = len(h["ter"])
    uk, ui = np.unique(node.astype("i8") * n + h["inv"], return_inverse=True)
    area = np.bincount(ui, h["A"])
    cell, mouth = uk // n, uk % n
    o = np.lexsort((area, cell))
    last = np.r_[cell[o][1:] != cell[o][:-1], True]
    best = -np.ones(721 * 1440, int)
    best[cell[o][last]] = mouth[o][last]
    best = best.reshape(721, 1440)
    hit = (best >= 0) & ~first["oc"]
    basin, outl = first["basin"].copy(), first["outl"].copy()
    basin[hit] = h["toc"][best[hit]]
    at = np.round((90 - h["tla"]) * 4).astype(int) * 1440 + np.round((h["tlo"] % 360) * 4).astype(int) % 1440
    outl[hit] = at[best[hit]]
    return (
        dict(lat=first["lat"], lon=first["lon"], oc=first["oc"], oid=first["oid"], basin=basin, outl=outl),
        best,
    )


def shares(h, d, fallback):
    """Share of the land of each cell on a node grid of d degrees that drains to each ocean (1 to 4) or inland (5)."""
    nj, ni = int(round(180 / d)) + 1, int(round(360 / d))
    g = np.clip(np.round((90 - h["la"]) / d + 1e-9).astype(int), 0, nj - 1) * ni
    g = g + np.round((h["lo"] % 360) / d + 1e-9).astype(int) % ni
    a = np.bincount(g * 5 + h["oc"].astype(int) - 1, h["A"], minlength=nj * ni * 5).reshape(nj, ni, 5)
    t = a.sum(-1, keepdims=True)
    return np.where(t > 0, a / np.maximum(t, 1e-12), fallback)


def downstream(h):
    """Row of the next cell downstream of every land cell (a mouth points to itself) and the number of steps to the mouth."""
    d, idx, n = hydrosheds("dir").ravel()[h["idx"]], h["idx"], len(h["idx"])
    di, dj = np.zeros(256, int), np.zeros(256, int)
    for k, (a, b) in enumerate(STEPS):
        di[1 << k], dj[1 << k] = a, b
    r, c = np.divmod(idx, COLS)
    pos = np.full(ROWS * COLS, -1)
    pos[idx] = np.arange(n)
    g = (r + di[d]) * COLS + (c + dj[d]) % COLS
    nxt = np.where((pos[g] < 0) | (g == idx), np.arange(n), pos[g])
    steps, p = (nxt != np.arange(n)).astype(int), nxt.copy()
    for _ in range(16):
        steps, p = steps + steps[p], p[p]
    return nxt, steps


def accumulate(v, nxt, steps):
    """Sum of v over all cells upstream of each cell, from the longest path to the mouths."""
    q, order = v.astype(float).copy(), np.argsort(-steps, kind="stable")
    cut = np.r_[0, np.flatnonzero(np.diff(steps[order])) + 1, len(steps)]
    for a, b in zip(cut[:-1], cut[1:]):
        k = order[a:b]
        if steps[k[0]] == 0:
            break
        np.add.at(q, nxt[k], q[k])
    return q


if __name__ == "__main__":
    first = dict(np.load(raw("drainage_orography.npz")))
    h = route()
    np.savez_compressed(raw("network5.npz"), **h)
    quarter, mouth = to_quarter_degree(h, first)
    np.savez_compressed(raw("drainage025.npz"), mouth=mouth, **quarter)
    np.savez_compressed(raw("drainage25.npz"), F=shares(h, 2.5, Grid(2.5, first).fdn))
