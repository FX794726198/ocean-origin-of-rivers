"""Present ocean tags from ERA5 on the 1 degree grid.

    python era5_tagging.py [--reversed]

With --reversed all vapour fluxes change direction while precipitation, evaporation and rivers stay as they are (the test with
reversed winds, which uses blocks 0 to 6). Needs raw/era5/ and writes raw/era5_tagged.npz or raw/era5_tagged_reversed.npz.
"""

import glob
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from settings import data, raw
from tagging import mean_fluxes

NJ, NI = 180, 360
cells = lambda a: a.reshape(NJ, 4, NI, 4).sum((1, 3))


def factorize(v, E):
    """LU factors of one month; row a exchanges with row a + 1 through its southern face."""
    g, row, col, val, inflow = np.arange(NJ * NI).reshape(NJ, NI), [], [], [], np.zeros((NJ, NI))

    def add(to, source, f, where=slice(None)):
        row.append(to.ravel()), col.append(source.ravel()), val.append(f.ravel())
        inflow[where] += f

    add(g, np.roll(g, 1, 1), np.roll(v["FXp"], 1, 1))
    add(g, np.roll(g, -1, 1), v["FXn"])
    add(g[:-1], g[1:], v["FYp"][:-1], slice(None, -1))
    add(g[1:], g[:-1], v["FYn"][:-1], slice(1, None))
    M = sp.csr_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(g.size,) * 2)
    A = (sp.diags((inflow + E).ravel() + 1.0) - M).tocsc()
    return sl.splu(A, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0)


def solve(v, iterations=14, tolerance=1e-3):
    z = np.load(data("drain025.npz"))
    oid, oc, basin = [z[k][:720] for k in ("oid", "oc", "basin")]
    w = np.cos(np.deg2rad(z["lat"][:720]))[:, None] * np.ones((1, 1440)) + 1e-6
    total = cells(w)
    label = np.stack([cells(w * (oid == k)) for k in range(1, 5)], -1)
    label /= np.maximum(label.sum(-1, keepdims=True), 1e-9)
    sea = cells(w * oc) / total
    drain = np.stack([cells(w * (~oc & (basin == k))) for k in range(1, 6)], -1)
    drain /= np.maximum(drain.sum(-1, keepdims=True), 1e-9)
    P, E = np.maximum(v["P"], 0), np.maximum(v["E"], 0)
    lu = [factorize({k: v[k][m] for k in ("FXp", "FXn", "FYp", "FYn")}, E[m]) for m in range(12)]
    S = np.full((NJ, NI, 4), 0.25)
    for _ in range(iterations):
        num, source = np.zeros_like(S), sea[..., None] * label + (1 - sea)[..., None] * S
        for m in range(12):
            for k in range(4):
                num[..., k] += P[m] * lu[m].solve((E[m] * source[..., k]).ravel()).reshape(NJ, NI)
        new = num / np.maximum(num.sum(-1, keepdims=True), 1e-9)
        change, S = np.abs(new - S).max(), new
        if change < tolerance:
            break
    lat = 89.625 - np.arange(NJ)
    runoff = np.maximum(P.mean(0) - E.mean(0), 0) * (sea < 0.5) * (lat > -60)[:, None]  # kg/s
    return S, runoff, drain


if __name__ == "__main__":
    reverse, files = "--reversed" in sys.argv, sorted(glob.glob(raw("era5", "1991_2020_*.npz")))
    v, name = mean_fluxes(files[:7] if reverse else files), "era5_tagged.npz"
    if reverse:
        v["FXp"], v["FXn"], v["FYp"], v["FYn"] = v["FXn"], v["FXp"], v["FYn"], v["FYp"]
        name = "era5_tagged_reversed.npz"
    S, runoff, drain = solve(v)
    east, north = (v["FXp"] - v["FXn"]).mean(0), (v["FYp"] - v["FYn"]).mean(0)
    np.savez_compressed(raw(name), S=S.astype("f4"), runoff=runoff, drainage=drain, east=east, north=north)
    X = np.einsum("ijd,ijk->dk", runoff[..., None] * drain[..., :4], S)
    print(f"{100 * (1 - np.trace(X) / X.sum()):.1f}% of river water enters another ocean")
