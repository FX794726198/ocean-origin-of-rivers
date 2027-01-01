"""Ocean tagging of atmospheric vapour on a latitude-longitude grid, in steady state for each calendar month.

Every cell exchanges vapour with its four neighbours through the separate eastward, westward, northward and southward monthly
fluxes. The vapour of a cell is well mixed. Evaporation from the sea carries the label of its ocean, evaporation from land the
annual mean composition of the precipitation that falls there. One sparse linear system per month is solved, and the composition
of land evaporation is iterated until it changes by less than 1e-4.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from settings import RE, data


class Grid:
    """Node grid of d degrees (rows from 90 N to 90 S, columns from 0 E) with land, ocean and drainage shares."""

    def __init__(self, d, drainage=None):
        z = np.load(data("drain025.npz")) if drainage is None else drainage
        la, lo = z["lat"], z["lon"]
        self.d, self.nj, self.ni = d, int(round(180 / d)) + 1, int(round(360 / d))
        self.lat, self.lon = np.linspace(90, -90, self.nj), np.arange(self.ni) * d
        n, s = np.clip(self.lat + d / 2, -90, 90), np.clip(self.lat - d / 2, -90, 90)
        band = RE**2 * np.deg2rad(d) * (np.sin(np.deg2rad(n)) - np.sin(np.deg2rad(s)))
        self.area = band[:, None] * np.ones((1, self.ni))  # m2
        j = np.clip(np.round((90 - la) / d + 1e-9).astype(int), 0, self.nj - 1)
        i = np.round((lo % 360) / d + 1e-9).astype(int) % self.ni
        J, I = np.meshgrid(j, i, indexing="ij")
        w = np.cos(np.deg2rad(la)).clip(1e-6)[:, None] * np.ones((1, len(lo)))

        def gather(m):
            o = np.zeros((self.nj, self.ni))
            np.add.at(o, (J, I), w * m)
            return o

        total = gather(np.ones_like(w))
        oc, oid, basin = z["oc"], z["oid"], z["basin"]
        self.ocean = (
            np.stack([gather(oid == k) for k in range(1, 5)], -1) / total[..., None]
        )  # share of each ocean
        self.sea = gather(oc) / total
        self.land = 1 - self.sea
        drain = np.stack([gather(~oc & (basin == k)) for k in range(1, 6)], -1)
        self.fdn = drain / np.maximum(drain.sum(-1, keepdims=True), 1e-9)
        self.label = self.ocean / np.maximum(self.ocean.sum(-1, keepdims=True), 1e-9)
        self.sel = (self.lat > -60)[:, None]  # without Antarctica
        self.index = np.arange(self.nj * self.ni).reshape(self.nj, self.ni)

    def factorize(self, v):
        """LU factors of the twelve monthly systems: outflow equals inflow plus evaporation."""
        g, E = self.index, np.maximum(v["E"], 0) * self.area
        out = []
        for m in range(12):
            row, col, val, inflow = [], [], [], np.zeros((self.nj, self.ni))

            def add(to, source, f, where):
                row.append(to.ravel()), col.append(source.ravel()), val.append(f.ravel())
                inflow[where] += f

            add(g, np.roll(g, 1, 1), np.roll(v["FXp"][m], 1, 1), slice(None))  # from the west
            add(g, np.roll(g, -1, 1), v["FXn"][m], slice(None))  # from the east
            add(g[:-1], g[1:], v["FYp"][m], slice(None, -1))  # from the south
            add(g[1:], g[:-1], v["FYn"][m], slice(1, None))  # from the north
            M = sp.csr_matrix(
                (np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(g.size,) * 2
            )
            out.append(sl.splu((sp.diags((inflow + E[m]).ravel() + 1e-3) - M).tocsc()))
        return out

    def vapour(self, lu, E, land_source):
        """Tagged vapour of each month for a given composition of land evaporation."""
        source = self.sea[..., None] * self.label + self.land[..., None] * land_source
        x = [lu[m].solve((E[m][..., None] * source).reshape(-1, 4)) for m in range(12)]
        return np.stack(x).reshape(12, self.nj, self.ni, 4)

    def solve(self, v, iterations=15, tolerance=1e-4):
        """Source shares of annual precipitation and annual runoff (kg/s) where precipitation exceeds evaporation."""
        P, E = np.maximum(v["P"], 0) * self.area, np.maximum(v["E"], 0) * self.area
        lu, S = self.factorize(v), np.full((self.nj, self.ni, 4), 0.25)
        for _ in range(iterations):
            x = self.vapour(lu, E, S)
            new = (x * P[..., None]).sum(0) / np.maximum(P.sum(0), 1e-9)[..., None]
            change, S = np.abs(new - S).max(), new
            if change < tolerance:
                break
        S = S / np.maximum(S.sum(-1, keepdims=True), 1e-9)
        runoff = np.maximum(P.mean(0) - E.mean(0), 0) * self.sel * (self.land > 0.5)
        return S, runoff


def mean_fluxes(files):
    """Mean of yearly files of monthly fluxes."""
    a = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            a[k] = a.get(k, 0) + z[k].astype("f8") / len(files)
    return a


def exchange(S, runoff, drainage, greenland):
    """River water by receiving (rows) and source ocean (columns), km3 per year."""
    from settings import KM3

    return np.einsum("ijd,ijk->dk", (runoff * ~greenland)[..., None] * drainage[..., :4], S) * KM3
