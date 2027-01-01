"""Test of the assumption that a river carries the annual mean composition of the precipitation on its basin.

    python storage.py model experiment

The tags are solved again with a snow pack and a soil store in every land cell, which pass the precipitation of one month on to
the evaporation and runoff of later months. Needs raw/fluxes/ and raw/climate/. Writes raw/storage/<model>_<experiment>.npz with
the runoff of each cell by source ocean for each treatment:

annual    runoff and land evaporation have the annual mean composition of precipitation (as in the main analysis)
month     runoff has the composition of the precipitation in months when it exceeds evaporation, without storage
mixed150  snow and a well-mixed soil store of 150 mm, which spills when it is full
mixed500  the same with 500 mm
new150    a soil store of 150 mm that fills first, all further water runs off without mixing
"""

import glob
import sys

import numpy as np
from scipy.special import erf

from settings import DAYS, raw
from tagging import Grid, mean_fluxes

WEIGHT = (DAYS / DAYS.sum())[:, None, None]


def melt(t, sigma=5.0, factor=4.0):
    """Potential snow melt (mm per day) from positive degree days; t in deg C with a spread of sigma within the month."""
    z = t / (sigma * np.sqrt(2))
    return factor * (sigma / np.sqrt(2 * np.pi) * np.exp(-(z**2)) + t / 2 * (1 + erf(z)))


def snowfall(P, t):
    """Snowfall where a model does not provide it, from monthly temperature (K)."""
    return P * 0.5 * (1 - erf((t - 273.15 - 1) / (4 * np.sqrt(2))))


def land(P, E, snow, t, p, mode, capacity, state=None, steps=3, years=12):
    """Runs the stores to a repeating year. P, E and snow in mm per day (12, cells), p the composition of precipitation."""
    n, snow, dt = P.shape[1], np.minimum(snow, P), DAYS / steps
    if state is None:
        pack, pack_k, soil = np.zeros((n, 1)), np.zeros((n, 4)), np.full((n, 1), capacity)
        soil_k = soil * (p * P[..., None]).sum(0) / np.maximum(P.sum(0), 1e-9)[:, None]
    else:
        pack, pack_k, soil, soil_k = [a.copy() for a in state]
    for _ in range(years):
        Qk, Ek = np.zeros((12, n, 4)), np.zeros((12, n, 4))
        for m in np.repeat(np.arange(12), steps):
            d = dt[m]
            fall, rain, e = snow[m][:, None] * d, (P[m] - snow[m])[:, None] * d, E[m][:, None] * d
            pack, pack_k = pack + fall, pack_k + fall * p[m]
            a = np.where(
                t[m][:, None] < 0, np.minimum(e, pack), 0
            )  # evaporation takes snow first in months below freezing
            ek = a * pack_k / np.maximum(pack, 1e-9)
            pack, pack_k, e = pack - a, pack_k - ek, e - a
            w = np.minimum(melt(t[m])[:, None] * d, pack)
            wk = w * pack_k / np.maximum(pack, 1e-9)
            pack, pack_k = pack - w, pack_k - wk
            new, new_k = rain + w, rain * p[m] + wk
            if mode == "mixed":
                soil, soil_k = soil + new, soil_k + new_k
                c, b = soil_k / np.maximum(soil, 1e-9), np.minimum(e, soil)
                soil, soil_k, ek = soil - b, soil_k - b * c, ek + b * c
                q = np.maximum(soil - capacity, 0)
                qk = q * c
                soil, soil_k = soil - q, soil_k - qk
            else:
                c, b = soil_k / np.maximum(soil, 1e-9), np.minimum(e, soil)
                soil, soil_k, ek = soil - b, soil_k - b * c, ek + b * c
                fill, c = np.minimum(new, capacity - soil), new_k / np.maximum(new, 1e-9)
                soil, soil_k, qk = soil + fill, soil_k + fill * c, (new - fill) * c
            Qk[m] += qk
            Ek[m] += ek
        pack = np.minimum(pack, 3000)  # permanent snow
        pack_k = pack_k * np.minimum(1, 3000 / np.maximum(pack_k.sum(1, keepdims=True), 1e-9))
    return Qk, Ek, (pack, pack_k, soil, soil_k)


def run(g, v, mode, capacity=150.0, snow=None, t=None, lu=None, iterations=45):
    """Runoff of each cell by source ocean (kg/s). Annual runoff is always precipitation minus evaporation."""
    lu = lu or g.factorize(v)
    P, E = np.maximum(v["P"], 0) * g.area, np.maximum(v["E"], 0) * g.area
    P_year, runoff = (P * WEIGHT).sum(0), np.maximum(((P - E) * WEIGHT).sum(0), 0)
    on_land, to_mm = (g.land > 0.02).ravel(), 86400 / g.area
    pick = lambda a: a.reshape(12, -1)[:, on_land]
    source, state, before = np.full((12, g.nj, g.ni, 4), 0.25), None, 0
    for i in range(iterations):
        x = []
        for m in range(12):
            s = g.sea[..., None] * g.label + g.land[..., None] * source[m]
            x.append(lu[m].solve((E[m][..., None] * s).reshape(-1, 4)).reshape(g.nj, g.ni, 4))
        x = np.stack(x)
        x = x / np.maximum(x.sum(-1, keepdims=True), 1e-9)
        S = (x * (P * WEIGHT)[..., None]).sum(0) / np.maximum(P_year, 1e-9)[..., None]
        if mode == "annual":
            source, out = np.repeat(S[None], 12, 0), runoff[..., None] * S
        elif mode == "month":
            q = np.maximum(P - E, 0) * WEIGHT
            source = x
            out = (q[..., None] * x).sum(0) / np.maximum(q.sum(0), 1e-9)[..., None] * runoff[..., None]
        else:
            p = x.reshape(12, -1, 4)[:, on_land]
            args = pick(P * to_mm), pick(E * to_mm), pick(np.maximum(snow, 0) * 86400), pick(t - 273.15), p
            Qk, Ek, state = land(*args, mode, capacity, state, years=4 if i else 12)
            c, none = Ek / np.maximum(Ek.sum(-1, keepdims=True), 1e-9), Ek.sum(-1) < 1e-6
            c[none] = p[none]
            source = source.reshape(12, -1, 4).copy()
            source[:, on_land] = c
            source = source.reshape(12, g.nj, g.ni, 4)
            q, out = Qk.sum(0), np.zeros((g.nj * g.ni, 4))
            out[on_land] = q / np.maximum(q.sum(1, keepdims=True), 1e-9) * runoff.ravel()[on_land][:, None]
            out = out.reshape(g.nj, g.ni, 4)
            out = np.where((out.sum(-1) <= 0)[..., None], runoff[..., None] * S, out)
        out = out * (g.sel & (g.land > 0.5))[..., None]
        total = out.sum((0, 1)) / out.sum()
        if np.abs(total - before).max() < 2e-5 and i > 2:
            break
        before = total
    return out


if __name__ == "__main__":
    model, experiment = sys.argv[1:3]
    grid, v = Grid(2.5), mean_fluxes(sorted(glob.glob(raw("fluxes", f"{model}_{experiment}_*.npz"))))
    c, P = np.load(raw("climate", model + ".npz")), np.maximum(v["P"], 0)
    t = c["tas_" + experiment].astype(float)
    given = all("prsn_" + k[4:] in c.files for k in c.files if k.startswith("tas_"))
    snow = np.minimum(c["prsn_" + experiment].astype(float) if given else snowfall(P, t), P)
    lu, out = grid.factorize(v), {}
    for name, mode, capacity in [
        ("annual", "annual", 0),
        ("month", "month", 0),
        ("mixed150", "mixed", 150.0),
        ("mixed500", "mixed", 500.0),
        ("new150", "new", 150.0),
    ]:
        out[name] = run(grid, v, mode, capacity, snow, t, lu).astype("f4")
        print(model, experiment, name, flush=True)
    np.savez(raw("storage", f"{model}_{experiment}.npz"), **out)
