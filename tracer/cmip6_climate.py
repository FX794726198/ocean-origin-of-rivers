"""Monthly climate of the traced models on the 2.5 degree grid: air temperature, snowfall and sea-ice concentration.

Means of 1985-2014 and 2071-2100 from the public CMIP6 archive on Google Cloud. Writes raw/climate/<model>.npz and
raw/sea_ice/<model>.npz, which storage.py and arctic_evaporation.py read.
"""

import numpy as np

from cmip6_fluxes import to_nodes
from settings import MODELS, MODELS_ICE, PERIOD, cmip6_catalogue, member, open_cmip6, raw


def months(a, first):
    """Index of the 360 months from January of the first year, and their calendar month."""
    y = a.time.dt.year.values
    i = np.flatnonzero((y >= first) & (y < first + 30))
    return i, a.time.dt.month.values[i] - 1


def blocks(a, i):
    """Reads the selected months along the chunks of the store."""
    chunk, j = a.encoding["chunks"][0], i[0]
    while j <= i[-1]:
        k = min((j // chunk + 1) * chunk, i[-1] + 1, j + 240)
        yield j - i[0], k - i[0], a.isel(time=slice(j, k)).values.astype("f4")
        j = k


def atmosphere(cat, model):
    out = {}
    for e, first in PERIOD.items():
        for v in ("tas", "prsn"):
            ds = open_cmip6(cat, model, member(model), e, "Amon", v)
            if ds is None:
                continue
            a = ds[v]
            i, mo = months(a, first)
            total = np.zeros((12, 73, 144))
            for j, k, x in blocks(a, i):
                x[~(np.abs(x) < 1e10)] = 0
                np.add.at(total, mo[j:k], to_nodes(x, ds.lat.values, ds.lon.values, 2.5))
            out[f"{v}_{e}"] = (total / 30).astype("f4")
    np.savez(raw("climate", model + ".npz"), **out)


def sea_ice(cat, model):
    """Mean of all ocean-grid points that fall in each cell."""
    out = {}
    for e in ("historical", "ssp585"):
        c = cat[(cat.source_id == model) & (cat.variable_id == "siconc")].sort_values(
            "grid_label", ascending=False
        )
        ds = open_cmip6(c, model, member(model), e, "SImon", "siconc")
        name = {k.lower(): k for k in list(ds.coords) + list(ds.variables)}
        la = ds[next(name[k] for k in ("lat", "latitude", "nav_lat") if k in name)].values
        lo = ds[next(name[k] for k in ("lon", "longitude", "nav_lon") if k in name)].values
        if la.ndim == 1:
            lo, la = np.meshgrid(lo, la)
        ok = (np.isfinite(la) & np.isfinite(lo) & (abs(la) <= 90) & (abs(lo) <= 720)).ravel()
        la, lo = np.where(ok, la.ravel(), 0), np.where(ok, lo.ravel(), 0)
        g = np.clip(np.round((90 - la) / 2.5 + 1e-9).astype(int), 0, 72) * 144
        g = g + np.round((lo % 360) / 2.5 + 1e-9).astype(int) % 144
        total, count = np.zeros((12, 73 * 144)), np.zeros((12, 73 * 144))
        i, mo = months(ds["siconc"], PERIOD[e])
        for j, k, x in blocks(ds["siconc"], i):
            for m, z in zip(mo[j:k], x.reshape(k - j, -1)):
                s = ok & np.isfinite(z) & (abs(z) <= 101)
                total[m] += np.bincount(g[s], z[s], 73 * 144)
                count[m] += np.bincount(g[s], minlength=73 * 144)
        r = np.where(count > 0, total / np.maximum(count, 1), np.nan).reshape(12, 73, 144)
        out[e] = (r / (100 if np.nanmax(r) > 1.5 else 1)).astype("f4")
    np.savez_compressed(raw("sea_ice", model + ".npz"), **out)


if __name__ == "__main__":
    cat = cmip6_catalogue(["tas", "prsn", "siconc"], ["Amon", "SImon"], list(PERIOD))
    for m in MODELS:
        atmosphere(cat, m)
        if m in MODELS_ICE:
            sea_ice(cat, m)
        print(m, "done", flush=True)
