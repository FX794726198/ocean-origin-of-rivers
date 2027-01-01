"""Evaporation over the Arctic Ocean and the Arctic source of river water.

    python arctic_evaporation.py model

The projected tags are solved again with evaporation from the Arctic Ocean returned to its present value: everywhere, only where
and when sea ice is lost (cover of at least 15% in 1985-2014 and a loss of at least 10% of the area), and only elsewhere. Winds,
precipitation and runoff stay as projected. Needs raw/fluxes/ and raw/sea_ice/. Writes raw/arctic/<model>.npz.
"""

import glob
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

from settings import DAYS, KM3, raw
from storage import run
from tagging import Grid, mean_fluxes


def fill(c):
    """Nearest value for cells without an ocean-grid point, across the date line."""
    for k in range(12):
        gap = np.isnan(c[k])
        i = distance_transform_edt(np.concatenate([gap] * 3, 1), return_distances=False, return_indices=True)
        near = np.concatenate([c[k]] * 3, 1)[i[0], i[1]][:, 144:288]
        c[k] = np.where(gap, near, c[k])
    return c


if __name__ == "__main__":
    model, g = sys.argv[1], Grid(2.5)
    now, later = [
        mean_fluxes(sorted(glob.glob(raw("fluxes", f"{model}_{e}_*.npz")))) for e in ("historical", "ssp585")
    ]
    z = np.load(raw("sea_ice", model + ".npz"))
    ice0, ice1 = [fill(z[e].astype(float)) for e in ("historical", "ssp585")]
    lost, arctic = (ice0 >= 0.15) & (ice0 - ice1 >= 0.10), g.ocean[..., 3]
    rise = (np.maximum(later["E"], 0) - np.maximum(now["E"], 0)) * g.area * arctic * KM3
    out = {"historical": run(g, now, "annual"), "ssp585": run(g, later, "annual")}
    out["rise"], out["rise_ice_loss"] = rise.sum((1, 2)), (rise * lost).sum((1, 2))  # km3 per year, by month
    runoff = out["ssp585"].sum(-1, keepdims=True)
    for name, where in (("all", np.ones_like(lost)), ("ice_loss", lost), ("elsewhere", ~lost)):
        w = arctic * where
        r = run(g, {**later, "E": later["E"] * (1 - w) + now["E"] * w}, "annual")
        out["present_evaporation_" + name] = r / np.maximum(r.sum(-1, keepdims=True), 1e-9) * runoff
    np.savez(raw("arctic", model + ".npz"), **{k: np.asarray(x, "f4") for k, x in out.items()})
    w = DAYS / DAYS.sum()
    print(
        f"{model}: Arctic evaporation {rise.sum((1, 2)) @ w:+.0f} km3 per year, {out['rise_ice_loss'] @ w:+.0f} where ice is lost"
    )
