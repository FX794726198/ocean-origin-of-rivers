"""Ocean tags of the climate models: source shares and runoff on the 2.5 degree grid, and river water by source and receiving ocean.

    python cmip6_tagging.py [model ...]

Needs the output of cmip6_fluxes.py and river_network.py. Writes raw/tagged/<model>_<experiment>.npz.
"""

import glob
import sys

import numpy as np

from settings import MODELS, PERIOD, data, raw
from tagging import Grid, exchange, mean_fluxes

if __name__ == "__main__":
    grid, greenland = Grid(2.5), np.load(data("greenland25.npz"))["gl"]
    F = np.load(raw("drainage25.npz"))["F"]
    for m in sys.argv[1:] or MODELS:
        for e in PERIOD:
            files = sorted(glob.glob(raw("fluxes", f"{m}_{e}_*.npz")))
            if not files:
                continue
            S, runoff = grid.solve(mean_fluxes(files))
            X = exchange(S, runoff, F, greenland)
            np.savez(raw("tagged", f"{m}_{e}.npz"), S=S, runoff=runoff, X=X, years=len(files))
            print(
                f"{m} {e}: {len(files)} years, {100 * (1 - np.trace(X) / X.sum()):.1f}% of river water enters another ocean"
            )
