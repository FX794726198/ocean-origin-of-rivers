"""Exchange matrices of river water among the four oceans, as one long table in river_accounting/exchange_matrices.csv."""

import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OCEANS = ["Atlantic", "Pacific", "Indian", "Arctic"]
ESTIMATES = {
    "K_mouth": "ERA5, observed discharge applied at each river mouth",
    "K_2l_c": "One tracer layer, 5.6 degree grid",
    "K_2l_3": "Two tracer layers",
    "K_2l_0": "Two tracer layers, no exchange",
    "K_2l_10": "Two tracer layers, tenfold exchange",
    "K_utrack": "Particle tracking",
    "K_era2024": "ERA5, 2024",
    "K_era2025": "ERA5, 2025",
    "K_cfs2024": "CFSv2, 2024",
    "K_cfs2025": "CFSv2, 2025",
    "K_cfs2026": "CFSv2, 2026",
    "K_rev": "Reversed winds, ERA5",
    "K_cfsrev2024": "Reversed winds, CFSv2, 2024",
    "K_cfsrev2025": "Reversed winds, CFSv2, 2025",
}


def load(name):
    return np.load(os.path.join(ROOT, "data", name + ".npz"), allow_pickle=True)


obs, other, warm = load("obs"), load("si"), load("warm")
rows = [("ERA5, main estimate", "1991-2020", obs["K"])]
rows += [(name, "", other[k]) for k, name in ESTIMATES.items()]
for m, x in zip(warm["ML"], warm["X14"]):
    for period, k in zip(("1985-2014", "2071-2100 SSP2-4.5", "2071-2100 SSP5-8.5"), x):
        if np.isfinite(k).all():
            rows.append((str(m), period, k))
with open(os.path.join(ROOT, "river_accounting", "exchange_matrices.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["estimate", "period", "receiving_ocean", "source_ocean", "river_water_km3_per_year"])
    for name, period, k in rows:
        for i, d in enumerate(OCEANS):
            for j, s in enumerate(OCEANS):
                w.writerow([name, period, d, s, f"{k[i, j]:.1f}"])
