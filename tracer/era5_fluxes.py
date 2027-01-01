"""Monthly vapour fluxes of ERA5 on a 1 degree grid, from hourly fields sampled at random times.

    python era5_fluxes.py block [hours per month] [first year] [last year]

The manuscript uses blocks 0 to 7 with 24 sampled hours per calendar month and block for 1991-2020. Streams from the public ERA5
archive on Google Cloud. Writes raw/era5/<first>_<last>_<block>.npz.
"""

import concurrent.futures as cf
import datetime as dt
import sys
import threading

import gcsfs
import numpy as np
import zarr

from settings import ERA5_STORE, RE, raw

NAMES = {
    "FE": "vertical_integral_of_eastward_water_vapour_flux",
    "FN": "vertical_integral_of_northward_water_vapour_flux",
    "E": "mean_evaporation_rate",
    "P": "mean_total_precipitation_rate",
}


def sample(block, per_month, first, last):
    """Calendar month and hour index (since 1900) of each sampled field."""
    rng = np.random.default_rng(100 + block)
    jobs = []
    for m in range(12):
        for _ in range(per_month):
            y, d, h = int(rng.integers(first, last + 1)), int(1 + rng.integers(28)), int(rng.integers(24))
            t = dt.datetime(y, m + 1, d, h) - dt.datetime(1900, 1, 1)
            jobs.append((m, int(t.total_seconds() // 3600)))
    return jobs


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    block, per_month, first, last = a + [0, 24, 1991, 2020][len(a) :]
    store = zarr.open_group(gcsfs.GCSFileSystem(token="anon").get_mapper(ERA5_STORE), mode="r")
    lat, dl = 90 - 0.25 * np.arange(721), np.deg2rad(0.25)
    n, s = np.minimum(lat + 0.125, 90), np.maximum(lat - 0.125, -90)
    area = (RE**2 * dl * (np.sin(np.deg2rad(n)) - np.sin(np.deg2rad(s))))[:720, None]
    face = (RE * np.cos(np.deg2rad(0.5 * (lat[3:720:4] + lat[4:721:4]))) * dl)[:, None]
    total = {k: np.zeros((12, 180, 360)) for k in ("FXp", "FXn", "FYp", "FYn", "E", "P")}
    count, lock = np.zeros(12), threading.Lock()
    cells = lambda x: x.reshape(180, 4, 360, 4).sum((1, 3))

    def add(job):
        m, i = job
        r = {k: np.nan_to_num(np.asarray(store[v][i], "f4")) for k, v in NAMES.items()}
        x = 0.5 * (r["FE"][:720, 3::4] + np.roll(r["FE"], -1, 1)[:720, 3::4])
        x = (x * RE * dl).reshape(180, 4, 360).sum(1)  # eastward through the eastern face (kg/s)
        y = 0.5 * (r["FN"][3:720:4] + r["FN"][4:721:4])
        y = (y * face).reshape(180, 360, 4).sum(2)  # northward through the southern face
        e, p = cells(-r["E"][:720] * area), cells(r["P"][:720] * area)
        with lock:
            count[m] += 1
            for k, f in (("FXp", x), ("FXn", -x), ("FYp", y), ("FYn", -y)):
                total[k][m] += np.maximum(f, 0)
            total["E"][m] += e
            total["P"][m] += p

    with cf.ThreadPoolExecutor(6) as pool:
        list(pool.map(add, sample(block, per_month, first, last)))
    mean = {k: (v / count[:, None, None]).astype("f4") for k, v in total.items()}
    np.savez_compressed(raw("era5", f"{first}_{last}_{block}.npz"), **mean)
