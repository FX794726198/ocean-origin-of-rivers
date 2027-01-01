"""Ocean labels and a first drainage map on the 0.25 degree grid of ERA5.

Sea cells are assigned to the Atlantic (with the Mediterranean, Black and Baltic Seas), Pacific, Indian or Arctic Ocean (with
Hudson Bay). Land drains to an ocean or to an inland sink by a priority flood over the ERA5 orography. river_network.py replaces
this drainage by the HydroSHEDS network wherever that network has data. Writes raw/drainage_orography.npz.
"""

import heapq

import numpy as np
import xarray as xr
from scipy import ndimage as nd

from settings import ERA5_STORE, raw

# terminal lakes and dry basins (latitude, longitude)
SINKS = [
    (42, 51), (45, 60), (46.3, 74.5), (42.4, 77.3), (40, 90), (37, 95), (36.9, 100.2), (31.8, 89), (30.7, 90.6), (31, 86.5),
    (33.5, 82), (35, 88), (-28.5, 137.3), (-25, 138), (13, 14.2), (17, 18), (-20, 23.5), (-20.7, 25.7), (3.6, 36),
    (41, -112.5), (39.5, -118), (36.3, -116.8), (-18.6, -67), (-20.3, -67.6), (-24, -66.5), (-30.6, -62.6), (31.5, 35.5),
    (38.6, 43), (37.6, 45.4), (31, 61.3), (34.6, 54.5), (30.5, 58.5), (27.5, 59), (14, 40.3), (50.3, 92.8), (48, 93),
    (46, 99), (44.9, 82.9), (47.2, 87.3), (-18.8, 16.3), (25, -102), (27.5, 27), (24, 8), (22, -4), (26.5, 43), (20, 50),
    (42.5, 102), (43, 110),
]  # fmt: skip


def ocean_of(la, lo):
    """Ocean code (1 Atlantic, 2 Pacific, 3 Indian, 4 Arctic) of positions, longitude from -180 to 180."""
    o = np.zeros(la.shape, int)
    isthmus = np.interp(
        lo,
        [-105, -98, -94, -90, -87, -85, -83.5, -82, -80, -78.5, -77, -76],
        [23, 18, 17, 15.2, 14, 12, 10, 8.8, 8.6, 9.0, 7.5, 2],
    )
    atl = ((lo >= -70) & (lo < 20)) | ((lo >= -105) & (lo < -70) & (la > isthmus))
    atl |= (lo >= 20) & (lo < 42.5) & (la > 30.2) & (la < 66)
    pac = (lo < -69) | (lo >= 147) | ((lo >= 99) & (la > 0) & (lo < 147))
    pac |= ((lo >= 106) & (la > -7) & (la <= 0) & (lo < 147)) | ((lo >= 117) & (la > -8) & (la <= 0))
    pac &= ~atl
    ind = ~atl & ~pac & (lo >= 20) & (lo < 147) & (la < 31)
    red = (lo >= 32) & (lo < 44) & (la > 12) & (la < 30.2)
    ind |= red
    atl &= ~red
    o[atl], o[pac], o[ind] = 1, 2, 3
    o[(la > 66) | ((lo > -95) & (lo < -64.5) & (la > 51) & (la <= 66))] = 4
    o[(o == 0) & (la < 0)] = 3
    o[o == 0] = 2
    return o


def sea_mask(lsm, lake, la, lo):
    """World ocean and the marginal seas; the Caspian Sea and the Great Lakes are inland."""
    lab, _ = nd.label(lsm < 0.5, structure=np.ones((3, 3)))
    for i in range(lab.shape[0]):  # join across the date line
        a, b = lab[i, 0], lab[i, -1]
        if a and b and a != b:
            lab[lab == b] = a
    size = np.bincount(lab.ravel())
    size[0] = 0
    sea = lab == size.argmax()
    for k in np.argsort(size)[::-1][1:60]:
        if size[k] < 25:
            break
        m = lab == k
        y, x = la[m].mean(), lo[m].mean()
        caspian, great_lakes = (35 < y < 48) and (46 < x < 56), (41 < y < 50) and (-93 < x < -75)
        if not (caspian or great_lakes or lake[m].mean() > 0.5):
            sea |= m
    return sea


def flood(h, sea, oid, lsm, la, lo):
    """Spreads the label of each outlet upslope in order of elevation."""
    basin = np.where(sea, oid, 0)
    index = np.arange(h.size).reshape(h.shape)
    outlet = np.where(sea, index, -1).astype("i4")
    done = sea.copy()
    edge = sea & nd.binary_dilation(~sea, structure=np.ones((3, 3)))
    edge[:, [0, -1]] |= sea[:, [0, -1]]
    heap = [(-1e3, i, j) for i, j in np.argwhere(edge)]
    for y, x in SINKS:  # lowest cell near each sink
        i, j = int(round((90 - y) * 4)), int(round((x % 360) * 4)) % 1440
        j0 = max(j - 3, 0)
        w = np.where(done[i - 3 : i + 4, j0 : j + 4], 1e9, h[i - 3 : i + 4, j0 : j + 4])
        a, b = np.unravel_index(w.argmin(), w.shape)
        i, j = i - 3 + a, j0 + b
        basin[i, j], outlet[i, j], done[i, j] = 5, index[i, j], True
        heap.append((h[i, j], i, j))
    caspian = (lsm < 0.5) & (la > 35) & (la < 48) & (lo > 46) & (lo < 56) & ~sea
    for i, j in np.argwhere(caspian & ~done):
        basin[i, j], outlet[i, j], done[i, j] = 5, index[caspian].min(), True
        heap.append((-28.0, i, j))
    heapq.heapify(heap)
    while heap:
        e, i, j = heapq.heappop(heap)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, (j + dj) % 1440
                if (di or dj) and 0 <= a < 721 and not done[a, b]:
                    done[a, b], basin[a, b], outlet[a, b] = True, basin[i, j], outlet[i, j]
                    heapq.heappush(heap, (max(e, h[a, b]), a, b))
    return basin, outlet


if __name__ == "__main__":
    ds = xr.open_zarr("gs://" + ERA5_STORE, storage_options={"token": "anon"}, chunks=None, consolidated=None)
    get = lambda v: ds[v].sel(time="2000-01-01T00").values
    z, sd = get("geopotential_at_surface") / 9.80665, get("standard_deviation_of_orography")
    lsm, lake = get("land_sea_mask"), get("lake_cover")
    lat, lon = 90 - 0.25 * np.arange(721), 0.25 * np.arange(1440)
    LO, LA = np.meshgrid(np.where(lon > 180, lon - 360, lon), lat)
    sea = sea_mask(lsm, lake, LA, LO)
    oid = np.where(sea, ocean_of(LA, LO), 0)
    basin, outlet = flood(z - np.nan_to_num(sd), sea, oid, lsm, LA, LO)
    np.savez_compressed(
        raw("drainage_orography.npz"),
        lat=lat,
        lon=lon,
        oc=sea,
        oid=oid.astype("i1"),
        basin=basin.astype("i1"),
        outl=outlet,
    )
