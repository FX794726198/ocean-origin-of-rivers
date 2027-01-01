"""Runoff, vapour flux and sources of the ERA5 tagging on the 1 degree grid."""

from style import *


def fields():
    z = np.load(M + "era1deg.npz")
    latc = 89.625 - np.arange(180)
    a = (
        6.371e6**2
        * np.deg2rad(1)
        * (np.sin(np.deg2rad(90.125 - np.arange(180))) - np.sin(np.deg2rad(89.125 - np.arange(180))))
    )[:, None]
    return dict(
        s=z["s"].astype(float),
        ro=z["ro"],
        qe=z["fe"] / 111.2e3,
        qn=z["fn"] / (111.2e3 * np.cos(np.deg2rad(latc)))[:, None, None],
        rm=z["ro"] / a * 86400 * 365 / np.maximum(z["fl"], 0.3),
        area=a,
        fl=z["fl"],
        fdn=z["fdn"],
        lat=latc,
        lon=np.arange(360) + 0.375,
    )


TR = [
    ("c", (6, -3.5), (46, -3.5), [10, 20, 30, 40], 0, 2),
    ("d", (86, 15), (124, 29.5), [90, 100, 110, 120], 2, 1),
    ("e", (-134, 49), (-60.5, 49), [-120, -100, -80], 1, 0),
]
