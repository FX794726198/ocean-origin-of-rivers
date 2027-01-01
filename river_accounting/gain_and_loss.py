"""Origin of the river water gained and lost in 14 climate models, and the tests with the Amazon and the global total (Tables 2 and C.3).
Needs numpy and scipy."""

import os
import numpy as np, scipy.sparse as sp

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")
f = np.load(HERE + "model_runoff_and_source_25deg.npz")
w = np.load(HERE + "runoff_to_mouth_weights.npz")
W = sp.csr_matrix((w["data"].astype(float), w["indices"], w["indptr"]), shape=tuple(w["shape"]))
ocean = w["receiving_ocean"] - 1
n = np.arange(len(ocean))
amazon = int(w["amazon"])


def mouths(runoff, source):
    """river water at each mouth by source ocean (km3 per year)"""
    return W @ np.einsum("ijd,ijk->ijdk", runoff.astype(float), source.astype(float)).reshape(-1, 4)


def own_share(a):
    q = a.sum(1)
    return q, a[n, ocean] / np.maximum(q, 1e-12)


def compare(a0, a1):
    (q0, c0), (q1, c1) = own_share(a0), own_share(a1)
    own = np.where(q0 < 1e-9, c1, np.where(q1 < 1e-9, c0, 0.5 * (c0 + c1)))
    d = q1 - q0
    up = d > 0
    share = lambda q, c: 100 * (1 - (q * c).sum() / q.sum())
    return [
        d[up].sum(),
        100 * (d * (1 - own))[up].sum() / d[up].sum(),
        -d[~up].sum(),
        100 * (d * (1 - own))[~up].sum() / d[~up].sum(),
        share(q1, c1) - share(q0, c0),
    ]


def no_growth(a0, a1, fixed=None):
    """Future discharge with the global total of the present. The changes of all rivers on the larger side, gains or losses, shrink in
    proportion until gains equal losses. The change of a prescribed river stays as given."""
    (q0, _), (q1, _) = own_share(a0), own_share(a1)
    d = q1 - q0
    s = np.sign(d.sum())
    side = np.sign(d) == s
    if fixed is not None:
        side[fixed] = False
    q = q1.copy()
    q[side] = q0[side] + (1 - d.sum() / d[side].sum()) * d[side]
    mix = np.where(
        q1[:, None] > 1e-9, a1 / np.maximum(q1, 1e-12)[:, None], a0 / np.maximum(q0, 1e-12)[:, None]
    )
    return mix * q[:, None]


pairs = [
    [mouths(f["runoff_km3"][m, e], f["source_share"][m, e]) for e in (0, 1)] for m in range(len(f["models"]))
]
tests = (
    ("projected", None, False),
    ("Amazon held at present", 1.0, False),
    ("Amazon 6.5% higher", 1.0649, False),
    ("global discharge held at present", None, True),
    ("global discharge held at present, Amazon 6.5% higher", 1.0649, True),
)
for name, factor, flat in tests:
    rows = []
    for a0, a1 in pairs:
        a1 = a1.copy()
        if factor:
            a1[amazon] *= factor * a0[amazon].sum() / a1[amazon].sum()
        if flat:
            a1 = no_growth(a0, a1, amazon if factor else None)
        rows.append(compare(a0, a1))
    g, go, l, lo, s = np.mean(rows, 0)
    k = np.array(rows)
    print(
        f"{name}: gain {g:.0f} km3/yr, {go:.1f}% from another ocean; loss {l:.0f} km3/yr, {lo:.1f}%; difference {go-lo:.1f}% ({(k[:,1]>k[:,3]).sum()} of {len(k)}); rise in share {s:.2f}% ({(k[:,4]>0).sum()} of {len(k)})"
    )
