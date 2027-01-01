"""Chord diagram of the exchange among oceans, and the river portraits of Figure 2."""

from rivers import *
import matplotlib.pyplot as plt

OD = OC


WQ = lambda Q: np.clip(0.05 + 0.112 * Q**0.40, 0.05, 3.6)


def chord(a, K, cols, gap=5.0, r0=1.0, w=0.085, pad=0.02):
    """each ocean has one arc: first the water it receives by rivers, then the water its vapour supplied; ribbons run from supply to receipt"""
    n = 4
    rec, sup = K.sum(1), K.sum(0)
    tot = (rec + sup).sum()
    sc = (360 - n * gap) / tot
    np.zeros(n)
    t = 90 + gap / 2
    order = [0, 3, 1, 2]
    pos = {}
    t = 128.0
    for k in order:
        pos[k] = (t, t - (sup[k]) * sc, t - (sup[k] + rec[k]) * sc)
        t = pos[k][2] - gap
    pt = lambda d, r: np.array([r * np.cos(np.deg2rad(d)), r * np.sin(np.deg2rad(d))])
    arc = lambda d0, d1, r, m=60: np.array([pt(d, r) for d in np.linspace(d0, d1, m)])
    ps = {k: pos[k][0] for k in order}
    pr = {k: pos[k][1] for k in order}
    seq = {k: [order[(order.index(k) + j) % 4] for j in range(4)] for k in order}
    S = {}
    Rr = {}
    for k in order:
        for d in [x for x in seq[k][1:]][::1] + [k]:
            S[(d, k)] = (ps[k], ps[k] - K[d, k] * sc)
            ps[k] -= K[d, k] * sc
    for d in order:
        for k in [d] + [x for x in seq[d][1:]][::1]:
            Rr[(d, k)] = (pr[d], pr[d] - K[d, k] * sc)
            pr[d] -= K[d, k] * sc
    ri = r0 - w - pad
    for (d, k), (a0, a1) in sorted(S.items(), key=lambda q: q[0][0] != q[0][1]):
        b0, b1 = Rr[(d, k)]
        if K[d, k] < 30:
            continue
        A0, B0 = arc(a0, a1, ri), arc(b0, b1, ri)
        c0 = 0.0 if d != k else 0.62
        _m0, _m1 = pt((a0 + a1) / 2, ri * c0), pt((b0 + b1) / 2, ri * c0)
        C = mpath.Path
        v = (
            [*A0, A0[-1] * 0.34, B0[0] * 0.34, B0[0], *B0[1:], B0[-1] * 0.34, A0[0] * 0.34, A0[0]]
            if d != k
            else [
                *A0,
                pt(a1, ri * 0.45),
                pt(b0, ri * 0.45),
                B0[0],
                *B0[1:],
                pt(b1, ri * 0.45),
                pt(a0, ri * 0.45),
                A0[0],
            ]
        )
        code = [1] + [2] * (len(A0) - 1) + [4, 4, 4] + [2] * (len(B0) - 1) + [4, 4, 4]
        a.add_patch(
            PathPatch(
                C(np.array(v), code),
                fc=cols[k],
                ec="white" if d != k else "none",
                lw=0.35 if d != k else 0,
                alpha=0.93 if d != k else 0.26,
                zorder=3 if d != k else 2,
            )
        )
    for k in order:
        for d0, d1, al in ((pos[k][0], pos[k][1], 1), (pos[k][1], pos[k][2], 1)):
            o, i = arc(d0, d1, r0), arc(d1, d0, r0 - w)
            a.add_patch(plt.Polygon(np.r_[o, i], fc=cols[k], ec="none", zorder=4))
        o, i = arc(pos[k][1], pos[k][2], r0), arc(pos[k][2], pos[k][1], r0 - w)
        a.add_patch(plt.Polygon(np.r_[o, i], fc="none", ec="white", hatch="//////", lw=0, zorder=5))
    return pos, sc
