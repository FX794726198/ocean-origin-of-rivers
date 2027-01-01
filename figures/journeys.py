"""Journeys of the additional river water from its source ocean to land and on to the sea."""

from rivers import *
from flows import OD
from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt

CONT = [
    "North America",
    "South America",
    "Europe",
    "Northern Asia",
    "Africa",
    "Southern and eastern Asia",
    "Oceania",
]
CS = [
    "North\nAmerica",
    "South\nAmerica",
    "Europe",
    "Northern\nAsia",
    "Africa",
    "Southern\nand eastern\nAsia",
    "Oceania",
]


def ci(v, seed=1):
    r = np.random.default_rng(seed)
    v = np.asarray(v)
    return v.mean(), *np.percentile(v[r.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5])


def journeys(ax):
    p = dict(np.load(M + "paths.npz"))
    N = len(p["src"])
    vo = np.r_[0, np.cumsum(p["vl"])]
    segs, cols = [], []
    pr = ax.projection
    rng = np.random.default_rng(0)
    for t in rng.permutation(N):
        a, b = p["vx"][vo[t] : vo[t + 1]], p["vy"][vo[t] : vo[t + 1]]
        q = pr.transform_points(PC, ((a + 180) % 360 - 180).astype(float), b.astype(float))[:, :2]
        q = np.r_[q[:-1:3], q[-1:]]
        n = len(q)
        s = np.stack([q[:-1], q[1:]], 1)
        ok = np.isfinite(s).all((1, 2)) & (np.abs(s[:, 0] - s[:, 1]).max(1) < 1.2e6)
        u = np.linspace(0, 1, n - 1)
        c = np.empty((n - 1, 4))
        c[:, :3] = np.array(to_rgb(OD[K4[p["src"][t]]]))
        c[:, 3] = 0.05 + 0.25 * u**1.2
        segs.append(s[ok])
        cols.append(c[ok])
    # drawn in shuffled blocks so that no ocean covers another
    for i in range(0, N, 400):
        ax.add_collection(
            LineCollection(
                np.concatenate(segs[i : i + 400]),
                colors=np.concatenate(cols[i : i + 400]),
                linewidths=0.55,
                zorder=3,
                transform=ax.transData,
                rasterized=True,
                capstyle="butt",
            ),
            autolim=False,
        )
    n = net()
    cnt = np.zeros((len(n["dn"]),))
    np.add.at(cnt, p["riv"], 1)
    rec = n["oc"].astype(int) - 1
    col = np.array([mix(OD[k], 0.86, "#33404c") for k in K4] + [(0, 0, 0)])
    sel = cnt > 0
    wd = np.clip(0.34 + 0.115 * cnt**0.55, 0.3, 4.2)
    draw(ax, col[np.clip(rec, 0, 4)], wd + 1.3, sel, z=4, alpha=0.9) if 0 else None
    rc = np.where(
        nile()[:, None],
        col[np.clip(rec, 0, 4)] * 0.42 + 0.58 * np.array(to_rgb("#f6f3ec")),
        col[np.clip(rec, 0, 4)],
    )
    draw(ax, rc, wd, sel, z=5, halo=[(1, 1, 1, 0.85), 0.9])
    return N, wd, cnt


def sankey(F, a, dA, nm):
    """a in mm coordinates; three stages: source ocean, continent, receiving ocean"""
    x0, x1 = a.get_xlim()
    H = abs(np.diff(a.get_ylim())[0])
    D = dA.mean(0).copy()
    for d in range(4):
        D[:, d, d] = 0
    D = np.clip(D, 0, None)
    D[D < 8] = 0
    cs = [3, 2, 0, 5, 4, 1]
    tot = D.sum()
    g = 2.6
    sc = (H - g * 5) / tot
    (H - tot * sc) / 3
    bw = 3.4
    yS = {}
    y = 0
    for s in [0, 1, 2, 3]:
        yS[s] = [y, y + D[:, :, s].sum() * sc]
        y = yS[s][1] + (H - tot * sc) / 3
    yR = {}
    y = 0
    for r in [3, 0, 1, 2]:
        yR[r] = [y, y + D[:, r].sum() * sc]
        y = yR[r][1] + (H - tot * sc) / 3
    yC = {}
    y = 0
    for c in cs:
        yC[c] = [y, y + D[c].sum() * sc]
        y = yC[c][1] + g
    xm = (x0 + x1) / 2
    BW = 27.0
    X = [x0, xm - BW / 2, x1 - bw]
    pS = {s: yS[s][0] for s in yS}
    pR = {r: yR[r][0] for r in yR}
    cin = {}
    cout = {}
    for c in cs:
        y = yC[c][0]
        for s in range(4):
            cin[c, s] = y
            y += D[c, :, s].sum() * sc
        y = yC[c][0]
        for r in [3, 0, 1, 2]:
            cout[c, r] = y
            y += D[c, r].sum() * sc

    def rib(xa, xb, ya, yb, h, c0, c1, al):
        t = np.linspace(0, 1, 90)
        u = t * t * (3 - 2 * t)
        xx = xa + (xb - xa) * t
        yy = ya + (yb - ya) * u
        a.add_patch(
            plt.Polygon(
                np.r_[np.c_[xx, yy], np.c_[xx, yy + h][::-1]],
                fc=(*to_rgb(c0), al),
                ec=(1, 1, 1, 0.55),
                lw=0.3,
                zorder=2,
            )
        )

    for s in range(4):
        for c in cs:
            h = D[c, :, s].sum() * sc
            if h > 0:
                rib(X[0] + bw, X[1], pS[s], cin[c, s], h, OD[K4[s]], OD[K4[s]], 0.62)
                pS[s] += h
    for c in cs:
        for r in [3, 0, 1, 2]:
            y = cout[c, r]
            for s in range(4):
                h = D[c, r, s] * sc
                if h > 0:
                    pass
            h = D[c, r].sum() * sc
            if h > 0:
                rib(X[1] + BW, X[2], y, pR[r], h, OD[K4[r]], OD[K4[r]], 0.62)
                pR[r] += h
    for s in range(4):
        a.add_patch(Rectangle((X[0], yS[s][0]), bw, yS[s][1] - yS[s][0], fc=OD[K4[s]], ec="none", zorder=4))
        m = np.mean(yS[s])
        v = D[:, :, s].sum()
        a.text(
            X[0] - 1.2,
            m,
            f"{OCN[K4[s]]}\n{v:,.0f}" if v > 100 else f"{OCN[K4[s]]}  {v:.0f}",
            ha="right",
            va="center",
            fontsize=8.5,
            linespacing=1.05,
            clip_on=False,
        )
    for r in range(4):
        a.add_patch(Rectangle((X[2], yR[r][0]), bw, yR[r][1] - yR[r][0], fc=OD[K4[r]], ec="none", zorder=4))
        m = np.mean(yR[r])
        v = D[:, r].sum()
        a.text(
            X[2] + bw + 1.2,
            m,
            f"{OCN[K4[r]]}\n{v:,.0f}",
            ha="left",
            va="center",
            fontsize=8.5,
            linespacing=1.05,
            clip_on=False,
        )
    for c in cs:
        h = yC[c][1] - yC[c][0]
        a.add_patch(Rectangle((X[1], yC[c][0]), BW, h, fc="#e9e5dc", ec="none", zorder=4))
        a.text(
            xm,
            np.mean(yC[c]),
            CONT[c].replace("Southern and eastern Asia", "Southern and\neastern Asia"),
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK,
            zorder=6,
            linespacing=1.0,
        )
    return D
