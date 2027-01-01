"""Panels of the appendix figures."""

from vapour_river import *
import pandas as pd
from change_maps import ci

SI = None


def si():
    global SI
    if SI is None:
        SI = dict(np.load(M + "si.npz", allow_pickle=True))
    return SI


def sm(K):
    return dict(
        mis=100 * (1 - np.trace(K) / K.sum()),
        src=100 * np.diag(K) / K.sum(0),
        net=(K.sum(1) - K.sum(0)) / 31557,
    )


OBS = np.load(M + "obs.npz")["O"]
ow = lambda X: X / X.sum(1, keepdims=True) * OBS[:, None]
mn = lambda s: str(s).replace("-", "−")


def s1():  # drainage map
    F = fk.Fig(180, 88)
    ax, h = gmap(F, 10.5, 8, 169)
    b = dz()["basin"][:720].astype(int)
    o = dz()["oid"][:720].astype(int)
    im = np.ones((720, 1440, 4))
    for k in range(4):
        im[o == k + 1, :3] = mix(OC[K4[k]], 0.22)
    raster(ax, im, z=0.5, clip=None)
    im = np.ones((1440, 2880, 4))
    B = np.stack(
        [gaussian_filter(np.repeat(np.repeat((b == k).astype(float), 2, 0), 2, 1), 1.6) for k in range(1, 6)],
        -1,
    ).argmax(-1)
    cols = [mix(OC[k], 0.72) for k in K4] + [to_rgb("#c9c7c1")]
    for k in range(5):
        im[B == k, :3] = cols[k]
    raster(ax, im, z=2)
    rivers(ax, maxrank=5, w=(0.7, 0.3))
    coast(ax, 0.3)
    head(
        F, 10.5, 1.7, [(cols[i], OCN[K4[i]]) for i in range(4)] + [(cols[4], "No outlet to the ocean")], gap=6
    )
    return F


ROW = [
    ("ERA5, 1991–2020", "K_era"),
    ("ERA5, by river mouth", "K_mouth"),
    ("ERA5, two layers", "K_2l_3"),
    ("Particle tracking", "K_utrack"),
    ("ERA5, 2024", "K_era2024"),
    ("ERA5, 2025", "K_era2025"),
    ("CFSv2, 2024", "K_cfs2024"),
    ("CFSv2, 2025", "K_cfs2025"),
    ("CFSv2, 2026", "K_cfs2026"),
]


def cmX():
    z = np.load(M + "warm.npz", allow_pickle=True)
    X = z["A"].sum(2)
    return dict(X=X, ML=z["ML"]), np.array([ow(x) for x in X[:, 0]])


def s3():  # data sets and tracing methods
    S = si()
    t, K = cmX()
    F = fk.Fig(180, 71)
    x0 = 36
    w = (180 - x0 - 3 * 3.4) / 4
    y0 = 8
    h = 52
    n = len(ROW)
    for j, k in enumerate(K4):
        a = F.ax(x0 + j * (w + 3.4), y0, w, h)
        F.text(x0 + j * (w + 3.4), 3.4, OCN[k], fontsize=9, va="center")
        (
            F.letter(0 if j == 0 else x0 + j * (w + 3.4) - 4.6, 0.9, "abcd"[j])
            if j == 0
            else F.letter(x0 + j * (w + 3.4) - 4.0, 0.9, "abcd"[j])
        )
        for i, (l, q) in enumerate(ROW):
            a.scatter(
                sm(S[q])["net"][j],
                i,
                s=26 if i == 0 else 20,
                color=OC[k] if i == 0 else mix(OC[k], 0.62),
                ec="white",
                lw=0.4,
                zorder=3,
            )
        v = np.array([sm(q)["net"][j] for q in K])
        a.plot([v.min(), v.max()], [n, n], color=mix(OC[k], 0.62), lw=1.2, zorder=2)
        a.scatter(v.mean(), n, marker="D", s=20, color=mix(OC[k], 0.62), ec="white", lw=0.4, zorder=3)
        a.axvline(0, color=INK, lw=0.6, zorder=1)
        a.axvline(sm(S["K_era"])["net"][j], color=OC[k], lw=0.6, ls=(0, (2, 2)), zorder=1)
        a.set_ylim(n + 0.6, -0.6)
        a.set_xlim(-0.23, 0.23)
        a.set_xticks([-0.15, 0, 0.15])
        a.set_xticklabels(["−0.15", "0", "0.15"])
        a.set_yticks(range(n + 1))
        a.set_yticklabels([r[0] for r in ROW] + ["14 climate models"] if j == 0 else [])
        a.tick_params(axis="y", length=0)
    F.text(x0 + (180 - x0) / 2, 68.5, "Net river water received (Sv)", fontsize=9, ha="center", va="center")
    return F


def s4():  # individual years
    S = si()
    y = S["yr"]
    F = fk.Fig(180, 50)
    cc = dict(era5="#8d9299", gpcp=OC["A"])
    for i, (x, key, yl, lim, tk) in enumerate(
        (
            (14, "share", "Entering another\nocean (%)", (33, 47), [35, 40, 45]),
            (105.5, "net", "Indian Ocean net river\nwater received (Sv)", (-0.3, 0), [-0.3, -0.2, -0.1, 0]),
        )
    ):
        a = F.ax(x, 7.5, 74.5, 32.5)
        F.letter(0 if i == 0 else 91.2, 0.8, "ab"[i])
        for k in cc:
            v = S[f"{key}_{k}"]
            v = v if v.ndim == 1 else v[:, 2]
            a.plot(y, v, color=cc[k], lw=1, marker="o", ms=2.6, mec="white", mew=0.3)
            a.axhline(v.mean(), color=cc[k], lw=0.7, ls=(0, (3, 2)))
        a.set_xlim(1977.5, 2023.5)
        a.set_xticks([1980, 1990, 2000, 2010, 2020])
        a.set_ylim(*lim)
        a.set_yticks(tk)
        a.set_yticklabels([mn(q) for q in tk])
        a.set_ylabel(yl, labelpad=2, linespacing=1.05)
        a.set_xlabel("Year", labelpad=1.5)
    head(F, 14, 1.7, [(cc["era5"], "ERA5 precipitation"), (cc["gpcp"], "Observed precipitation")])
    return F


def s5():  # climate models against ERA5 for 1985–2014
    S = si()
    t, K = cmX()
    E = S["K_era"] / 1e3
    m = K.mean(0) / 1e3
    F = fk.Fig(180, 74)
    a = F.ax(13, 8, 54, 54)
    F.letter(0, 0.6, "a")
    head(F, 13, 1.7, [(OC[k], OCN[k]) for k in K4], gap=2.4, sw=2.6)
    a.plot([0.02, 30], [0.02, 30], color=MUTE, lw=0.6, ls=(0, (3, 2)))
    for i in range(4):
        for j in range(4):
            if E[i, j] < 0.02:
                continue
            lo, hi = K[:, i, j].min() / 1e3, K[:, i, j].max() / 1e3
            a.plot([E[i, j]] * 2, [max(lo, 0.021), hi], color=mix(OC[K4[j]], 0.5), lw=0.8, zorder=2)
            a.scatter(
                E[i, j],
                m[i, j],
                s=24,
                marker="o" if i == j else "D",
                color=OC[K4[j]],
                ec="white",
                lw=0.4,
                zorder=3,
            )
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.02, 30)
    a.set_ylim(0.02, 30)
    T = [0.1, 1, 10]
    a.set_xticks(T)
    a.set_xticklabels(["0.1", "1", "10"])
    a.set_yticks(T)
    a.set_yticklabels(["0.1", "1", "10"])
    a.minorticks_off()
    a.set_xlabel("ERA5 (10$^3$ km$^3$ yr$^{-1}$)", labelpad=1.5)
    a.set_ylabel("Climate models (10$^3$ km$^3$ yr$^{-1}$)", labelpad=1)
    b = F.ax(111, 8, 64, 54)
    F.letter(80, 0.6, "b")
    ML = [str(x) for x in t["ML"]]
    o = np.argsort([sm(q)["mis"] for q in K])
    for r, i in enumerate(o):
        q = sm(K[i])["net"]
        b.axhline(r, color="#e6e6e6", lw=0.4, zorder=0)
        for j, k in enumerate(K4):
            b.scatter(q[j], r, s=17, color=OC[k], ec="white", lw=0.35, zorder=3)
    q = sm(S["K_era"])["net"]
    b.axvline(0, color=INK, lw=0.6)
    for j, k in enumerate(K4):
        b.axvline(q[j], color=OC[k], lw=0.9, ls=(0, (2, 1.6)), zorder=1)
    b.set_ylim(13.6, -0.6)
    b.set_yticks(range(14))
    b.set_yticklabels([ML[i] for i in o], fontsize=8.5)
    b.tick_params(axis="y", length=0)
    b.set_xlim(-0.22, 0.2)
    b.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    b.set_xticklabels(["−0.2", "−0.1", "0", "0.1", "0.2"])
    b.set_xlabel("Net river water received (Sv)", labelpad=1.5)
    return F


def share(X):
    return 100 * (1 - np.trace(X) / X.sum())


def s6():  # each model, both scenarios, both grids, own runoff
    z = np.load(M + "warm.npz", allow_pickle=True)
    X = z["X14"]
    ML = [str(x) for x in z["ML"]]
    q3 = np.load(M + "fig3.npz", allow_pickle=True)
    S = np.array([[share(x) if np.isfinite(x).all() else np.nan for x in y] for y in X])
    o = np.argsort(S[:, 2] - S[:, 0])[::-1]
    F = fk.Fig(180, 78)
    y0 = 8
    h = 56
    a = F.ax(31, y0, 58, h)
    F.letter(0, 0.6, "a")
    c4, c8 = "#d08a5c", CROSS
    for r, i in enumerate(o):
        a.plot([S[i, 0], S[i, 2]], [r, r], color="#cfcfcf", lw=1, zorder=1)
        a.scatter(S[i, 0], r, s=20, color=INK, ec="white", lw=0.4, zorder=3)
        a.scatter(S[i, 2], r, s=20, color=c8, ec="white", lw=0.4, zorder=3)
        if np.isfinite(S[i, 1]):
            a.scatter(S[i, 1], r, s=20, color=c4, ec="white", lw=0.4, zorder=3)
    a.set_yticks(range(14))
    a.set_yticklabels([ML[i] for i in o])
    a.set_ylim(13.6, -0.6)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("River water entering another ocean (%)", labelpad=1.5)
    head(F, 31, 1.7, [(INK, "1985–2014"), (c4, "2071–2100, middle"), (c8, "high")], gap=2.6, sw=2.6)
    b = F.ax(121, y0, 56, h)
    F.letter(103, 0.6, "b")
    x = dict(zip(ML, q3["RB_main"][:, 0]))
    b.plot([-1, 8], [-1, 8], color=MUTE, lw=0.6, ls=(0, (3, 2)))
    b.axhline(0, color=HAIR, lw=0.5)
    b.axvline(0, color=HAIR, lw=0.5)
    own = pd.read_csv(M + "ens585own.csv").set_index("m").dG
    e39 = pd.read_csv(M + "ens585.csv").set_index("m").dG
    f = dict(zip([str(m) for m in q3["m125"]], q3["RB_f125"][:, 0]))
    for d, mk, c in ((e39, "s", "#4a9c8f"), (own, "D", "#b08d3c"), (f, "o", STAY)):
        k = [m for m in ML if m in d and np.isfinite(d[m])]
        b.scatter(
            [x[m] for m in k], [d[m] for m in k], s=20, marker=mk, color=c, ec="white", lw=0.4, zorder=3
        )
    head(
        F,
        107 + 4,
        1.7,
        [(STAY, "Finer grid"), ("#b08d3c", "Own runoff"), ("#4a9c8f", "Fixed sources")],
        gap=2.4,
        sw=2.6,
    )
    b.set_xlim(-0.5, 8)
    b.set_ylim(-0.5, 8)
    tk = [0, 2, 4, 6, 8]
    b.set_xticks(tk)
    b.set_yticks(tk)
    b.set_xlabel("Change in share, main estimate (%)", labelpad=1.5)
    b.set_ylabel("Change in share, alternative (%)", labelpad=1.5)
    return F


def sto():  # runoff timing, storage on land, two vapour layers
    q = np.load(M + "fig3.npz", allow_pickle=True)
    R = [
        ("main", "Annual runoff (main)"),
        ("month", "Monthly runoff"),
        ("mixed150", "Storage, 150 mm"),
        ("mixed500", "Storage, 500 mm"),
        ("new150", "Storage, new water first"),
        ("two", "Two vapour layers"),
    ]
    R = [r for r in R if "RB_" + r[0] in q.files]
    F = fk.Fig(180, 58)
    x0 = 40
    w = (180 - x0 - 8) / 3
    for j, (c, t, col, lim, tk) in enumerate(
        (
            (0, "All rivers", CROSS, (-0.6, 7.4), [0, 2, 4, 6]),
            (3, "Atlantic rivers", OC["A"], (-1.2, 11.6), [0, 3, 6, 9]),
            (4, "Arctic rivers", OC["R"], (-6.2, 0.8), [-6, -4, -2, 0]),
        )
    ):
        x = x0 + j * (w + 4)
        a = F.ax(x, 8, w, 39)
        F.letter(0 if j == 0 else x - 4.2, 0.9, "abc"[j])
        F.text(x, 3.4, t, fontsize=9, va="center")
        for r, (k, l) in enumerate(R):
            v = q["RB_" + k][:, c]
            m, lo, hi = ci(v)
            a.scatter(v, np.full(len(v), r) - 0.26, marker="|", s=20, color=mix(col, 0.65), lw=0.6, zorder=2)
            a.plot([lo, hi], [r + 0.12] * 2, color=INK, lw=1.3, zorder=3)
            a.scatter(m, r + 0.12, marker="D", s=22, color=INK, ec="white", lw=0.5, zorder=4)
        a.axvline(0, color=INK, lw=0.6)
        a.set_ylim(len(R) - 0.4, -0.7)
        a.set_yticks(range(len(R)))
        a.set_yticklabels([l for _, l in R] if j == 0 else [])
        a.tick_params(axis="y", length=0)
        a.set_xlim(*lim)
        a.set_xticks(tk)
        a.set_xticklabels([mn(t_) for t_ in tk])
    F.text(
        x0 + (180 - x0) / 2,
        55.5,
        "Change in share of river water from another ocean (%)",
        fontsize=9,
        ha="center",
        va="center",
    )
    return F


LIM = {
    "dG": ((-0.4, 8), [0, 2, 4, 6, 8]),
    "dA": ((-0.5, 10), [0, 2, 4, 6, 8, 10]),
    "dR": ((-5, 0.25), [-4, -2, 0]),
}
NAME = {
    "classic": "CLASSIC",
    "cwatm": "CWatM",
    "elm-eca": "ELM-ECA",
    "h08": "H08",
    "jules-es-vn6p3": "JULES-ES",
    "jules-w2": "JULES-W2",
    "lpjml5-7-10-fire": "LPJmL",
    "lpx-bern": "LPX-Bern",
    "miroc-integ-land": "MIROC-INTEG",
    "visit": "VISIT",
    "watergap2-2e": "WaterGAP2",
}


def beads(a, y, v, c, lab=None):
    """one row of model points with mean and 95% interval"""
    o = np.argsort(v)
    j = np.zeros(len(v))
    j[o] = np.tile([-0.13, 0, 0.13], 9)[: len(v)]
    a.scatter(v, y + j, s=11, color=mix(c, 0.42), lw=0, zorder=2)
    m, l, u = ci(v)
    a.plot([l, u], [y, y], color=INK, lw=1.3, zorder=3)
    a.scatter(m, y, marker="D", s=24, color=mix(c, 0.75, "#33404c"), ec="white", lw=0.5, zorder=4)


def parts():  # parts of the change and projection from the ERA5 exchange
    D = np.load(M + "dec.npz", allow_pickle=True)["dec"]
    X = np.load(M + "warm.npz", allow_pickle=True)["X14"]
    K = np.load(M + "obs.npz")["K"]
    h, f = X[:, 0], X[:, 2]
    E = K[None] * f / h
    s = lambda A: 100 * (1 - np.trace(A, axis1=-2, axis2=-1) / A.sum((-2, -1)))
    r = lambda A, i: 100 * (1 - A[..., i, i] / A[..., i, :].sum(-1))
    F = fk.Fig(180, 66)
    G = (
        ("All rivers", CROSS, (4, 5), s(f) - s(h), s(E) - s(K)),
        ("Atlantic rivers", OC["A"], (6, 7), r(f, 0) - r(h, 0), r(E, 0) - r(K, 0)),
        ("Arctic rivers", OC["R"], (18, 19), r(f, 3) - r(h, 3), r(E, 3) - r(K, 3)),
    )
    x0 = 43
    w = (180 - x0 - 1 - 2 * 6) / 3
    for i, (n, c, (p, q), t, e) in enumerate(G):
        a = F.ax(x0 + i * (w + 6), 7, w, 46)
        F.letter(0 if i == 0 else x0 + i * (w + 6) - 5, 0.4, "abc"[i])
        F.text(x0 + i * (w + 6), 2.6, n, fontsize=9, va="center")
        for y, v in enumerate((D[:, p], D[:, q], t, e)):
            beads(a, y, v, c)
        a.axvline(0, color=INK, lw=0.6, zorder=1)
        a.axhline(2.5, color=HAIR, lw=0.5, ls=(0, (3, 2)))
        a.set_ylim(3.6, -0.6)
        a.set_yticks(range(4))
        a.set_yticklabels(
            (
                [
                    "Location of runoff",
                    "Source of vapour",
                    "Total change",
                    "Total change from\nthe ERA5 exchange",
                ]
                if i == 0
                else []
            ),
            linespacing=1.0,
        )
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        L = (
            ((-2.6, 7.4), [-2, 0, 2, 4, 6])
            if i == 0
            else ((-3, 11.5), [0, 4, 8]) if i == 1 else ((-5.2, 1.2), [-4, -2, 0])
        )
        a.set_xlim(*L[0])
        a.set_xticks(L[1])
        a.set_xticklabels([mn(q_) for q_ in L[1]])
    F.text(
        x0 + (180 - x0) / 2,
        63.4,
        "Change in share of river water from another ocean (%)",
        fontsize=9,
        ha="center",
        va="center",
    )
    return F


def seaice():  # sea-ice loss, Arctic evaporation and the source of Arctic river water
    d = pd.read_csv(M + "ice_models.csv")
    F = fk.Fig(180, 62)
    c = OC["R"]
    a = F.ax(43, 7, 50, 43)
    F.letter(0, 0.4, "a")
    for y, (k, n) in enumerate(
        (
            ("full", "All changes"),
            ("fixE", "All Arctic evap."),
            ("fixZ", "Ice-loss evap."),
            ("fixO", "Other evap."),
        )
    ):
        beads(a, y, d[k].values, c)
    a.axvline(0, color=INK, lw=0.6, zorder=1)
    a.set_ylim(3.6, -0.6)
    a.set_yticks(range(4))
    a.set_yticklabels(
        ["All changes", "Arctic evaporation held", "Ice-loss evaporation held", "Other evaporation held"]
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlim(-4.2, 2.4)
    a.set_xticks([-4, -2, 0, 2])
    a.set_xticklabels([mn(q) for q in (-4, -2, 0, 2)])
    a.set_xlabel("Change in share from\nother oceans (%)", labelpad=1.5, linespacing=1.05)
    x = -(d.ice1 - d.ice0)
    y = d.dE / 1e3
    z = 100 * (d.own1 / d.own0 - 1)
    for i, (u, v, lx, ly) in enumerate(
        (
            (x, y, "Loss of sea-ice\narea (10$^6$ km$^2$)", "Evaporation change\n(10$^3$ km$^3$ yr$^{-1}$)"),
            (
                y,
                z,
                "Evaporation change (10$^3$ km$^3$ yr$^{-1}$)",
                "Arctic water in Arctic\nrivers, change (%)",
            ),
        )
    ):
        X = 107 + i * 41
        a = F.ax(X + 1.5, 7, 28.5, 43) if i == 0 else F.ax(X + 2, 7, 29, 43)
        F.letter(X - 13 if i == 0 else X - 10.5, 0.4, "bc"[i])
        b = np.polyfit(u, v, 1)
        g = np.array([u.min(), u.max()])
        a.plot(g, np.polyval(b, g), color=mix(c, 0.7, "#33404c"), lw=1.4, zorder=2)
        a.scatter(u, v, s=20, color=c, ec="white", lw=0.5, zorder=3)
        a.set_xlabel(
            lx if i == 0 else "Evaporation change\n(10$^3$ km$^3$ yr$^{-1}$)", labelpad=1.5, linespacing=1.05
        )
        a.set_ylabel(ly, labelpad=1.5, linespacing=1.05)
        a.margins(0.08)
    return F
