"""Figure 11: observed gains and losses since 1950 and their origin in 39 climate models."""

from common import *
from appendix_panels import si, mn
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import matplotlib.pyplot as plt


def fig():
    W, H = 180, 157
    F = fk.Fig(W, H)
    x0 = 8.6
    y = 6.6
    w = W - x0 - 0.6
    ax, h = gmap(F, x0, y, w, lab=True)
    seas2(ax, t=0.13, k=0.5, pal={q: mix(OD[q], 0.14) for q in K4}, deep=0.08)
    relief(ax, k=0.95)
    grid(ax, al=0.3)
    G = pd.read_csv(M + "gauges_matched.csv")
    p = "1980-2001_2002-2023"
    G = G[(G["used_" + p] == 1) & G["change_km3_per_year_" + p].notna()].copy()
    d = G["change_km3_per_year_" + p].values
    s = G["share_from_other_oceans_pct"].values / 100
    N = net()
    rt = root()
    ro = np.where((N["dn"] == np.arange(len(rt))) & (N["oc"] < 5))[0]
    val = np.full(len(rt), np.nan)
    ms = []
    for a_, b_, v, ar in zip(G.mouth_lat, G.mouth_lon, d, G.basin_area_network_km2):
        r = ro[np.argmin((N["la"][ro] - a_) ** 2 + ((N["lo"][ro] - b_ + 180) % 360 - 180) ** 2)]
        ms.append(r)
        val[r] = v
    val = val[rt]
    area = np.cos(np.radians(N["la"])) * 86.0
    A = pd.Series(area).groupby(rt).sum()
    g = np.full((2160, 4320), np.nan, "f4")
    I = ((90 - N["la"]) * 12).astype(int).clip(0, 2159)
    J = ((N["lo"] % 360) * 12).astype(int) % 4320
    dep = val / A.reindex(rt).values * 1e6
    g[I, J] = dep
    V = 80
    cm = LinearSegmentedColormap.from_list(
        "g", ["#8f5320", "#cf9a5b", "#ecd9bb", "#f2f0ea", "#bcd6d6", "#6fa9b3", "#2f6f86"]
    )
    im = cm(np.nan_to_num(g) / (2 * V) + 0.5)
    im[..., 3] = np.isfinite(g)
    raster(ax, im, z=2.3, res=3600)
    r_, _ = shade()
    t = r_ / np.sin(np.pi / 4) - 1
    sh = np.ones((*r_.shape, 4))
    sh[..., :3] = to_rgb("#4e4a42")
    sh[..., 3] = np.clip(-t * 0.8, 0, 0.38)
    raster(ax, sh, z=2.5)
    Q = N["q"].sum(1)
    draw(ax, np.tile((1, 1, 1, 0.85), (len(Q), 1)), WQ(Q) * 0.5, (Q > 8) & np.isfinite(val), z=3)
    coast(ax, 0.28, ec="#8f9aa4", z=3.5)
    divides(ax, 0.6)
    X, Y = ax.projection.transform_points(
        PC, G.mouth_lon.values.astype(float), G.mouth_lat.values.astype(float)
    )[:, :2].T
    R = lambda v: 1.5e5 * np.sqrt(np.abs(v) / 20) + 3e4
    for i in np.argsort(-np.abs(d)):
        rr = R(d[i])
        th = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi * s[i], 60)
        ax.add_patch(mpl.patches.Circle((X[i], Y[i]), rr, fc=mix(RE, 0.75), ec="none", zorder=6))
        ax.add_patch(
            plt.Polygon(
                np.r_[[[X[i], Y[i]]], np.c_[X[i] + rr * np.cos(th), Y[i] + rr * np.sin(th)]],
                fc=TR,
                ec="none",
                zorder=6.1,
            )
        )
        ax.add_patch(
            mpl.patches.Circle(
                (X[i], Y[i]),
                rr,
                fc="none",
                ec="white" if d[i] > 0 else LOSS,
                lw=0.5 if d[i] > 0 else 1.3,
                zorder=6.2,
            )
        )
    F.letter(0, 0.4, "a")
    F.text(x0, 2.6, "Runoff change (mm yr$^{-1}$)", fontsize=9, va="center")
    c_ = F.ax(x0 + 47, 1.5, 26, 2.2)
    c_.imshow(np.linspace(0, 1, 300)[None], aspect="auto", cmap=cm, extent=[0, 1, 0, 1])
    c_.set_yticks([])
    c_.set_xticks([])
    [q.set_visible(False) for q in c_.spines.values()]
    F.text(x0 + 46, 2.6, "−80", fontsize=8.5, ha="right", va="center")
    F.text(x0 + 74, 2.6, "80", fontsize=8.5, va="center")
    xk = x0 + 81.5
    sw(F, xk, 2.6, TR, "another ocean", w=3.4)
    sw(F, xk + 26, 2.6, mix(RE, 0.75), "returning", w=3.4)
    mmu = (ax.get_xlim()[1] - ax.get_xlim()[0]) / w
    F.f.add_artist(
        mpl.patches.Ellipse(((xk + 47) / W, 1 - 2.6 / H), 3.4 / W, 3.4 / H, fc="none", ec=LOSS, lw=1.3)
    )
    F.text(xk + 49.8, 2.6, "lost", fontsize=8.5, va="center")
    xk2 = xk + 59.5
    for v, t_ in ((20, "20"), (200, "200 km$^3$")):
        rm = R(v) / mmu
        F.f.add_artist(
            mpl.patches.Ellipse(
                ((xk2 + rm) / W, 1 - 2.9 / H), 2 * rm / W, 2 * rm / H, fc="#d3d8dd", ec="none"
            )
        )
        F.text(xk2 + 2 * rm + 0.8, 2.6, t_, fontsize=8.5, va="center")
        xk2 += 2 * rm + 5.4
    # b, c gauges against models
    z = np.load(M + "hist17.npz")
    n = z["num"]
    yb = y + h + 16.0
    hb = H - yb - 11.5
    Xp = (24.0, 65.8)
    wd = 39.5
    c = CROSS
    for k, (R_, E, t_) in enumerate(
        ((n[5:10], z["end"], "All gauged rivers"), (z["amz"], z["amz_end"], "Without the Amazon"))
    ):
        b = F.ax(Xp[k], yb, wd, hb)
        F.text(Xp[k], yb - 3.2, t_, fontsize=9, va="center")
        F.letter((0, Xp[1] - 3.4)[k], yb - 6.2, "bc"[k])
        for i in range(5):
            g_, l, h_, m, ml, mh = R_[i][4:10]
            b.barh(i, mh - ml, 0.74, left=ml, color=mix(c, 0.22), lw=0, zorder=1)
            b.plot([m, m], [i - 0.37, i + 0.37], color=mix(c, 0.75), lw=1.4, zorder=2)
            y_ = i - 0.14
            b.plot([l, h_], [y_, y_], color=INK, lw=1.3, zorder=4)
            b.scatter(g_, y_, s=24, marker="D", color=INK, ec="white", lw=0.5, zorder=5)
            v = ci(E[i])
            y_ = i + 0.2
            b.plot([v[1], v[2]], [y_, y_], color=OD["A"], lw=1.3, zorder=3)
            b.scatter(v[0], y_, s=24, marker="D", color=OD["A"], ec="white", lw=0.5, zorder=5)
        b.axvline(0, color=INK, lw=0.6, zorder=3)
        b.set_ylim(4.55, -0.55)
        b.set_yticks(range(5))
        b.set_yticklabels(
            [f"{q[0]}–{q[1]}\n{q[2]}–{q[3]}" for q in z["win"]] if k == 0 else [""] * 5, linespacing=1.0
        )
        b.tick_params(axis="y", length=0)
        b.spines["left"].set_visible(False)
        b.set_xlim(-52, 74)
        b.set_xticks([-40, 0, 40])
        b.set_xticklabels([mn(q) for q in (-40, 0, 40)])
    F.text(
        (Xp[0] + Xp[1] + wd) / 2,
        yb + hb + 6.8,
        "Gained minus lost, share from another ocean (%)",
        fontsize=9,
        ha="center",
        va="center",
    )
    xk = Xp[0] + 1
    yk = yb - 9.6
    F.f.add_artist(
        mpl.lines.Line2D([xk / W], [1 - yk / H], marker="D", ms=4.6, mfc=INK, mec="white", mew=0.5, lw=0)
    )
    F.text(xk + 2.4, yk, "gauges", fontsize=8.5, va="center")
    sw(F, xk + 16, yk, mix(c, 0.22), "39 models", w=5)
    F.f.add_artist(
        mpl.lines.Line2D(
            [(Xp[1] + 5) / W], [1 - yk / H], marker="D", ms=4.6, mfc=OD["A"], mec="white", mew=0.5, lw=0
        )
    )
    F.text(Xp[1] + 7.4, yk, "2071–2100", fontsize=8.5, va="center")
    # d, e series
    S = si()
    yr = S["yr"]
    xs = 123.0
    ws = W - xs - 1.0
    hs = (hb - 15.0) / 2 + 1
    cc = dict(era5="#a3a9af", gpcp=OD["R"])
    F.letter(xs - 10.5, yb - 6.2, "d")
    a = F.ax(xs, yb, ws, hs)
    yo = 1949 + np.arange(75)
    v = S["obs_atl"][:75]
    a.plot(yo, v, color=mix(OD["A"], 0.6), lw=0.9)
    q = np.polyfit(yo, v, 1)
    a.plot(yo, np.polyval(q, yo), color=OD["A"], lw=2.1)
    a.set_xlim(1948, 2024)
    a.set_xticks([1960, 1980, 2000, 2020])
    F.text(xs, yb - 3.2, "Atlantic, from other oceans (%)", fontsize=9, va="center")
    a.locator_params(axis="y", nbins=3)
    y3 = yb + hs + 13.0
    F.letter(xs - 10.5, y3 - 6.2, "e")
    a = F.ax(xs, y3, ws, hs)
    for k_ in ("era5", "gpcp"):
        u = S["AR_" + k_][0]
        a.plot(yr, u, color=mix(cc[k_], 0.7), lw=0.9)
        a.plot(yr, np.polyval(np.polyfit(yr, u, 1), yr), color=cc[k_], lw=2.1)
    a.text(1950, 15.4, "Observed", color=mix(cc["gpcp"], 0.9, "#33404c"), fontsize=8.5, va="center")
    a.text(1950, 13.9, "Reanalysis", color="#7d858d", fontsize=8.5, va="center")
    a.set_xlim(1948, 2024)
    a.set_xticks([1960, 1980, 2000, 2020])
    F.text(xs, y3 - 3.2, "Arctic, own water (%)", fontsize=9, va="center")
    a.locator_params(axis="y", nbins=3)
    return F


if __name__ == "__main__":
    done(fig(), "Fig11")
