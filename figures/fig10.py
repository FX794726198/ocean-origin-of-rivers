"""Figure 10: opposite responses of the Atlantic and the Arctic Ocean."""

from common import *
import contourpy
from discs import disc, grat, fine, ice, lands
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd


def floor(ax, pal, k=0.55, deep=0.09, z=0.9):
    """sea floor relief under a circular map"""
    s, zz = sea_shade()
    d = np.clip(-zz / 6000, 0, 1)[..., None]
    im = np.ones((*s.shape, 3)) * np.array(to_rgb(pal))
    im = im * (1 - deep * d)
    im = np.where(
        s[..., None] < 0,
        im * (1 + k * np.clip(s, -0.6, 0)[..., None] * 0.55),
        im + (1 - im) * np.clip(s * k * 1.1, 0, 0.55)[..., None],
    )
    return raster(ax, np.dstack([np.clip(im, 0, 1), np.ones(s.shape)]), z=z, clip=None)


def fig():
    z = np.load(M + "fig5.npz")
    W, H = 180, 166
    F = fk.Fig(W, H)
    D = 82.0
    y0 = 7.4
    X = [3.0, W - D - 3.0]
    N = net()
    oc = N["oc"]
    dq = N["dq"].astype(float)
    WC = lambda d, k=1.25: np.clip((0.16 + 0.23 * np.abs(d) ** 0.44) * k, 0.25, 6.5)
    ax = disc(F, X[0], y0, D, ccrs.Orthographic(-22, 8), 6.36e6, (-22, 8), 88.5)
    floor(ax, mix(OD["A"], 0.17))
    lands(ax)
    grat(ax, (-60, -30, 0, 30, 60), range(-180, 180, 30), -85, 85)
    own, oth = dq[:, 0], dq[:, 1]
    big = np.where(np.abs(own) >= np.abs(oth), own, oth)
    ty = np.abs(own) >= np.abs(oth)
    col = np.where(
        (big < 0)[:, None],
        np.array(to_rgb(LOSS))[None],
        np.where(ty[:, None], np.array(to_rgb(ICE))[None], np.array(to_rgb(HOT))[None]),
    )
    al = np.clip(0.65 + 0.30 * np.log10(np.abs(big) + 1e-6), 0.25, 1)
    draw(ax, pale(np.c_[col, al]), WC(big, 1.5), (np.abs(big) > 0.10) & (oc == 1), z=4, near=ax._near)
    coast(ax, 0.25, ec="#8f9aa4", z=3.5)
    F.letter(0, 0.4, "a")
    F.text(X[0] + 5, 2.9, "Rivers to the Atlantic", fontsize=9, va="center")
    for n, a_, b_, ha in (
        ("Amazon", -46.5, 4.6, "left"),
        ("Congo", 10.2, -8.6, "right"),
        ("Paraná", -50.5, -37.5, "left"),
        ("Niger", 2.8, 1.6, "right"),
        ("Mississippi", -86.5, 25.0, "left"),
    ):
        ax.text(
            *xy(ax, a_, b_), n, fontsize=8.5, color=INK, ha=ha, va="center", zorder=12, transform=ax.transData
        )
    pr = ccrs.LambertAzimuthalEqualArea(20, 90)
    rad = np.hypot(*pr.transform_point(0, 43, PC))
    ax = disc(F, X[1], y0, D, pr, rad, (20, 90), 48.5)
    floor(ax, mix(OD["R"], 0.08), k=0.5, deep=0.05)
    ea = np.where(z["arc"] > 0, z["dEv"].mean(0), np.nan)
    ix = edt(np.isnan(ea), return_distances=False, return_indices=True)
    f = fine(ea[ix[0], ix[1]], 0.6)
    cm = LinearSegmentedColormap.from_list("g", ["#f6f4fa", "#e0d6ee", "#bba9da", "#9a86c6", "#75609f"])
    im = cm(np.clip(f / 260, 0, 1))
    oid = dz()["oid"][:720]
    o4 = np.repeat(np.repeat(oid == 4, 2, 0), 2, 1)
    im[..., 3] = np.where(o4, 0.82, 0)
    raster(ax, im, z=1, clip=None)
    lands(ax)
    grat(ax, (60, 75), range(-180, 180, 45), 43, 88, 0.6)
    draw(
        ax,
        np.c_[
            np.tile(to_rgb(ICE), (len(own), 1)), np.clip(0.75 + 0.3 * np.log10(np.abs(own) + 1e-6), 0.25, 1)
        ],
        WC(own, 1.55),
        (own > 0.03) & (oc == 4),
        z=4,
        near=ax._near,
    )
    coast(ax, 0.25, ec="#8f9aa4", z=3.5)
    i0, i1 = ice()
    lon = np.arange(145) * 2.5
    lat = 90 - np.arange(73) * 2.5
    for g, ls, lw in ((i0, (0, (3, 1.6)), 1.0), (i1, "-", 1.3)):
        ix = edt(np.isnan(g), return_distances=False, return_indices=True)
        g = g[ix[0], ix[1]]
        g = gaussian_filter(np.concatenate([g] * 3, 1), 0.8)[:, 144:289]
        for l in contourpy.contour_generator(lon, lat[:22], g[:22]).lines(15.0):
            if len(l) < 14 or l[:, 1].max() < 60:
                continue
            l = l[l[:, 1] > 54]
            q = pr.transform_points(PC, (l[:, 0] + 180) % 360 - 180, l[:, 1])[:, :2]
            ax.plot(q[:, 0], q[:, 1], color=SLATE, lw=lw, ls=ls, zorder=1.8, transform=ax.transData)
    F.letter(X[1] - 4, 0.4, "b")
    F.text(X[1] + 5, 2.9, "Rivers to the Arctic Ocean", fontsize=9, va="center")
    for l_, t in ((90, "90°E"), (180, "180°"), (-90, "90°W"), (0, "0°")):
        a = np.radians(l_ - 20 - 90)
        r = D / 2 - (4.9 if l_ == -90 else 3.6)
        F.text(
            X[1] + D / 2 + r * np.cos(a),
            y0 + D / 2 - r * np.sin(a),
            t,
            fontsize=8.5,
            ha="center",
            va="center",
            color=INK,
        )
    L = 1e6 / rad * D / 2
    x1 = W - 1
    ln(F, x1 - L, y0 + D - 0.8, L, color=INK, lw=1.2)
    F.text(x1, y0 + D - 3.2, "1,000 km", fontsize=8.5, ha="right", va="center")
    yk = y0 + D + 3.6
    yk2 = yk + 4.6
    x = X[0]
    F.text(x, yk, "Increase from", fontsize=8.5, va="center")
    x += 21
    for c, t, dx in ((HOT, "other oceans", 25.5), (ICE, "own ocean", 22.0), (LOSS, "decrease", 0)):
        sw(F, x, yk, c, t)
        x += dx
    x = X[0]
    for v, t in ((10, "10"), (100, "100"), (500, "500 km$^3$ yr$^{-1}$")):
        ln(F, x, yk2, 4.4, color="#8b949c", lw=WC(v, 1.5))
        F.text(x + 5.4, yk2, t, fontsize=8.5, va="center")
        x += 14.5
    x = X[1]
    for ls, lw, t in (((0, (3, 1.6)), 1.0, "1985–2014"), ("-", 1.3, "2071–2100")):
        ln(F, x, yk, 6, color=INK, lw=lw, ls=ls)
        F.text(x + 7, yk, t, fontsize=8.5, va="center")
        x += 24.5
    F.text(X[1] + 49, yk, "ice edge, Oct–Dec", fontsize=8.5, va="center")
    cx = X[1] + 51
    c_ = F.ax(cx, yk2 - 1.1, 24, 2.2)
    c_.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm, extent=[0, 260, 0, 1])
    c_.set_yticks([])
    c_.set_xticks([])
    [s.set_visible(False) for s in c_.spines.values()]
    F.text(cx - 1.5, yk2, "Evaporation change (mm yr$^{-1}$)   0", fontsize=8.5, ha="right", va="center")
    F.text(cx + 25.2, yk2, "260", fontsize=8.5, va="center")
    yb = yk2 + 14.0
    hb = H - yb - 12.0
    P = np.load(M + "warm.npz", allow_pickle=True)["A"].sum(2)
    d_ = (P[:, 1] - P[:, 0])[:, 0] / 1e3
    own = d_[:, 0]
    oth = d_[:, 1:].sum(1)
    tot = own + oth
    k = np.argsort(tot)
    n = len(k)
    nd = int((tot < 0).sum())
    F.letter(0, yb - 8.0, "c")
    a = F.ax(14.5, yb, 62, hb)
    xx = np.arange(n) + np.where(tot[k] > 0, 0.7, 0)
    a.axvspan(-0.75, nd - 0.4, color="#f1f3f5", lw=0, zorder=0)
    for i, m in enumerate(k):
        b0 = [0, 0]
        for v, c in ((own[m], ICE), (oth[m], HOT)):
            g = int(v > 0)
            a.bar(xx[i], v, width=0.74, bottom=b0[g], color=c, lw=0, zorder=2)
            b0[g] += v
    a.scatter(xx, tot[k], s=17, color="white", ec=INK, lw=0.9, zorder=5)
    a.axhline(0, color=INK, lw=0.6, zorder=3)
    a.set_xlim(-0.75, xx[-1] + 0.75)
    a.set_ylim(-2.75, 2.6)
    a.set_yticks([-2, -1, 0, 1, 2])
    a.set_yticklabels(["−2", "−1", "0", "1", "2"])
    a.set_ylabel("River water, change\n(10$^3$ km$^3$ yr$^{-1}$)", labelpad=1, linespacing=1.05)
    a.set_xticks([(nd - 1) / 2, xx[nd:].mean()])
    a.set_xticklabels([f"{nd} models: less water", f"{n-nd} models: more water"])
    a.tick_params(axis="x", length=0)
    sw(F, 14.5, yb - 3.6, HOT, "other oceans", w=3.4)
    sw(F, 40, yb - 3.6, ICE, "own ocean", w=3.4)
    F.f.add_artist(
        mpl.lines.Line2D(
            [63 / W], [1 - (yb - 3.6) / H], marker="o", ms=4, mfc="white", mec=INK, mew=0.9, lw=0
        )
    )
    F.text(65.2, yb - 3.6, "total", fontsize=8.5, va="center")
    I = np.load(M + "arctic_evaporation.npz")
    E = I["dEm"] / 12
    Z = I["dEmZ"] / 12
    o = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
    xd = 96
    wd = 42
    a = F.ax(xd, yb, wd, hb)
    F.letter(xd - 13.5, yb - 8.0, "d")
    a.bar(range(12), E.mean(0)[o], width=0.8, color="#d5dade", lw=0)
    a.bar(range(12), Z.mean(0)[o], width=0.8, color=OD["R"], lw=0)
    a.set_xlim(-0.6, 11.6)
    a.set_xticks(range(12))
    a.set_xticklabels(list("JASONDJFMAMJ"))
    a.tick_params(axis="x", length=0)
    a.axhline(0, color=INK, lw=0.6)
    a.set_ylabel("Evaporation change\n(km$^3$ month$^{-1}$)", labelpad=1.5, linespacing=1.1)
    sw(F, xd, yb - 3.6, OD["R"], "ice loss", w=3.4)
    sw(F, xd + 18, yb - 3.6, "#d5dade", "elsewhere", w=3.4)
    d = pd.read_csv(M + "ice_models.csv")
    xe = 155.5
    we = W - xe - 1.0
    a = F.ax(xe, yb, we, hb)
    F.letter(xe - 13, yb - 8.0, "e")
    v = d[["full", "fixZ"]].values
    for m in v:
        a.plot([0, 1], m, color=mix(OD["R"], 0.6), lw=0.8, zorder=2)
    a.plot([0, 1], v.mean(0), color=mix(OD["R"], 0.72, "#33404c"), lw=2.4, zorder=4)
    a.scatter([0, 1], v.mean(0), s=20, color=mix(OD["R"], 0.72, "#33404c"), ec="white", lw=0.6, zorder=5)
    a.axhline(0, color=INK, lw=0.6, zorder=3)
    a.set_xlim(-0.25, 1.25)
    a.set_xticks([0, 1])
    a.set_xticklabels(["Full", "Evap.\nheld"], linespacing=1.0)
    a.set_yticks([-4, -2, 0, 2])
    a.set_yticklabels(["−4", "−2", "0", "2"])
    a.set_ylabel("Change (%)", labelpad=1)
    return F


if __name__ == "__main__":
    done(fig(), "Fig10")
