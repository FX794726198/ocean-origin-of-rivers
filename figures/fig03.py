"""Figure 3: runoff of the river network against gauged discharge."""

from common import *
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

LO, HI = "#b5703f", "#3c6f92"


def fig():
    V = pd.read_csv(M + "validation.csv")
    V = V[(V.obs > 10) & (V.era > 0)].reset_index(drop=True)
    B = pd.read_csv(M + "basins_large.csv").set_index("bi")
    b = B.loc[V.bi.astype(int).values].reset_index(drop=True)
    V["r"] = V.era / V.obs
    W, H = 180, 151
    F = fk.Fig(W, H)
    x0 = 8.6
    yb = 6.6
    cm = LinearSegmentedColormap.from_list(
        "r", [mix(LO, 1, "#000"), mix(LO, 0.62), "#f6f1e4", mix(HI, 0.58), mix(HI, 1)]
    )
    nr = mpl.colors.Normalize(-1, 1)
    ax, h = gmap(F, x0, yb, W - x0 - 0.6)
    seas2(ax, t=0.20)
    N = net()
    rt = root()
    roots = np.where((N["dn"] == np.arange(len(rt))))[0]
    val = np.full(len(rt), np.nan, "f4")
    mi = []
    for i in range(len(V)):
        k = roots[np.argmin(np.hypot(N["la"][roots] - b.mla[i], N["lo"][roots] - b.mlo[i]))]
        mi.append(k)
    lut = np.full(len(rt), np.nan, "f4")
    lut[mi] = np.log2(V.r.values.clip(0.25, 4))
    val = lut[rt]
    g = np.full((2160, 4320), np.nan, "f4")
    I = ((90 - N["la"]) * 12).astype(int).clip(0, 2159)
    J = ((N["lo"] % 360) * 12).astype(int) % 4320
    g[I, J] = val

    relief(ax, base="#f4f1ea", k=0.55)
    im = cm(nr(np.nan_to_num(g)))
    im[..., 3] = np.where(np.isfinite(g), 1, 0)
    raster(ax, im, z=2.3, res=3600)
    r_, _ = shade()
    t = r_ / np.sin(np.pi / 4) - 1
    sh = np.ones((*r_.shape, 4))
    sh[..., :3] = to_rgb("#4e4a42")
    sh[..., 3] = np.clip(-t * 0.8, 0, 0.42)
    raster(ax, sh, z=2.5)
    Q = N["q"].sum(1)
    draw(ax, np.tile((1, 1, 1, 0.85), (len(Q), 1)), WQ(Q) * 0.62, (Q > 6) & np.isfinite(val), z=3)
    coast(ax, 0.28, ec="#8f9aa4", z=3.5)
    divides(ax, 0.7, c=SLATE, z=3.8)
    grid(ax, al=0.35)
    S = lambda o: 1.3 + 0.0 + 1.05 * np.asarray(o) ** 0.5
    for i in np.argsort(-V.obs.values):
        x, y = xy(ax, b.mlo[i], b.mla[i])
        ax.scatter(
            x,
            y,
            s=S(V.obs[i]),
            fc=mix(OD[K4[int(V.oc[i]) - 1]], 0.95),
            ec="white",
            lw=0.55,
            zorder=6,
            transform=ax.transData,
        )
    F.letter(0, 0.4, "a")
    F.text(x0, 2.6, "Runoff / discharge", fontsize=9, va="center")
    c = F.ax(x0 + 34.6, 1.5, 30, 2.2)
    c.imshow(np.linspace(-1, 1, 300)[None], aspect="auto", cmap=cm, extent=[-1, 1, 0, 1])
    c.set_yticks([])
    c.set_xticks([])
    [s.set_visible(False) for s in c.spines.values()]
    F.text(x0 + 33.5, 2.6, "0.5", fontsize=8.5, ha="right", va="center")
    F.text(x0 + 65.6, 2.6, "2", fontsize=8.5, va="center")
    x = x0 + 76
    F.text(x, 2.6, "Mouths (km$^3$ yr$^{-1}$)", fontsize=9, va="center")
    x += 29.5
    for v, t in ((50, "50"), (500, "500"), (5000, "5,000")):
        d = np.sqrt(S(v)) * 25.4 / 72
        F.f.add_artist(
            mpl.lines.Line2D(
                [(x + d / 2) / W],
                [1 - 2.6 / H],
                marker="o",
                ms=np.sqrt(S(v)),
                mfc=GREY,
                mec="white",
                mew=0.5,
                lw=0,
            )
        )
        F.text(x + d + 1, 2.6, t, fontsize=8.5, va="center")
        x += d + dict([("50", 6.6), ("500", 8.4), ("5,000", 12)])[t]
    ln(F, x, 2.6, 5, color=SLATE, lw=1)
    F.text(x + 6, 2.6, "Divide", fontsize=8.5, va="center")
    y2 = yb + h + 8.4
    hh = H - y2 - 9.2
    F.letter(0, y2 - 5.4, "b")
    a = F.ax(15.6, y2, hh - 1, hh)
    a.plot([8, 1.2e4], [8, 1.2e4], color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    a.fill_between([5, 2e4], [2.5, 1e4], [10, 4e4], color="#eef0f1", lw=0, zorder=0)
    for i, k in enumerate(K4):
        q = V[V.oc == i + 1]
        a.scatter(q.obs, q.era, s=14, color=OD[k], ec="white", lw=0.4, zorder=3)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(8, 1.2e4)
    a.set_ylim(8, 1.2e4)
    T = [10, 100, 1000, 10000]
    L = ["10", "100", "1,000", "10,000"]
    a.set_xticks(T)
    a.set_xticklabels(L)
    a.set_yticks(T)
    a.set_yticklabels(L)
    a.minorticks_off()
    a.set_xlabel("Discharge (km$^3$ yr$^{-1}$)", labelpad=1.5)
    a.set_ylabel("Runoff (km$^3$ yr$^{-1}$)", labelpad=0.5)
    xc = 15.6 + hh + 12.8
    wc = 46
    F.letter(xc - 11.5, y2 - 5.4, "c")
    a = F.ax(xc, y2, wc, hh)
    rg = np.random.default_rng(3)
    from scipy.stats import gaussian_kde

    for i, k in enumerate(K4):
        v = np.log2(V.r[V.oc == i + 1].values)
        g_ = np.linspace(-2.4, 3.9, 260)
        d = gaussian_kde(v, 0.45)(g_)
        (
            a.fill_between(i + 0.10 + 0.34 * d / d.max() * 1.0, g_, g_ * 0, lw=0)
            if 0
            else a.fill_betweenx(
                g_, i + 0.10, i + 0.10 + 0.36 * d / d.max(), color=mix(OD[k], 0.42), lw=0, zorder=1
            )
        )
        a.scatter(
            i - 0.14 + rg.uniform(-0.13, 0.13, len(v)),
            v,
            s=4 + 1.0 * V.obs[V.oc == i + 1].values ** 0.5,
            color=mix(OD[k], 0.85),
            ec="white",
            lw=0.35,
            zorder=3,
        )
        q = np.percentile(v, [25, 50, 75])
        a.plot([i + 0.05] * 2, [q[0], q[2]], color=INK, lw=2.2, solid_capstyle="butt", zorder=4)
        a.scatter(i + 0.05, q[1], s=20, fc="white", ec=INK, lw=1, zorder=5)
    a.axhline(0, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=2)
    a.axhspan(-1, 1, color="#eef0f1", lw=0, zorder=0)
    a.set_xlim(-0.45, 3.6)
    a.set_ylim(-2.5, 4.1)
    a.set_yticks([-2, -1, 0, 1, 2, 3])
    a.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    a.set_xticks(np.arange(4) + 0.05)
    a.set_xticklabels([OCN[k] for k in K4])
    a.tick_params(axis="x", length=0)
    a.set_ylabel("Runoff / discharge", labelpad=0.5)
    xd = xc + wc + 22.5
    wd = W - xd - 1.2
    F.letter(xc + wc + 3.2, y2 - 5.4, "d")
    a = F.ax(xd, y2, wd, hh)
    t = V.sort_values("obs", ascending=False).head(12).reset_index(drop=True)
    nm = {"Changjiang": "Yangtze", "Parana": "Paraná", "Yenisey": "Yenisei", "St Lawrence": "St Lawrence"}
    for i in range(len(t)):
        c_ = OD[K4[int(t.oc[i]) - 1]]
        a.plot([0, np.log2(t.r[i])], [i, i], color=mix(c_, 0.55), lw=2.2, zorder=2, solid_capstyle="butt")
        a.scatter(np.log2(t.r[i]), i, s=26, color=c_, ec="white", lw=0.5, zorder=3)
    a.axvline(0, color=INK, lw=0.7)
    a.set_yticks(range(len(t)))
    a.set_yticklabels([nm.get(q, q) for q in t.river])
    a.set_ylim(11.6, -0.6)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlim(-0.62, 0.62)
    a.set_xticks(np.log2([0.7, 1, 1.4]))
    a.set_xticklabels(["0.7", "1", "1.4"])
    a.set_xlabel("Runoff / discharge", labelpad=1.5)
    return F


if __name__ == "__main__":
    done(fig(), "Fig3")
