"""Figure 7: the land that causes the rise, and the origin of gained and lost water in the rivers of each ocean."""

from common import *
from regions_map import field25
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd


def fig():
    W, H = 180, 146
    F = fk.Fig(W, H)
    x0 = 8.6
    y = 6.6
    w = W - x0 - 0.6
    ax, h = gmap(F, x0, y, w, lab=True)
    seas2(ax, k=0.5, pal={q: mix(OD[q], 0.13) for q in K4}, deep=0.07)
    z = np.load(M + "regions.npz")
    warm = np.load(M + "warm.npz", allow_pickle=True)
    fl = warm["fl"].astype(float)
    ar = z["A"]
    m = z["C"].mean(0)
    wt = fl * ar
    f_ = field25(np.where(wt > 0, m / np.maximum(wt, 1e-9), 0), np.where(fl > 0.05, wt, 0) / wt.max())
    f_ = f_ * 1e12 if ar.max() > 1e9 else f_ * 1e6
    V = 0.16
    nr = mpl.colors.Normalize(-V, V)
    cm = LinearSegmentedColormap.from_list(
        "d",
        [mix(RE, 0.85, "#24405c"), RE, mix(RE, 0.40), "#f7f4ee", mix(TR, 0.40), TR, mix(TR, 0.80, "#4a1a26")],
    )
    im = cm(nr(f_))
    im[..., 3] = 1
    raster(ax, im, z=2, res=3000)
    r, _ = shade()
    t = r / np.sin(np.pi / 4) - 1
    sh = np.ones((*r.shape, 4))
    sh[..., :3] = to_rgb("#5d5648")
    sh[..., 3] = np.clip(-t * 0.9, 0, 0.45)
    raster(ax, sh, z=2.1)
    sh = np.ones((*r.shape, 4))
    sh[..., 3] = np.clip(t * 1.1, 0, 0.4)
    raster(ax, sh, z=2.12)
    N = net()
    Q = N["q"].sum(1)
    draw(ax, np.tile((*to_rgb("#5f6a75"), 0.55), (len(Q), 1)), WQ(Q) * 0.42, (Q > 12) & (N["oc"] < 5), z=3)
    grid(ax, al=0.3)
    coast(ax, 0.28, ec="#8f9aa4", z=3.5)
    pc = dict(transform=PC, color=SLATE, lw=1.2, ls=(0, (3, 1.6)), zorder=6)
    ax.plot(np.linspace(CL - 179.9, CL + 179.9, 400), np.full(400, 50), **pc)
    [
        ax.plot(a_, b_, **pc)
        for a_, b_ in (
            (np.linspace(-85, -33, 60), np.full(60, 13)),
            (np.linspace(-85, -33, 60), np.full(60, -20)),
            (np.full(40, -85), np.linspace(-20, 13, 40)),
            (np.full(40, -33), np.linspace(-20, 13, 40)),
        )
    ]
    F.letter(0, 0.4, "a")
    F.text(
        x0,
        2.6,
        "Contribution to the rise in the share entering another ocean (% per 10$^6$ km$^2$)",
        fontsize=9,
        va="center",
    )
    c_ = F.ax(W - 50, 1.5, 42, 2.2)
    c_.imshow(np.linspace(-V, V, 400)[None], aspect="auto", cmap=cm, norm=nr, extent=[-V, V, 0, 1])
    c_.set_yticks([])
    c_.set_xticks([])
    [sp.set_visible(False) for sp in c_.spines.values()]
    F.text(W - 51, 2.6, "−0.16", fontsize=8.5, ha="right", va="center")
    F.text(W - 7, 2.6, "0.16", fontsize=8.5, va="center")
    yb = y + h + 12.5
    hb = H - yb - 9.5
    # b regions
    R = pd.read_csv(M + "regions.csv")
    F.letter(0, yb - 8.6, "b")
    a = F.ax(4, yb, 56, hb)
    nm = ["Tropical South America", "North of 50°N", "All other land"]
    for i in range(3):
        for k, o, c in (("transfer_", 0.05, TR), ("return_", 0.38, mix(RE, 0.75))):
            m_, l, h_ = [R.loc[i, k + s] / 1e3 for s in ("mean", "lo", "hi")]
            a.barh(i + o, m_, 0.30, color=c, lw=0, zorder=2)
            a.plot([l, h_], [i + o] * 2, color=INK, lw=1.0, zorder=4)
        a.text(-1.5, i - 0.28, nm[i], fontsize=9, ha="left", va="center")
        a.plot([0, 0], [i - 0.13, i + 0.56], color=INK, lw=0.6, zorder=5)
    a.set_xlim(-1.5, 1.75)
    a.set_ylim(2.66, -0.48)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xticks([-1, 0, 1])
    a.set_xticklabels(["−1", "0", "1"])
    a.set_xlabel("Change (10$^3$ km$^3$ yr$^{-1}$)", labelpad=1.5)
    sw(F, x0 - 2, yb - 4.8, TR, "another ocean")
    sw(F, x0 + 25, yb - 4.8, mix(RE, 0.75), "returning")
    # c butterfly
    C = np.load(M + "gainloss_src.npz")["C"]
    m = C.mean(0)
    xc = 83.0
    wc = W - xc - 1.0
    F.letter(64.5, yb - 8.6, "c")
    a = F.ax(xc, yb, wc, hb)
    lim = (-2180, 2600)
    bh = 0.66
    for d in range(4):
        o = [d] + [k for k in range(4) if k != d]
        for s, sg in ((0, 1), (1, -1)):
            x = 0
            for k in o:
                v = m[s, d, k]
                a.barh(d, sg * v, bh, left=sg * x, color=OD[K4[k]], lw=0, zorder=2)
                x += v
                if k != o[-1] and v > 12:
                    a.plot([sg * x] * 2, [d - bh / 2, d + bh / 2], color="white", lw=0.6, zorder=3)
            v = m[s, d, d]
            a.add_patch(
                Rectangle(
                    (0 if sg > 0 else -v, d - bh / 2),
                    v,
                    bh,
                    fc="none",
                    ec="white",
                    hatch="//////",
                    lw=0,
                    zorder=2.5,
                )
            )
            p = 100 * (1 - C[:, s, d, d] / C[:, s, d].sum(1)).mean()
            a.text(sg * (x + 40), d, f"{p:.0f}%", fontsize=8.5, ha="left" if sg > 0 else "right", va="center")
        F.text(
            xc - 1.0,
            yb + hb * (d + 0.55) / 4.1,
            OCN[K4[d]],
            fontsize=9,
            ha="right",
            va="center",
            color=mix(OD[K4[d]], 0.82, "#26313b"),
        )
    a.axvline(0, color=INK, lw=0.8, zorder=5)
    a.set_xlim(*lim)
    a.set_ylim(3.55, -0.55)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xticks([-2000, -1000, 0, 1000, 2000])
    a.set_xticklabels(["2,000", "1,000", "0", "1,000", "2,000"])
    a.set_xlabel("River water (km$^3$ yr$^{-1}$)", labelpad=1.5)
    X0 = xc + wc * (0 - lim[0]) / (lim[1] - lim[0])
    F.text(X0 - 2.5, yb - 4.8, "Lost", fontsize=9, ha="right", va="center")
    F.text(X0 + 2.5, yb - 4.8, "Gained", fontsize=9, ha="left", va="center")
    X = xc + wc * (1660 - lim[0]) / (lim[1] - lim[0])
    Y = yb + hb - 20.2
    for i, k in enumerate("APIR"):
        sw(F, X, Y + i * 4.2, OD[k], OCN[k], w=3.2)
    F.f.add_artist(
        Rectangle((X / W, 1 - (Y + 16.8 + 1) / H), 3.2 / W, 2 / H, fc=GREY, ec="white", hatch="//////", lw=0)
    )
    F.text(X + 4.2, Y + 16.8, "own ocean", fontsize=8.5, va="center")
    return F


if __name__ == "__main__":
    done(fig(), "Fig7")
