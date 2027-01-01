"""Figure 8: independent runoff, prescribed discharge, and every pair of runoff simulation and vapour sources."""

from common import *

from appendix_panels import mn
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
import pandas as pd
from matplotlib.colors import to_rgba


def fig():
    W, H = 180, 152
    F = fk.Fig(W, H)
    z = np.load(M + "isimip47.npz", allow_pickle=True)
    X = [9.6, 97.6]
    w = 81.8
    y0 = 6.8
    lev = [-200, -100, -50, -20, 20, 50, 100, 200]
    n = BoundaryNorm(lev, len(lev) + 1, extend="both")
    cmb = LinearSegmentedColormap.from_list(
        "b", ["#9a5b24", "#cf9a5b", "#ecd6b4", "#f4f1ea", "#bcd6d6", "#6fa9b3", "#2f6f86"]
    )
    cols = cmb(np.linspace(0, 1, 9))
    cols[4] = to_rgba("#f4f1ea") if "to_rgba" in globals() else mpl.colors.to_rgba("#f4f1ea")
    cm = mpl.colors.ListedColormap(cols)
    for i, (q, lab) in enumerate(
        ((z["dc"], "Runoff entering another ocean"), (z["dh"], "Runoff returning to its source ocean"))
    ):
        g = np.nan_to_num(q.astype(float))
        g = np.roll(g, 360, axis=1)
        im = cm(
            n(
                np.repeat(
                    np.repeat(
                        gaussian_filter(np.repeat(np.repeat(g, 2, 0), 2, 1), 1.0, mode="nearest"), 2, 0
                    ),
                    2,
                    1,
                )
            )
        )
        ax, h = gmap(F, X[i], y0, w, lab=i == 0)
        seas2(ax, k=0.4, pal={k_: mix(OD[k_], 0.12) for k_ in K4}, deep=0.06, res=1800)
        raster(ax, im, z=2)
        r, _ = shade()
        t = r / np.sin(np.pi / 4) - 1
        sh = np.ones((*r.shape, 4))
        sh[..., :3] = to_rgb("#5d5648")
        sh[..., 3] = np.clip(-t * 0.8, 0, 0.36)
        raster(ax, sh, z=2.1)
        coast(ax, 0.25, ec="#8f9aa4", z=3.5)
        divides(ax, 0.6)
        F.letter(0 if i == 0 else 91.0, 0.4, "ab"[i])
        F.text(X[i], 2.6, lab, fontsize=9, va="center")
    yc = y0 + h + 2.8
    bw = 10
    x = W - 1.5 - 9 * bw
    F.text(
        x - 3,
        yc + 1.2,
        "Change in 47 hydrological simulations (mm yr$^{-1}$)",
        fontsize=9,
        va="center",
        ha="right",
    )
    for k in range(9):
        F.f.add_artist(
            Rectangle(((x + k * bw) / W, 1 - (yc + 2.4) / H), bw / W, 2.4 / H, fc=cols[k], ec="none")
        )
    for k, v in enumerate(lev):
        F.text(x + (k + 1) * bw, yc + 3.0, mn(f"{v:+d}"), fontsize=8.5, ha="center", va="top")
    # c prescribed discharge
    yb = yc + 19.0
    hb = H - yb - 9.0
    h_ = np.load(M + "amazon_hold.npz")
    xc = 39.0
    wc = 34.0
    F.letter(0, yb - 9.0, "c")
    a = F.ax(xc, yb, wc, hb)
    rows = [
        ("projected", "hydro_projected", "As projected"),
        ("held", "hydro_held", "Amazon held"),
        ("up6.49", "hydro_up", "Amazon +6.5%"),
        ("nogrow_side_as_projected", "hydro_nogrow_side", "Global total held"),
        ("nogrow_side_up", "hydro_nogrow_side_up", "Total held,\nAmazon +6.5%"),
    ]
    rng = np.random.default_rng(4)
    for i, (p, q, l) in enumerate(rows):
        for v, o, c, s in ((h_[p][:, 0], -0.19, TR, 11), (h_[q][:, 0], 0.19, GREY, 7)):
            m_, lo, hi = ci(v)
            a.scatter(
                v,
                i + o + np.linspace(-0.11, 0.11, len(v))[rng.permutation(len(v))],
                s=s,
                color=mix(c, 0.42),
                lw=0,
                zorder=2,
            )
            a.plot([lo, hi], [i + o] * 2, color=INK, lw=1.3, zorder=3)
            a.scatter(
                m_, i + o, marker="D", s=24, color=mix(c, 0.85, "#33404c"), ec="white", lw=0.5, zorder=4
            )
    a.axvline(0, color=INK, lw=0.6)
    a.set_ylim(4.55, -0.55)
    a.set_yticks(range(5))
    a.set_yticklabels([r_[2] for r_ in rows], linespacing=1.0)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlim(-1.5, 7)
    a.set_xticks([0, 2, 4, 6])
    a.set_xlabel("Rise in the share (%)", labelpad=1.5)
    X_ = xc - 9
    for c, t, dx in ((TR, "climate models", 26), (GREY, "hydrological", 0)):
        F.f.add_artist(
            mpl.lines.Line2D(
                [X_ / W],
                [1 - (yb - 4.0) / H],
                marker="D",
                ms=4.4,
                mfc=mix(c, 0.85, "#33404c"),
                mec="white",
                mew=0.5,
                lw=0,
            )
        )
        F.text(X_ + 2.4, yb - 4.0, t, fontsize=8.5, va="center")
        X_ += dx
    # d, e heat maps
    d = pd.read_csv(M + "cross47x14.csv")
    ev = d[d["mask"] == "all"]
    od = ev.groupby("hm").dG.mean().sort_values(ascending=False).index.tolist()
    so = ev.groupby("src").dG.mean().sort_values(ascending=False).index.tolist()
    cl = [(k, g_) for k in od for g_ in sorted(d[d.hm == k].gcm.unique())]
    nc = len(cl)
    gap = 0.55
    xs = []
    x = 0
    pv = None
    mid = {}
    for k, g_ in cl:
        if pv and k != pv:
            x += gap
        xs.append(x)
        mid.setdefault(k, []).append(x + 0.5)
        x += 1
        pv = k
    tot = x
    xh = 83.0
    wh = W - xh - 1.0
    gy = 7.2
    hh = (hb - gy) / 2
    cmh = LinearSegmentedColormap.from_list(
        "c",
        [
            (0, mix(STAY, 0.95, "#33404c")),
            (0.12, mix(STAY, 0.6)),
            (4 / 16.999, "#f8f5ef"),
            (0.42, mix(CROSS, 0.38)),
            (0.68, CROSS),
            (1, mix(CROSS, 0.55, "#43131f")),
        ],
    )
    nr = mpl.colors.Normalize(-4, 13)
    for r, (mk, lb) in enumerate(
        (("all", "All land"), ("noboth", "Without tropical South America and the north"))
    ):
        Y = yb + r * (hh + gy)
        a = F.ax(xh, Y, wh, hh)
        a.set_xlim(0, tot)
        a.set_ylim(14, 0)
        s = d[d["mask"] == mk].set_index(["hm", "gcm", "src"]).dG
        for i, (k, g_) in enumerate(cl):
            for j, m in enumerate(so):
                a.add_patch(
                    Rectangle(
                        (xs[i], j),
                        1.02 if i + 1 < nc and cl[i + 1][0] == k else 1,
                        1.02,
                        fc=cmh(nr(s[(k, g_, m)])),
                        ec="none",
                    )
                )
        for k in od:
            k_ = np.array(mid[k])
            a.add_patch(
                Rectangle((k_[0] - 0.5, 0), len(k_), 14, fc="none", ec="#a9b1b9", lw=0.45, clip_on=False)
            )
        a.axis("off")
        F.text(xh - 2.4, Y + hh / 2, "Vapour sources", fontsize=8.5, rotation=90, ha="center", va="center")
        F.letter(xh - 4.5, Y - (9.0 if r == 0 else 6.4), "de"[r])
        F.text(xh, Y - (6.4 if r == 0 else 3.0), lb, fontsize=9, va="center")
        if r == 0:
            [
                F.text(
                    xh + np.mean(mid[k]) / tot * wh,
                    Y - 0.6,
                    str(i_ + 1),
                    fontsize=8.5,
                    ha="center",
                    va="bottom",
                )
                for i_, k in enumerate(od)
            ]
    yk = H - 6.2
    cw = 40
    xq = W - 1 - cw - 4
    c_ = F.ax(xq, yk, cw, 2.2)
    c_.imshow(np.linspace(-4, 13, 400)[None], aspect="auto", cmap=cmh, norm=nr, extent=[-4, 13, 0, 1])
    c_.set_yticks([])
    c_.set_xticks([-4, 0, 4, 8, 12])
    c_.set_xticklabels(["−4", "0", "4", "8", "12"])
    c_.tick_params(axis="x", length=1.8, pad=1.2)
    [sp.set_visible(False) for sp in c_.spines.values()]
    F.text(xq - 2.5, yk + 1.1, "Rise in the share (%)", fontsize=9, ha="right", va="center")
    return F


if __name__ == "__main__":
    done(fig(), "Fig8")
