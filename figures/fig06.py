"""Figure 6: where transferred and returning river water change, warming curves, and the origin of gained and lost water."""

from common import *

WC = lambda d: np.clip(0.16 + 0.23 * np.abs(d) ** 0.44, 0.2, 5.2)


def fig():
    N = net()
    dq = N["dq"].astype(float)
    dq = np.where(np.isfinite(dq), dq, 0)
    oc = N["oc"]
    self_ = N["dn"] == np.arange(len(oc))
    W, H = 180, 176
    F = fk.Fig(W, H)
    x0 = 8.6
    w = 124.0
    y = 6.6
    hs = []
    lat = np.arange(-56, 84, 4.0) + 2
    loc = dq.copy()
    e = np.where(~self_)[0]
    for k in (0, 1):
        loc[:, k] -= np.bincount(N["dn"][e], dq[e, k], len(oc))
    loc[oc >= 5] = 0
    b_ = ((N["la"] + 56) // 4).astype(int).clip(0, len(lat) - 1)
    pm = {q: mix(OD[q], 0.13) for q in K4}
    for i, (c, lt, nm) in enumerate(
        (
            (HOT, "a", "River water entering another ocean"),
            (ICE, "c", "River water returning to its source ocean"),
        )
    ):
        ax, h = gmap(F, x0, y, w, lab=True)
        seas2(ax, k=0.45, pal=pm, deep=0.07)
        relief(ax, k=0.9)
        grid(ax, al=0.3)
        d = dq[:, 1 - i]
        col = np.where(d[:, None] > 0, np.array(to_rgb(c))[None], np.array(to_rgb(LOSS))[None])
        al = np.clip(0.45 + 0.30 * np.log10(np.abs(d) + 1e-6) + 0.3, 0.25, 1)
        draw(ax, pale(np.c_[col, al]), WC(d) * 1.06, (np.abs(d) > 0.12) & (oc < 5), z=4)
        coast(ax, 0.28, ec="#9aa3ab", z=3.5)
        F.letter(0, y - 6.2, lt)
        F.text(x0, y - 3.0, nm, fontsize=9, va="center")
        hs.append((y, h))
        # latitude profile on the vertical axis of the map
        xp = x0 + w + 9.0
        wp = W - xp - 2.0
        a = F.ax(xp, y, wp, h)
        Y = lambda v: xy(ax, CL, v)[1] if "CL" in globals() else xy(ax, 0, v)[1]
        a.set_ylim(ax.get_ylim())
        v = loc[:, 1 - i]
        up = np.bincount(b_, np.clip(v, 0, None), len(lat)) / 4
        dn = np.bincount(b_, np.clip(v, None, 0), len(lat)) / 4
        for j, l in enumerate(lat):
            y0_, y1_ = Y(l - 1.75), Y(l + 1.75)
            a.add_patch(Rectangle((0, y0_), up[j], y1_ - y0_, fc=c, ec="none", zorder=2))
            a.add_patch(Rectangle((dn[j], y0_), -dn[j], y1_ - y0_, fc=LOSS, ec="none", zorder=2))
        a.axvline(0, color=INK, lw=0.6, zorder=4)
        a.set_yticks([Y(q) for q in (-30, 0, 30, 60)])
        a.set_yticklabels([])
        a.set_xlim(-66, 86)
        a.set_xticks([-50, 0, 50])
        a.set_xticklabels(["−50", "0", "50"])
        F.letter(xp - 4.4, y - 6.2, "bd"[i])
        a.set_xlabel("Change (km$^3$ yr$^{-1}$ per °)", labelpad=1.5) if i == 1 else a.set_xticklabels([])
        [a.axhline(Y(q), color="#c9d0d6", lw=0.4, ls=(0, (3, 2)), zorder=0) for q in (-30, 0, 30, 60)]
        y += h + (8.6 if i == 0 else 0)
    yl = y + 4.2
    X = x0
    F.text(X, yl, "Change (km$^3$ yr$^{-1}$)", fontsize=9, va="center")
    X += 32
    for v, t, dx in ((3, "3", 10.5), (30, "30", 12), (300, "300", 16)):
        ln(F, X, yl, 4.4, color="#8b949c", lw=WC(v))
        F.text(X + 5.4, yl, t, fontsize=8.5, va="center")
        X += dx
    F.f.add_artist(Rectangle((X / W, 1 - (yl + 1) / H), 2.6 / W, 2 / H, fc=HOT, ec="none"))
    F.f.add_artist(Rectangle(((X + 2.6) / W, 1 - (yl + 1) / H), 2.6 / W, 2 / H, fc=ICE, ec="none"))
    F.text(X + 6.2, yl, "increase", fontsize=8.5, va="center")
    X += 23
    sw(F, X, yl, LOSS, "decrease", w=5.2)
    yb = yl + 13.0
    hb = H - yb - 9.0
    # e warming curves
    q = np.load(M + "warmcurves.npz")
    T = q["axT"]
    F.letter(0, yb - 7.6, "e")
    a = F.ax(x0 + 4, yb, 62, hb)
    rng = np.random.default_rng(2)
    for A, ls, lw, sc in ((q["c5"], "-", 2.4, 1), (q["c2"], (0, (2.2, 1.2)), 1.5, 0)):
        k = (np.isfinite(A[..., 0]).sum(0) >= 30) & (T >= 0.5)
        for c, col in ((1, RE), (0, TR)):
            v = A[:, k, c]
            mm = np.nanmean(v, 0)
            t0 = T[k]
            if sc:
                bs = np.array([np.nanmean(v[rng.integers(0, len(v), len(v))], 0) for _ in range(2000)])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
                p1, p9 = np.nanpercentile(v, [10, 90], axis=0)
                a.fill_between(t0, p1, p9, color=mix(col, 0.17), lw=0, zorder=1)
                a.fill_between(t0, lo, hi, color=mix(col, 0.45), lw=0, zorder=2)
            a.plot(
                t0,
                mm,
                color=col if sc else mix(col, 0.75, "#33404c"),
                lw=lw,
                ls=ls,
                zorder=4 + (1 - sc),
                solid_capstyle="butt",
            )
    a.axhline(0, color=INK, lw=0.6, zorder=3)
    a.set_xlim(0.75, 3.75)
    a.set_ylim(-9, 29)
    a.set_yticks([0, 10, 20])
    a.set_xticks([1, 2, 3])
    a.set_xlabel("Warming (°C)", labelpad=1.5)
    a.set_ylabel("Change (%)", labelpad=1)
    a.text(
        0.035,
        0.955,
        "Entering another ocean",
        transform=a.transAxes,
        color=mix(TR, 0.85, "#33404c"),
        fontsize=8.5,
        ha="left",
        va="top",
    )
    a.text(
        0.97,
        0.045,
        "Returning",
        transform=a.transAxes,
        color=mix(RE, 0.85, "#33404c"),
        fontsize=8.5,
        ha="right",
        va="bottom",
    )
    for ls, lw, t, dx in (("-", 2.0, "SSP5-8.5", 0), ((0, (2.2, 1.2)), 1.5, "SSP2-4.5", 24.0)):
        ln(F, x0 + 4 + dx, yb - 4.2, 6, color=SLATE, lw=lw, ls=ls)
        F.text(x0 + 4 + dx + 7.2, yb - 4.2, t, fontsize=8.5, va="center")
    # f origin of gained and lost water
    R = np.load(M + "gainloss2.npz", allow_pickle=True)["R_main"].astype(float)
    v = R.mean(0)
    xf = x0 + 4 + 62 + 18
    wf = 36
    F.letter(xf - 12.5, yb - 7.6, "f")
    a = F.ax(xf, yb, wf, hb)
    gap = 0.10
    k = (1 - gap) / (v[0] + v[2])
    x_ = 0
    xt = []
    for q_, p in ((v[0], v[1]), (v[2], v[3])):
        bw = q_ * k
        a.add_patch(Rectangle((x_, 0), bw, p, fc=TR, ec="none", zorder=2))
        a.add_patch(Rectangle((x_, p), bw, 100 - p, fc=mix(RE, 0.55), ec="none", zorder=2))
        a.text(
            x_ + bw / 2,
            p / 2,
            f"{p:.0f}",
            color="white",
            fontsize=11,
            ha="center",
            va="center",
            zorder=5,
            fontweight="bold",
        )
        xt.append(x_ + bw / 2)
        x_ += bw + gap
    a.set_xlim(-0.03, 1.0)
    a.set_ylim(0, 100)
    a.set_xticks(xt)
    a.set_xticklabels(["Gained", "Lost"])
    a.tick_params(axis="x", length=0, pad=2.5)
    a.set_yticks([0, 50, 100])
    a.set_ylabel("River water (%)", labelpad=1)
    sw(F, xf - 2, yb - 4.2, TR, "another ocean", w=3.4)
    sw(F, xf + 25, yb - 4.2, mix(RE, 0.55), "own", w=3.4)
    # g each simulation
    z = np.load(M + "gainloss2_ghm.npz", allow_pickle=True)["A"]
    xg = xf + wf + 17
    wg = W - xg - 2
    F.letter(xg - 13, yb - 7.6, "g")
    a = F.ax(xg, yb, wg, hb)
    s_ = z.sum(1)
    h2 = np.c_[100 * s_[:, 1] / s_[:, 0], 100 * s_[:, 3] / s_[:, 2]]
    a.fill_between([0, 80], [0, 80], [80, 80], color=mix(TR, 0.07), lw=0, zorder=0)
    a.plot([0, 80], [0, 80], color=SLATE, lw=0.8, ls=(0, (4, 2)), zorder=1)
    a.scatter(h2[:, 1], h2[:, 0], s=13, color=GREY, ec="white", lw=0.4, zorder=3)
    a.scatter(R[:, 3], R[:, 1], s=22, color=TR, ec="white", lw=0.5, zorder=4)
    a.set_xlim(0, 62)
    a.set_ylim(0, 70)
    a.set_xticks([0, 20, 40, 60])
    a.set_yticks([0, 20, 40, 60])
    a.set_xlabel("In lost water (%)", labelpad=1.5)
    a.set_ylabel("In gained water (%)", labelpad=1)
    X = xg - 3
    for c, t, dx in ((TR, "climate", 16.5), (GREY, "hydrology", 0)):
        F.f.add_artist(
            mpl.lines.Line2D(
                [(X + 1) / W], [1 - (yb - 4.2) / H], marker="o", ms=4.6, mfc=c, mec="white", mew=0.5, lw=0
            )
        )
        F.text(X + 3.2, yb - 4.2, t, fontsize=8.5, va="center")
        X += dx
    return F


if __name__ == "__main__":
    done(fig(), "Fig6")
