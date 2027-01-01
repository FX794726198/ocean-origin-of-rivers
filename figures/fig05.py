"""Figure 5: course of large river basins against the vapour flux, and the same divides under reversed winds."""

from common import *
from vapour_river import basemap, BR
from evaporation import fields
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import matplotlib.pyplot as plt


def fig():
    B = pd.read_csv(M + "basins158.csv")
    N = net()
    rt = root()
    roots = np.where(N["dn"] == np.arange(len(rt)))[0]
    lut = np.full(len(rt), np.nan, "f4")
    for i in range(len(B)):
        lut[roots[np.argmin(np.hypot(N["la"][roots] - B.mla[i], N["lo"][roots] - B.mlo[i]))]] = B.cos[i]
    val = lut[rt]
    g = np.full((2160, 4320), np.nan, "f4")
    I = ((90 - N["la"]) * 12).astype(int).clip(0, 2159)
    J = ((N["lo"] % 360) * 12).astype(int) % 4320
    g[I, J] = val
    W, H = 180, 158
    F = fk.Fig(W, H)
    x0 = 8.6
    yb = 6.6
    ax, h = gmap(F, x0, yb, W - x0 - 0.6)
    seas2(ax, t=0.13)
    relief(ax, base="#f4f1ea", k=0.5)
    cm = LinearSegmentedColormap.from_list(
        "a", [mix(RE, 0.95), mix(RE, 0.62), "#efeae0", mix(TR, 0.60), mix(TR, 0.95)]
    )
    im = cm(np.nan_to_num(g) / 2 + 0.5)
    im[..., 3] = np.isfinite(g)
    raster(ax, im, z=2.3, res=3600)
    r_, _ = shade()
    t = r_ / np.sin(np.pi / 4) - 1
    sh = np.ones((*r_.shape, 4))
    sh[..., :3] = to_rgb("#4e4a42")
    sh[..., 3] = np.clip(-t * 0.8, 0, 0.38)
    raster(ax, sh, z=2.5)
    Q = N["q"].sum(1)
    draw(ax, np.tile((1, 1, 1, 0.9), (len(Q), 1)), WQ(Q) * 0.62, (Q > 6) & np.isfinite(val), z=3)
    coast(ax, 0.28, ec="#8f9aa4", z=3.5)
    grid(ax, al=0.3)
    Z = fields()
    u, v = Z["qe"].sum(-1), Z["qn"].sum(-1)
    gg = lambda a: gaussian_filter(a, 1.2, mode=("nearest", "wrap"))
    u, v = gg(u), gg(v)
    o = np.argsort((Z["lon"] + 180) % 360 - 180)
    lo = ((Z["lon"] + 180) % 360 - 180)[o]
    j = slice(None, None, -1)
    n0 = len(ax.patches)
    q = ax.streamplot(
        lo[::2],
        Z["lat"][j][::2],
        u[j][:, o][::2, ::2],
        v[j][:, o][::2, ::2],
        transform=PC,
        density=(3.0, 1.7),
        color="#5f6d7a",
        linewidth=0.5,
        arrowsize=0.6,
        arrowstyle="-|>",
        zorder=4.5,
        minlength=0.12,
    )
    q.lines.set_alpha(0.6)
    q.lines.set_clip_path(ax._rim, ax.transData)
    for p in ax.patches[n0:]:
        p.set_alpha(0.8)
        p.set_clip_path(ax._rim, ax.transData)
    F.letter(0, 0.4, "a")
    F.text(x0, 2.6, "Course of the river basin", fontsize=9, va="center")
    c = F.ax(x0 + 54, 1.5, 32, 2.2)
    c.imshow(np.linspace(0, 1, 300)[None], aspect="auto", cmap=cm, extent=[-1, 1, 0, 1])
    c.set_yticks([])
    c.set_xticks([])
    [s.set_visible(False) for s in c.spines.values()]
    F.text(x0 + 53, 2.6, "against", fontsize=8.5, ha="right", va="center")
    F.text(x0 + 87, 2.6, "with the vapour", fontsize=8.5, va="center")
    x = x0 + 117
    a = F.ax(x, 1.5, 8, 2.2)
    a.set_xlim(0, 8)
    a.set_ylim(0, 2.2)
    a.axis("off")
    a.annotate(
        "",
        xy=(7.6, 1.1),
        xytext=(0, 1.1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=.14,head_length=.3", color="#5f6d7a", lw=0.8, shrinkA=0, shrinkB=0
        ),
    )
    F.text(x + 9, 2.6, "Vapour transport", fontsize=8.5, va="center")
    # lower row: three tiles of equal width
    y2 = yb + h + 9.0
    gp = 9.5
    w = (W - x0 - 0.6 - 2 * gp) / 3
    X = [x0 + k * (w + gp) for k in range(3)]
    th = np.degrees(np.arccos(np.clip(B.cos, -1, 1)))
    r = 100 * B.home
    F.letter(0, y2 - 5.6, "b")
    R = w / 2
    a = F.ax(X[0], y2, w, R)
    r0 = 0.20
    f = lambda v: r0 + (1 - r0) * np.asarray(v, float) / 100
    P_ = lambda t, v: (
        np.cos(np.deg2rad(np.asarray(t, float))) * f(v),
        np.sin(np.deg2rad(np.asarray(t, float))) * f(v),
    )
    a.set_xlim(-1.0, 1.0)
    a.set_ylim(0, 1.0)
    a.axis("off")
    tt = np.linspace(0, 180, 200)
    for t0, t1, c in ((0, 72.54, mix(TR, 0.13)), (107.46, 180, mix(RE, 0.16))):
        t = np.linspace(t0, t1, 80)
        a.add_patch(
            plt.Polygon(
                np.r_[np.c_[P_(t, np.full(80, 100))], np.c_[P_(t[::-1], np.full(80, 0))]],
                fc=c,
                ec="none",
                zorder=0,
            )
        )
    for v in (0, 50, 100):
        a.plot(
            *P_(tt, np.full(200, v)),
            color="#aab2ba",
            lw=0.45 if v != 100 else 0.7,
            ls="-" if v != 50 else (0, (3, 2)),
            zorder=1,
            clip_on=False,
        )
    s = 1.2 + 26 * np.sqrt(B.R_km3 / 6453)
    o = np.argsort(-s.values)
    xx, yy = P_(th, r)
    C = [OD[K4[int(k) - 1]] for k in B.oc]
    a.scatter(
        xx[o],
        yy[o],
        s=s.values[o] * 1.9,
        c=[C[i] for i in o],
        ec="white",
        lw=0.35,
        zorder=3,
        clip_on=False,
        alpha=0.95,
    )
    for t0, t1, m in ((0, 72.54, B.cos > 0.3), (107.46, 180, B.cos < -0.3)):
        v = np.median(r[m])
        t = np.linspace(t0, t1, 80)
        a.plot(*P_(t, np.full(80, v)), color=SLATE, lw=2.2, zorder=5, solid_capstyle="butt", clip_on=False)
    for v in (0, 50, 100):
        for t in (0, 180):
            a.text(
                P_(t, v)[0],
                -0.05,
                f"{v}",
                fontsize=8.5,
                ha="center" if v != 100 else ("right" if t == 0 else "left"),
                va="top",
                clip_on=False,
            )
    a.annotate(
        "",
        xy=(0.15, 0.06),
        xytext=(-0.15, 0.06),
        arrowprops=dict(
            arrowstyle="-|>,head_width=.17,head_length=.36", color=GREY, lw=1.5, shrinkA=0, shrinkB=0
        ),
    )
    F.text(X[0] + R, y2 + R + 7.4, "Returning to source ocean (%)", fontsize=9, ha="center", va="center")
    F.text(X[0] + 0.5, y2 + 1.2, "Against", fontsize=8.5, ha="left", va="center")
    F.text(X[0] + w - 0.5, y2 + 1.2, "With", fontsize=8.5, ha="right", va="center")
    gl = np.load(M + "today.npz")["gl"]
    rv = np.load(M + "reversed_winds.npz")["s"].astype(float)
    S = np.load(M + "si.npz", allow_pickle=True)
    Ks = (np.load(M + "obs.npz")["K"], S["K_rev"])
    for i, (q, t) in enumerate(((Z["s"], "Actual winds"), (rv, "Reversed winds"))):
        ax2, h2 = basemap(F, X[i + 1], y2, w, q, Z, gl, lab=False)
        divides(ax2, 0.5)
        F.letter(X[i + 1] - 6.5, y2 - 5.6, "cd"[i])
        K = Ks[i]
        m = 100 * (1 - np.trace(K) / K.sum())
        F.text(X[i + 1], y2 - 3.2, f"{t}, {m:.0f}% transferred", fontsize=9, va="center")
    yk = y2 + h2 + 3.0
    xk = X[1]
    bw = (2 * w + gp - 69) / 5
    xk = X[1] + 66
    F.text(X[1], yk + 1.2, "Runoff returning to its source ocean (%)", fontsize=9, va="center")
    for i in range(5):
        F.f.add_artist(
            Rectangle(((xk + i * bw) / W, 1 - (yk + 2.4) / H), bw / W, 2.4 / H, fc=BR.colors[i], ec="none")
        )
    for i, t in enumerate(["0", "20", "40", "60", "80", "100"]):
        F.text(xk + i * bw, yk + 3.0, t, fontsize=8.5, ha="center", va="top")
    y3 = yk + 10.5
    h3 = H - y3 - 5.2
    for i, K in enumerate(Ks):
        a = F.ax(X[i + 1] + (9 if i == 0 else 9), y3, w - 9, h3)
        v = (K.sum(1) - K.sum(0)) / 31557
        for j, k in enumerate(K4):
            a.bar(j, v[j], 0.62, color=OD[k], lw=0)
        a.axhline(0, color=INK, lw=0.6)
        a.set_xlim(-0.5, 3.5)
        a.set_ylim(-0.27, 0.27)
        a.set_yticks([-0.2, 0, 0.2])
        a.set_yticklabels(["−0.2", "0", "0.2"])
        a.set_xticks(range(4))
        a.set_xticklabels([OCN[k] for k in K4])
        a.tick_params(axis="x", length=0)
        a.spines["bottom"].set_visible(False)
        a.set_ylabel("Net (Sv)", labelpad=0)
    # medians by group, under the fan
    F.text(X[0] + R, y2 + R + 7.4, "", fontsize=9)
    a = F.ax(X[0] + 15, y3, w - 15, h3)
    wt = B.R_km3
    for y, (m, c) in enumerate(((B.cos < -0.3, RE), (B.cos.abs() <= 0.3, "#b9b3a6"), (B.cos > 0.3, TR))):
        v = 100 * (B.home * wt)[m].sum() / wt[m].sum()
        a.barh(y, v, 0.6, color=mix(c, 0.85), lw=0)
        a.scatter(np.median(r[m]), y, s=22, marker="D", color="white", ec=INK, lw=0.9, zorder=4)
    a.set_ylim(2.55, -0.55)
    a.set_yticks(range(3))
    a.set_yticklabels(["Against", "Across", "With"])
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 100)
    a.set_xticks([0, 50, 100])
    return F


if __name__ == "__main__":
    done(fig(), "Fig5")
