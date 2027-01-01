"""Figure 2: river water by source ocean, the exchange among oceans, and ten river basins at one scale."""

from common import *
from flows import chord
import pandas as pd


def fig():
    W, H = 180, 153
    F = fk.Fig(W, H)
    x0 = 8.6
    yb = 6.6
    ax, h = gmap(F, x0, yb, W - x0 - 0.6)
    seas2(ax)
    relief(ax)
    grid(ax, al=0.35)
    mm = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (W - x0 - 0.6)
    names = [
        ("Pacific", -141, 12, "P"),
        ("Atlantic", -36, 31, "A"),
        ("Indian", 80, -27, "I"),
        ("Pacific", 166, 20, "P"),
        ("Arctic", -3, 77.5, "R"),
    ]
    av = []
    for n, a, b, k in names:
        x, y = xy(ax, a, b)
        av.append((x - 9 * mm, y - 3.1 * mm, x + 9 * mm, y + 3.1 * mm))
    N = net()
    q = N["q"].astype(float)
    Q = q.sum(1)
    sh = q / np.maximum(Q, 1e-9)[:, None]
    K = np.load(M + "obs.npz")["K"]
    vapour2(ax, n=4600, steps=42, lw=0.5, amax=0.74, avoid=av, seed=5)
    draw(ax, pale(blend(sh, [OD[k] for k in K4])), WQ(Q), (Q > 0.5) & (N["oc"] < 5), z=4)
    coast(ax, 0.28, ec="#8f9aa4", z=3.5)
    for n, a, b, k in names:
        x, y = xy(ax, a, b)
        ax.text(x, y, n, color=mix(OD[k], 0.72, "#26323d"), fontsize=9, ha="center", va="center", zorder=8)
    F.letter(0, 0.4, "a")
    F.text(x0, 2.6, "Water evaporated from", fontsize=9, va="center")
    x = okey(F, x0 + 34.5, 2.6)
    x += 3
    F.text(x, 2.6, "Flow (km$^3$ yr$^{-1}$)", fontsize=9, va="center")
    x += 24.4
    for v, t in ((10, "10"), (300, "300"), (6000, "6,000")):
        ln(F, x, 2.6, 3.8, color="#7d8791", lw=WQ(v))
        F.text(x + 4.7, 2.6, t, fontsize=8.5, va="center")
        x += 9.4 if v < 100 else 11.0
    y2 = yb + h + 3.6
    F.letter(0, y2 - 0.8, "b")
    S = 58.0
    a = F.ax(1.5, y2 + 1.5, S, S)
    a.set_xlim(-1.27, 1.27)
    a.set_ylim(-1.27, 1.27)
    a.axis("off")
    pos, sc = chord(a, K, [OD[k] for k in K4])
    for k, (p0, p1, p2) in pos.items():
        m = (p0 + p2) / 2
        r = 1.06
        X, Y = r * np.cos(np.deg2rad(m)), r * np.sin(np.deg2rad(m))
        rot = m - 90 if Y > 0 else m + 90
        nt = (K[k].sum() - K[:, k].sum()) / 31557
        tx = f"{abs(nt):.2f}"
        a.text(
            X,
            Y,
            OCN[K4[k]] + "\n" + ("0" if tx == "0.00" else ("+" if nt > 0 else "−") + tx) + " Sv",
            fontsize=8.5,
            ha="center",
            va="bottom" if Y > 0 else "top",
            rotation=rot,
            rotation_mode="anchor",
            linespacing=1.02,
        )
    ky = H - 1.9
    sw(F, 9, ky, GREY, "supplied")
    F.f.add_artist(
        Rectangle((31 / W, 1 - (ky + 1) / H), 4.2 / W, 2.0 / H, fc=GREY, ec="white", hatch="///////", lw=0)
    )
    F.text(36.2, ky, "received", fontsize=8.5, va="center")
    B = pd.read_csv(M + "basins158.csv")
    home = lambda a, b: 100 * B.home.iloc[int(np.argmin((B.mla - a) ** 2 + (B.mlo - b) ** 2))]
    G = [
        ("Amazon", -0.71, -51.04),
        ("Paraná", -33.96, -58.54),
        ("Orinoco", 8.54, -60.96),
        ("Columbia", 46.29, -123.46),
        ("Ganges", 23.21, 90.62),
        ("Congo", -6.04, 12.46),
        ("Mississippi", 29.54, -89.71),
        ("Yangtze", 31.96, 120.21),
        ("Yenisei", 69.6, 84.5),
        ("Mackenzie", 69.21, -135.12),
    ]
    xc = 66.0
    F.letter(xc - 4, y2 - 0.8, "c")
    MM = [mouth(a_, b_) for _, a_, b_ in G]
    E = [extent(m) for m in MM]
    LW = [width(F, n) + 0.6 for n, _, _ in G]
    avail = W - 0.6 - xc
    gp = 3.0
    km = max(
        next(
            k
            for k in np.arange(80, 220, 0.5)
            if sum(max(E[i][0] / k + 0.6, LW[i]) for i in R_) + gp * (len(R_) - 1) <= avail
        )
        for R_ in (range(5), range(5, 10))
    )
    hr = [max(E[i][1] for i in R_) / km for R_ in (range(5), range(5, 10))]
    top = y2 + 4.6
    lab = 8.2
    free = H - 3.2 - top - sum(hr) - 2 * lab
    Y = top
    for r, R_ in enumerate((range(5), range(5, 10))):
        cw = [max(E[i][0] / km + 0.6, LW[i]) for i in R_]
        g = (avail - sum(cw)) / 4
        X = xc
        for c_, i in zip(cw, R_):
            n, a_, b_ = G[i]
            portrait(F, X, Y + lab, c_, hr[r] + 1, MM[i], km)
            F.text(X + c_ / 2, Y + 1.9, n, fontsize=8.5, ha="center", va="center")
            F.text(
                X + c_ / 2,
                Y + 5.8,
                f"{home(a_,b_):.0f}%",
                fontsize=8.5,
                ha="center",
                va="center",
                color=mix(OD[K4[int(N["oc"][MM[i]]) - 1]], 0.8, "#26323d"),
            )
            X += c_ + g
        Y += lab + hr[r] + max(free, 0) * 0.6
    F.text(xc + 2, y2 + 1.4, "Returning to the source ocean", fontsize=9, va="center")
    L = 1000 / km
    ln(F, W - 1 - L, y2 + 1.4, L, color=INK, lw=1.2)
    F.text(W - 2.2 - L, y2 + 1.4, "1,000 km", fontsize=8.5, ha="right", va="center")
    return F


if __name__ == "__main__":
    done(fig(), "Fig2")
