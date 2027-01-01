"""Figure 9: journeys of the additional river water, its routes, and the change for every ocean."""

from common import *
from journeys import journeys, sankey, CS


def fig():
    z = np.load(M + "warm.npz", allow_pickle=True)
    A = z["A"]
    dA = A[:, 1] - A[:, 0]
    W, H = 180, 162
    F = fk.Fig(W, H)
    x0 = 8.6
    w = W - x0 - 0.6
    y0 = 6.6
    ax, h = gmap(F, x0, y0, w)
    seas2(ax, t=0.10, k=0.45, pal={q: mix(OD[q], 0.10) for q in K4}, deep=0.06)
    relief(ax, k=0.9)
    grid(ax, al=0.3)
    N, wd, cnt = journeys(ax)
    coast(ax, 0.25, ec="#8f9aa4", z=2.6)
    F.letter(0, 0.4, "a")
    x = x0
    F.text(x, 2.9, "Vapour from its source ocean", fontsize=9, va="center")
    x += 44.5
    for q in (-0.8, 0, 0.8):
        ln(F, x, 2.9 + q, 9, color="#8b949c", lw=0.6, alpha=0.7)
    x += 14
    F.text(x, 2.9, "River to another ocean", fontsize=9, va="center")
    x += 34.8
    ln(F, x, 2.9, 8, color="#8b949c", lw=2.2)
    okey(F, x + 13, 2.9, dx=dict(A=18.4, P=16.8, I=15.8, R=17.4))
    yb = y0 + h + 12.5
    hb = H - yb - 2.0
    F.letter(0, yb - 9.2, "b")
    x1 = 21
    wb = 80
    a = F.ax(x1, yb, wb, hb)
    a.set_xlim(0, wb)
    a.set_ylim(hb, 0)
    a.axis("off")
    sankey(F, a, dA, CS)
    for x_, t_ in ((x1 + 1.7, "Source"), (x1 + wb / 2, "Land"), (x1 + wb - 1.7, "Receives")):
        F.text(x_, yb - 4.4, t_, fontsize=9, ha="center", va="center")
    X = A.sum(2)
    off = X * (1 - np.eye(4))
    rc = (off[:, 1] - off[:, 0]).sum(2) / 1e3
    su = (off[:, 1] - off[:, 0]).sum(1) / 1e3
    xc = 137
    wc = W - xc - 1.5
    F.letter(xc - 15, yb - 9.2, "c")
    hh = hb - 9
    a = F.ax(xc, yb, wc, hh)
    for j, k in enumerate((3, 0, 1, 2)):
        for v, o, ht in ((rc[:, k], -0.2, 1), (su[:, k], 0.2, 0)):
            q = ci(v)
            a.barh(
                j + o,
                q[0],
                0.36,
                color=OD[K4[k]] if ht else "white",
                ec=OD[K4[k]],
                lw=0 if ht else 1.0,
                zorder=2,
            )
            a.plot(q[1:], [j + o] * 2, color=INK, lw=1.0, zorder=4)
    a.axvline(0, color=INK, lw=0.6, zorder=5)
    a.set_yticks(range(4))
    a.set_yticklabels([OCN[K4[k]] for k in (3, 0, 1, 2)])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_ylim(3.5, -0.5)
    a.set_xlim(0, 1.3)
    a.set_xticks([0, 0.5, 1])
    a.set_xticklabels(["0", "0.5", "1"])
    a.set_xlabel("Change (10$^3$ km$^3$ yr$^{-1}$)", labelpad=1.5)
    sw(F, xc, yb - 4.4, GREY, "received", ec=GREY, lw=0.9)
    sw(F, xc + 20.5, yb - 4.4, "white", "supplied", ec=GREY, lw=0.9)
    return F


if __name__ == "__main__":
    done(fig(), "Fig9")
