"""Figure 4: relief blocks with rivers coloured by the source of their water and the vapour above them."""

from common import *
import json
import matplotlib.pyplot as plt


def block(F, nm, x, y, w, let):
    j = json.load(open(M + f"relief/{nm}.json"))
    im = np.load(M + f"relief/{nm}.npz")["im"]
    x0, x1, y0, y1 = j["ext"]
    im = im[y0 : y1 + 1, x0 : x1 + 1]
    h = w * (y1 - y0) / (x1 - x0)
    a = F.ax(x, y, w, h)
    a.imshow(im, extent=[x0, x1, y1, y0], interpolation="antialiased", aspect="auto")
    a.axis("off")
    s = (x1 - x0) / w
    an = j["an"]
    f = lambda v, neg, pos: f"{abs(int(v))}°{pos if int(v)>0 else neg if int(v)<0 else ''}"
    for k, (px, py) in an["front"].items():
        if px > x1 - 4 * s or px < x0 + 4 * s:
            continue
        a.plot([px, px], [py, py + 1.1 * s], color=INK, lw=0.55, clip_on=False)
        a.text(px, py + 1.5 * s, f(k, "W", "E"), fontsize=8.5, ha="center", va="top", clip_on=False)
    for k, (px, py) in an["side"].items():
        a.plot([px, px - 1.1 * s], [py, py], color=INK, lw=0.55, clip_on=False)
        a.text(px - 1.6 * s, py, f(k, "S", "N"), fontsize=8.5, ha="right", va="center", clip_on=False)
    for t, px, py in an["lab"]:
        a.text(
            px,
            py,
            t,
            fontsize=9,
            color=mix(OD[dict(Atlantic="A", Pacific="P", Indian="I", Arctic="R")[t]], 0.70, "#26323d"),
            ha="center",
            va="center",
        )
    (k0, l0), (k1, l1) = an["km"]
    L = (k1 - k0) / s
    yb = y + (max(q[1] for q in an["front"].values()) - y0) / s + 7.2
    X1 = x + w
    ln(F, X1 - L, yb, L, color=INK, lw=1.2)
    F.text(X1 - L - 1.2, yb, "1,000 km", fontsize=8.5, ha="right", va="center")
    xn = X1 - L - 18
    a.annotate(
        "",
        xy=(x0 + (xn - x) * s, y0 + (yb - 1.7 - y) * s),
        xytext=(x0 + (xn - x) * s, y0 + (yb + 1.7 - y) * s),
        arrowprops=dict(
            arrowstyle="-|>,head_width=.16,head_length=.34", color=INK, lw=0.9, shrinkA=0, shrinkB=0
        ),
        annotation_clip=False,
    )
    F.text(xn - 1.3, yb, "N", fontsize=8.5, ha="right", va="center")
    a.set_xlim(x0, x1)
    a.set_ylim(y1, y0)
    F.letter(x - 8.6, y - (6.4 if let == "a" else 5.6), let)
    return h


def fig():
    e = {n: json.load(open(M + f"relief/{n}.json"))["ext"] for n in ("africa", "asia", "north_america")}
    W = 180
    x = 8.8
    w1 = W - x - 0.6
    h1 = w1 * (e["africa"][3] - e["africa"][2]) / (e["africa"][1] - e["africa"][0])
    gap = 11.0
    r = lambda n: (e[n][3] - e[n][2]) / (e[n][1] - e[n][0])
    tot = w1 - gap
    hh = tot / (1 / r("asia") + 1 / r("north_america"))
    wa, wn = hh / r("asia"), hh / r("north_america")
    y1 = 7.2
    y2 = y1 + h1 + 12.6
    H = y2 + hh + 10.0
    F = fk.Fig(W, H)
    F.letter(0, 0.4, "a") if 0 else None
    F.text(x, 2.6, "Water evaporated from", fontsize=9, va="center")
    q = okey(F, x + 34.5, 2.6) + 2
    a = F.ax(q, 1.3, 7, 2.6)
    a.set_xlim(0, 7)
    a.set_ylim(0, 2.6)
    a.axis("off")
    a.add_patch(
        plt.Polygon(
            [(0, 0.95), (4.6, 0.8), (4.6, 0.2), (7, 1.3), (4.6, 2.4), (4.6, 1.8), (0, 1.65)],
            fc=GREY,
            ec="none",
        )
    )
    F.text(q + 8, 2.6, "Vapour", fontsize=8.5, va="center")
    q += 21.5
    F.f.add_artist(Rectangle((q / W, 1 - 3.9 / H), 6 / W, 2.6 / H, fc="#efebe1", ec="none"))
    ln(F, q, 2.6, 6, color="#3f4b57", lw=1.5)
    F.text(q + 7, 2.6, "Divide", fontsize=8.5, va="center")
    block(F, "africa", x, y1, w1, "a")
    block(F, "asia", x, y2, wa, "b")
    block(F, "north_america", x + wa + gap, y2, wn, "c")
    return F


if __name__ == "__main__":
    done(fig(), "Fig4")
