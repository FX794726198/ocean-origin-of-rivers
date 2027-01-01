"""Draws every figure of the appendices."""

import sys
from appendix_panels import *


def hydro():  # change of the three shares in each hydrological model
    z = np.load(M + "isimip47.npz", allow_pickle=True)
    T = pd.DataFrame(z["T"], columns=[str(c) for c in z["cols"]])
    T["hm"] = [str(x) for x in z["hm"]]
    H = T.groupby("hm").dG.mean().sort_values(ascending=False).index.tolist()
    F = fk.Fig(180, 70)
    yb = 6.5
    hb = F.H - yb - 10
    x0 = 30
    w = (180 - x0 - 8) / 3
    for j, (c, t, col) in enumerate(
        (("dG", "All rivers", CROSS), ("dA", "Atlantic rivers", OC["A"]), ("dR", "Arctic rivers", OC["R"]))
    ):
        x = x0 + j * (w + 4)
        a = F.ax(x, yb, w, hb)
        F.letter(0 if j == 0 else x - 4.2, 0.4, "abc"[j])
        F.text(x, 2.9, t, fontsize=9, va="center")
        for r, k in enumerate(H):
            v = T[T.hm == k][c].values
            a.plot([v.min(), v.max()], [r, r], color=mix(col, 0.28), lw=1.6, zorder=1, solid_capstyle="round")
            a.scatter(v, np.full(len(v), r), s=13, color=mix(col, 0.5), lw=0, zorder=2)
            a.scatter(v.mean(), r, s=26, marker="D", color=col, ec="white", lw=0.5, zorder=4)
        a.axvline(0, color=INK, lw=0.6)
        a.set_ylim(len(H) - 0.4, -0.6)
        a.set_yticks(range(len(H)))
        a.set_yticklabels([NAME[k].replace("INTEG", "INTEG") for k in H] if j == 0 else [])
        a.tick_params(axis="y", length=0)
        a.set_xlim(*LIM[c][0])
        a.set_xticks(LIM[c][1])
        a.set_xticklabels([mn(q) for q in LIM[c][1]])
    F.text(
        x0 + (180 - x0) / 2,
        F.H - 2.4,
        "Change in share of river water from another ocean (%)",
        fontsize=9,
        ha="center",
        va="center",
    )
    return F


def past2():
    S = si()
    y = S["yr"]
    F = fk.Fig(180, 112)
    cc = dict(era5="#8d9299", gpcp=OC["A"])
    W = 74.5
    H = 36

    def ln(a, x, v, c, m=True):
        a.plot(x, v, color=mix(c, 0.75), lw=1, marker="o" if m else None, ms=2.4, mec="white", mew=0.3)
        a.plot(x, np.polyval(np.polyfit(x, v, 1), x), color=c, lw=1.8)

    a = F.ax(14, 8, W, H)
    F.letter(0, 0.8, "a")
    head(F, 14, 1.9, [(cc["era5"], "ERA5 precipitation"), (cc["gpcp"], "Observed precipitation")])
    [ln(a, y, S["share_" + k], cc[k]) for k in cc]
    a.set_ylabel("All rivers, entering\nanother ocean (%)", linespacing=1.05)
    a.set_ylim(35, 46)
    a.set_yticks([36, 40, 44])
    a = F.ax(105.5, 8, W, H)
    F.letter(91.2, 0.8, "b")
    head(F, 105.5, 1.9, [(OC["R"], "Arctic Ocean evaporation")])
    ln(a, y, S["ea"] * 1e3, OC["R"])
    a.set_ylabel("Evaporation (10$^{-3}$ Sv)")
    a = F.ax(14, 64, W, H)
    F.letter(0, 56.8, "c")
    head(F, 14, 57.9, [(OC["R"], "Evaporation of each year"), ("#8d9299", "Evaporation held")])
    ln(a, y, S["AR_gpcp"][0], OC["R"])
    ln(a, y, S["AR_gpcp"][1], "#8d9299")
    a.set_ylabel("Arctic rivers, own-\nocean water (%)", linespacing=1.05)
    a.set_xlabel("Year", labelpad=1.5)
    z = np.load(M + "hist17.npz")
    e, x = z["em"], z["emx"]
    c = CROSS
    a = F.ax(105.5, 64, W, H)
    F.letter(91.2, 56.8, "d")
    head(F, 105.5, 57.9, [(c, "Gain minus loss, 39 models")])
    lo, hi = np.percentile(e, [5, 95], axis=1)
    q = np.array([ci(v)[:3] for v in e])
    a.fill_between(x, lo, hi, color=mix(c, 0.2), lw=0, zorder=1)
    a.fill_between(x, q[:, 1], q[:, 2], color=mix(c, 0.48), lw=0, zorder=2)
    a.plot(x, q[:, 0], color=c, lw=1.8, zorder=3)
    a.axhline(0, color=INK, lw=0.6)
    a.set_ylabel("Share from another\nocean (%)", linespacing=1.05)
    a.set_xlabel("Centre of later period", labelpad=1.5)
    return F


NEW = {
    "A.1": s1,
    "B.1": s3,
    "B.2": s4,
    "C.1": s5,
    "C.2": s6,
    "D.1": sto,
    "E.1": parts,
    "F.1": hydro,
    "H.1": seaice,
    "I.1": past2,
}
if __name__ == "__main__":
    for n in sys.argv[1:] or NEW:
        done(NEW[n](), "Fig" + n)
