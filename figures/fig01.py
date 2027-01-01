"""Figure 1: data, tagging, drainage network and tests."""

from common import *
from fig01_vapour import *
from matplotlib.patches import Polygon
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry import box
from scipy.ndimage import map_coordinates
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

W, H = 180, 150.5
D = M + "route/"
LN = "#7b8790"
DK = "#4b5762"
BL, OR = np.array(to_rgb(OD["A"])) * 0.72, np.array(to_rgb(OD["I"])) * 0.78
X0, WS = 30.5, 119.0
U = (L1 - L0) + SH * (B1 - B0)
KX = WS / U
CE = np.cos(np.arcsin(FV))
YA, YB, YC = 33.6, 75.6, 112.6
WALL = 3.6


def P(lo, la, y0, z=0.0):
    return X0 + ((lo - L0) + SH * (la - B0)) * KX, y0 - ((la - B0) * FV + z * CE) * KX


def main(out="Fig1", dpi=450):
    F = fk.Fig(W, H)
    a = F.ax(0, 0, W, H)
    a.set_xlim(0, W)
    a.set_ylim(H, 0)
    a.axis("off")
    T = lambda x, y, t, **k: a.text(
        x, y, t, **{**dict(fontsize=8.5, ha="left", va="center", color=INK, linespacing=1.12, zorder=30), **k}
    )

    def L(x, y, c=LN, lw=0.55, z=12, ls="-", al=1, **k):
        return a.plot(
            x, y, color=c, lw=lw, zorder=z, ls=ls, alpha=al, solid_capstyle="round", dash_capstyle="butt", **k
        )

    def arr(p, q, c=LN, lw=0.8, z=20, hs=6.5, rad=0):
        a.add_patch(
            FancyArrowPatch(
                p,
                q,
                arrowstyle=f"-|>,head_length={hs*.055},head_width={hs*.026}",
                mutation_scale=10,
                connectionstyle=f"arc3,rad={rad}",
                color=c,
                lw=lw,
                zorder=z,
                shrinkA=0,
                shrinkB=0,
                joinstyle="miter",
            )
        )

    def quad(y0, dy=0):
        c = [P(L0, B0, y0), P(L1, B0, y0), P(L1, B1, y0), P(L0, B1, y0)]
        return np.array([(x, y + dy) for x, y in c])

    def shadow(y0, dx=1.2, dy=2.2, s=1.5, al=0.22):
        k = 8
        w, h = int(W * k), int(44 * k)
        from PIL import Image as I_, ImageDraw

        im = I_.new("L", (w, h))
        q = quad(y0)
        oy = y0 - 34
        ImageDraw.Draw(im).polygon([((x + dx) * k, (y + dy - oy) * k) for x, y in q], fill=255)
        g = gaussian_filter(np.asarray(im, float) / 255, s * k)
        r = np.zeros((h, w, 4))
        r[..., :3] = to_rgb("#5d6b78")
        r[..., 3] = g * al
        a.imshow(r, extent=[0, W, oy + 44, oy], zorder=1.5, aspect="auto", interpolation="bilinear")

    def put(nm, y0, z):
        q = np.load(D + nm + ".npz")
        im, e = q["im"], q["ext"]
        a.imshow(
            im,
            extent=[X0 + e[0] * KX, X0 + e[1] * KX, y0 - e[2] * KX, y0 - e[3] * KX],
            zorder=z,
            aspect="auto",
            interpolation="lanczos",
        )
        a.set_xlim(0, W)
        a.set_ylim(H, 0)

    # ---- lifted layers ----
    for y0 in (YC, YB + WALL * 0.6, YA):
        shadow(y0)
    put("drain", YC, 2)
    put("land", YB, 4)
    put("vap", YA, 8)
    for y0, z in ((YA, 8.5), (YC, 2.5)):
        q = quad(y0)
        a.add_patch(Polygon(q, closed=True, fc="none", ec="#8d98a2", lw=0.5, zorder=z, joinstyle="round"))
    # cut faces of the relief block: water above rock along 35 S and along the eastern edge
    fr = dict(np.load(D + "front.npz"))
    z = gaussian_filter(fr["z"], 3)
    lo = fr["lo"]
    zs_ = 2.9 / 6200
    oid = dz()["oid"][:720]

    def face(xs, ys, zz, cols, dark):
        sea = np.minimum(zz, 0) * -zs_
        n = len(xs)
        top = ys
        bed = ys + sea
        bot = ys + WALL
        for i0 in range(0, n - 1, 6):
            i1 = min(i0 + 7, n)
            a.fill_between(xs[i0:i1], top[i0:i1], bed[i0:i1], color=cols[i0], lw=0, zorder=4.2)
        a.fill_between(xs, bed, bot, color=dark, lw=0, zorder=4.1)
        for f, al in ((0.35, 0.5), (0.68, 0.35)):
            a.plot(xs, bed + (bot - bed) * f, color="white", lw=0.35, alpha=al, zorder=4.3)
        a.plot(xs, bed, color="#8a7f6c", lw=0.45, zorder=4.35)
        a.plot(np.r_[xs[0], xs, xs[-1]], np.r_[top[0], bot, top[-1]], color="#8a8f92", lw=0.45, zorder=4.4)

    def sc(lo, la):
        i = oid[np.clip(((90 - la) * 4).astype(int), 0, 719), ((lo % 360) * 4).astype(int) % 1440]
        i = np.where(i == 0, 1, i)
        return [mix(OD[K4[k - 1]], 0.62) for k in i]

    x, y = P(lo, np.full(len(lo), B0), YB)
    face(x, y, z, sc(lo, np.full(len(lo), B0)), "#c9bda6")
    la_ = fr["la"][::-1]
    x, y = P(np.full(len(la_), L1), la_, YB)
    face(
        x,
        y,
        gaussian_filter(fr["rz"][::-1], 3),
        [tuple(np.array(c) * 0.93) for c in sc(np.full(len(la_), L1), la_)],
        "#b9ad97",
    )
    # corner lines between the layers
    for lo_, la_ in ((L0, B0), (L1, B0), (L1, B1)):
        xa, ya = P(lo_, la_, YA)
        xb, yb = P(lo_, la_, YB)
        xc, yc = P(lo_, la_, YC)
        L([xa, xb], [ya, yb], "#a7b0b8", 0.45, 1.8, (0, (4, 3)))
        L([xa, xc], [yb + (WALL if la_ == B0 else 0), yc], "#a7b0b8", 0.45, 1.8, (0, (4, 3)))
    # ---- rain shafts and evaporation between air and surface ----
    e = np.load(D + "era_hour.npz")
    pr_ = e["p"] * 1e3
    la = 90 - 0.25 * np.arange(721)
    lo = (0.25 * np.arange(1440) + 180) % 360 - 180
    LO, LA = np.meshgrid(lo, la)
    oc = np.r_[dz()["oc"][:720], dz()["oc"][719:720]] == 0
    r = np.random.default_rng(5)
    dem_ = np.maximum(np.load(M + "relief01.npz")["z"].astype(float), 0)
    era = np.load(M + "era1deg.npz")
    cm = era["cm"].astype(float)
    ok = cm.sum(-1) > 0.5
    loc = np.eye(5)[oid[2::4, 2::4].astype(int)][..., 1:]
    cm = np.where(ok[..., None], cm / np.maximum(cm.sum(-1, keepdims=True), 1e-9), loc)
    g_ = np.stack([gaussian_filter(cm[..., k], 4, mode=("nearest", "wrap")) for k in range(4)], -1)
    cm = np.where(cm.sum(-1, keepdims=True) > 0.5, cm, g_ / np.maximum(g_.sum(-1, keepdims=True), 1e-9))
    m = (LO > L0 + 1) & (LO < L1 - 1) & (LA > B0 + 1) & (LA < B1 - 3) & oc & (pr_ > 1.5)
    w = (np.clip(pr_, 0, 12) * np.cos(np.deg2rad(LA)))[m]
    k = r.choice(m.sum(), 330, p=w / w.sum(), replace=False)
    rl, rb = LO[m][k], LA[m][k]
    sh = cm[np.clip((90 - rb).astype(int), 0, 179), (np.floor(rl % 360)).astype(int) % 360]
    cc = blend(sh, [OD[q] for q in K4]) * 0.80
    ln_ = np.clip(pr_[m][k] / 12, 0, 1) * 5 + 3.2
    sg, co = [], []
    for x, y, c, l in zip(rl, rb, cc, ln_):
        zz = dem_[min(int((90 - y) * 10), 1799), int((x % 360) * 10) % 3600] * KZ
        px, py = P(x, y, YB, zz)
        for j in range(7):
            sg.append([(px, py - l * (j + 1) / 7), (px, py - l * j / 7)])
            co.append((*c, 0.78 * (1 - j / 7) ** 1.2 + 0.03))
    a.add_collection(
        LineCollection(sg, colors=co, linewidths=0.62, capstyle="butt", zorder=6, rasterized=True),
        autolim=False,
    )
    m = (LO > L0 + 2) & (LO < L1 - 2) & (LA > B0 + 3) & (LA < B1 - 2) & ~oc
    w = np.cos(np.deg2rad(LA))[m] * np.clip(-e["ev"][m] * 1e3, 0, None) ** 1.5
    pts = []
    for k in r.choice(m.sum(), 4000, p=w / w.sum()):
        q = P(LO[m][k], LA[m][k], YB)
        if all(np.hypot((q[0] - u[0]) / 1.25, q[1] - u[1]) > 3.1 for u in pts):
            pts.append((*q, LO[m][k], LA[m][k]))
    sg, co = [], []
    for px, py, lo_, la_ in pts[:150]:
        o = oid[int((90 - la_) * 4), int((lo_ % 360) * 4) % 1440]
        c = np.array(to_rgb(OD[K4[max(o, 1) - 1]])) * 0.82
        t = np.linspace(0, 1, 22)
        xx = px + 0.42 * np.sin(2 * np.pi * 1.5 * t) * (1 - 0.3 * t)
        yy = py - 3.4 * t
        for j in range(21):
            sg.append([(xx[j], yy[j]), (xx[j + 1], yy[j + 1])])
            co.append((*c, 0.85 * np.sin(np.pi * min(t[j] * 1.15 + 0.06, 1))))
    a.add_collection(
        LineCollection(sg, colors=co, linewidths=0.6, capstyle="round", zorder=5.5, rasterized=True),
        autolim=False,
    )
    # ---- two parcels of water ----
    N = net()

    def down(la0, lo0, qmin=150):
        Q = N["q"].sum(1)
        c = np.where((Q > qmin) & (N["oc"] < 5))[0]
        i = c[np.argmin((N["la"][c] - la0) ** 2 + (N["lo"][c] - lo0) ** 2)]
        p = [i]
        while N["dn"][i] != i:
            i = N["dn"][i]
            p.append(i)
        return N["lo"][p].astype(float), N["la"][p].astype(float)

    def back(lo0, la0, stop):
        u, v = gaussian_filter(era["fe"].sum(-1) / 111.2e3, 1.5), gaussian_filter(
            (era["fn"].sum(-1) / (111.2e3 * np.cos(np.deg2rad(89.625 - np.arange(180))).clip(0.05)[:, None])),
            1.5,
        )
        f = lambda q, x, y: float(
            map_coordinates(q, [[89.625 - y], [(x - 0.375) % 360]], order=1, mode="grid-wrap")[0]
        )
        p = [(lo0, la0)]
        while lo0 < stop and len(p) < 900:
            uu, vv = f(u, lo0, la0), f(v, lo0, la0)
            m = np.hypot(uu, vv)
            lo0 -= 0.2 * uu / m
            la0 -= 0.2 * vv / m
            p.append((lo0, la0))
        return np.array(p[::-1])

    def way(stop, rn, c, lw=1.25):
        lo_, la_ = down(*rn)
        case = [pe.Stroke(linewidth=lw + 1.3, foreground="white"), pe.Normal()]
        hid = dict(ls=(0, (1.1, 1.6)))
        air = back(lo_[0], la_[0], stop)
        s = air[0]
        x0, y0 = P(*s, YB)
        x1, y1 = P(*s, YA, 1.0)
        fa = YA + 0.3
        rad = lambda q: np.sqrt((2.0 + 0.028 * q**0.95) / np.pi) * 25.4 / 72
        L([x0, x0], [y0, fa], c, lw, 21, path_effects=case)
        L([x1, x1], [fa, y1], c, 0.9, 21, **hid)
        q = np.c_[
            gaussian_filter(air[:, 0], 6, mode="nearest"), gaussian_filter(air[:, 1], 6, mode="nearest")
        ]
        q[0], q[-1] = air[0], air[-1]
        x, y = P(q[:, 0], q[:, 1], YA, 1.0)
        L(x, y, c, lw, 21, path_effects=case)
        k = int(len(x) * 0.55)
        arr((x[k - 4], y[k - 4]), (x[k + 4], y[k + 4]), c, lw, 22, 7)
        zz = (
            map_coordinates(
                gaussian_filter(dem_, 2), [(90 - la_) * 10 - 0.5, (lo_ % 360) * 10 - 0.5], order=1
            )
            * KZ
        )
        rx, ry = P(lo_, la_, YB, zz)
        L([x[-1]] * 2, [y[-1], fa], c, 0.9, 21, **hid)
        L([x[-1]] * 2, [fa, ry[0]], c, lw, 21, path_effects=case)
        arr((rx[0], ry[0] - 5.2), (rx[0], ry[0] - 0.2), c, lw, 22, 7)
        L(
            gaussian_filter(rx, 3, mode="nearest"),
            gaussian_filter(ry, 3, mode="nearest"),
            c,
            lw,
            21,
            path_effects=case,
        )
        mx, my = rx[-1], ry[-1]
        cx, cy = P(lo_[-1], la_[-1], YC)
        b = YB + WALL + 0.3
        L([mx, mx], [my, b], c, 0.9, 21, **hid)
        rd = rad(N["q"].sum(1)[np.argmin((N["la"] - la_[-1]) ** 2 + (N["lo"] - lo_[-1]) ** 2)])
        L([mx, mx], [b, cy - rd - 1.6], c, lw, 21, path_effects=case)
        arr((mx, cy - rd - 4.5), (mx, cy - rd - 0.1), c, lw, 22, 7)
        arr((x0, (y0 + fa) / 2 + 1.5), (x0, (y0 + fa) / 2 - 1.5), c, lw, 22, 7)
        a.scatter([x0], [y0], s=13, fc="white", ec=[c], lw=1.1, zorder=23)
        return mx, cy

    m1 = way(-30.0, (-3.6, -63.0), BL)
    m2 = way(55.0, (-2.2, 24.5), OR)
    Q = N["q"].sum(1).astype(float)
    mm = np.where(
        (N["dn"] == np.arange(len(Q)))
        & (N["oc"] < 5)
        & (Q > 25)
        & (N["lo"] > L0)
        & (N["lo"] < L1)
        & (N["la"] > B0)
        & (N["la"] < B1)
    )[0]
    x, y = P(N["lo"][mm].astype(float), N["la"][mm].astype(float), YC)
    a.scatter(
        x,
        y,
        s=2.0 + 0.028 * Q[mm] ** 0.95,
        fc=[OD[K4[int(N["oc"][i]) - 1]] for i in mm],
        ec="white",
        lw=0.6,
        zorder=16,
    )
    T(m1[0] + 4.9, m1[1] - 0.9, "returns to\nits source", va="center", color=BL)
    T(m2[0] - 1.6, m2[1] + 0.2, "enters\nanother\nocean", ha="right", color=OR)
    for t, lo_, la_ in (("Atlantic", -20, -24.5), ("Indian", 65, -21), ("Pacific", -79.6, -30.0)):
        x, y = P(lo_, la_, YC)
        T(x, y, t, ha="center", color=np.array(to_rgb(OD[t[0]])) * 0.8, style="italic")
    # ---- left: data ----
    wd, hd = 25.0, 17.0
    ys = [2.2, 31.2, 60.2, 88.2]

    def frame(x, y, w, h, z=10):
        a.add_patch(Rectangle((x, y), w, h, fc="none", ec=DK, lw=0.6, zorder=z))

    def img(im, x, y, w, h, z=5, **k):
        a.imshow(
            im, extent=[x, x + w, y + h, y], zorder=z, aspect="auto", interpolation=k.get("i", "bilinear")
        )
        a.set_xlim(0, W)
        a.set_ylim(H, 0)

    lat, lon = np.arange(57, -57, -0.35), np.arange(-100, 100, 0.35)
    for i, (f, o) in enumerate((("hour0", 0), ("hour1", 1), ("era_hour", 2))):
        e_ = dict(np.load(D + f + ".npz"))
        im, _, _ = vap_rgb(e_, lon, lat, L=14)
        x, y = 4.5 - 2.15 * o, ys[0] + 1.9 * o
        w, h = wd - 4.4, hd - 3.8
        a.add_patch(Rectangle((x, y), w, h, fc="white", ec=DK, lw=0.5, zorder=5 + i * 0.4))
        img(np.clip(im, 0, 1), x, y, w, h, 5.1 + i * 0.4)
        cp = ld().clip(box(-100, -57, 100, 57))
        for g in cp.geometry:
            for p in (g.geoms if hasattr(g, "geoms") else [g]):
                if p.geom_type == "Polygon" and p.area > 12:
                    v = np.array(p.exterior.coords)
                    a.plot(
                        x + (v[:, 0] + 100) / 200 * w,
                        y + (57 - v[:, 1]) / 114 * h,
                        color="#55616b",
                        lw=0.3,
                        zorder=5.2 + i * 0.4,
                    )
        frame(x, y, w, h, 5.3 + i * 0.4)
    ro = np.load(D + "runoff_models.npz")["ro"]
    bm = LinearSegmentedColormap.from_list("b", ["#f1efe8", "#c9dbe6", "#86abc9", "#4f7fa8"])
    for i, z_ in enumerate(ro):  # 14 grids as a pack of sheets
        x, y = 0.2, ys[1] + hd - 8.6 - i * 0.58
        w, h = 19.2, 8.4
        sk = 5.6
        im = np.roll(z_, 72, 1)[10:58]
        v = np.log10(np.clip(im / np.nanpercentile(im[im > 0], 97), 1e-2, 1)) / 2 + 1
        c = bm(v)
        c[..., :3] = np.where((im > 0)[..., None], c[..., :3], 1.0)
        c[-5:, :, :3] = 1.0
        tr = mpl.transforms.Affine2D().from_values(w, 0, sk, -h, x, y + h) + a.transData
        a.add_patch(
            Polygon(
                [(x, y + h), (x + w, y + h), (x + w + sk, y), (x + sk, y)],
                closed=True,
                fc="white",
                ec=DK,
                lw=0.45,
                zorder=5 + i * 0.1,
            )
        )
        q = a.imshow(
            c,
            extent=[0, 1, 0, 1],
            origin="upper",
            transform=tr,
            zorder=5.05 + i * 0.1,
            interpolation="nearest",
            clip_on=False,
        )
        a.set_xlim(0, W)
        a.set_ylim(H, 0)
        a.add_patch(
            Polygon(
                [(x, y + h), (x + w, y + h), (x + w + sk, y), (x + sk, y)],
                closed=True,
                fc="none",
                ec="#7d8992",
                lw=0.3,
                zorder=5.08 + i * 0.1,
            )
        )
    b = (14.0, 39.0, -13.0, 4.0)
    q = (
        (N["lo"] > b[0] - 0.3)
        & (N["lo"] < b[1] + 0.3)
        & (N["la"] > b[2] - 0.3)
        & (N["la"] < b[3] + 0.3)
        & (Q > 0.12)
        & (N["dn"] != np.arange(len(Q)))
    )
    i = np.where(q)[0]
    j = N["dn"][i]
    fx = lambda v: (v - b[0]) / (b[1] - b[0]) * wd
    fy = lambda v: ys[2] + (b[3] - v) / (b[3] - b[2]) * hd
    cl = Rectangle((0, ys[2]), wd, hd, transform=a.transData)
    lc = LineCollection(
        np.stack([np.c_[fx(N["lo"][i]), fy(N["la"][i])], np.c_[fx(N["lo"][j]), fy(N["la"][j])]], 1),
        colors=[mix(OD[K4[int(k) - 1]], 0.95) if k < 5 else "#a8a296" for k in N["oc"][i]],
        linewidths=np.clip(0.16 + 0.12 * Q[i] ** 0.42, 0.16, 1.8),
        capstyle="round",
        zorder=6,
        rasterized=True,
    )
    a.add_collection(lc, autolim=False)
    lc.set_clip_path(cl)
    frame(0.2, ys[2], wd - 0.2, hd)
    G = np.load(D + "gauge_records.npz")
    flow = G["flow"]  # nine large rivers, monthly discharge 1980-1999
    for k in range(9):
        v = flow[:, k]
        v = np.where(np.isfinite(v), v, np.nanmean(v))
        v = (v - v.min()) / (v.max() - v.min())
        x = np.linspace(0, wd, len(v))
        b0 = ys[3] + 4.6 + k * 1.55
        yv = b0 - v * 3.6
        c = "#6d90ad"
        a.fill_between(x, yv, np.full(len(x), ys[3] + hd), color="white", lw=0, zorder=5 + k * 0.1)
        a.fill_between(x, yv, np.full(len(x), b0), color=mix(c, 0.30), lw=0, zorder=5.02 + k * 0.1)
        a.plot(x, yv, color=c, lw=0.45, zorder=5.05 + k * 0.1)
    frame(0.2, ys[3], wd - 0.2, hd)
    for y, t in zip(
        ys,
        (
            "Hourly reanalysis\nERA5",
            "14 climate models\nCMIP6",
            "River network\nHydroSHEDS",
            "River gauges\nsince 1949",
        ),
    ):
        T(0, y + hd + 4.4, t)
    for y, yy_ in ((ys[0] + hd * 0.5, None), (ys[2] + hd * 0.5, None)):
        pass

    def edge(y, y0):
        la_ = (y0 - y) / KX / FV + B0
        return X0 + SH * (la_ - B0) * KX

    for y, y0 in ((ys[0] + 10.5, YA), (ys[2] + 6.0, YB), (ys[3] + 9, YC)):
        arr((wd + 0.8, y), (edge(y, y0) - 0.6, y), DK, 0.8)
    yv = ys[1] + 5.0
    L([24.0, 28.6, 28.6], [yv, yv, ys[0] + 10.5], DK, 0.8, 19)
    # ---- right: the four steps ----
    xr = 154.0
    st = [
        (YA - 20, "Vapour", "share of each\nocean in the air", r"$a$"),
        (YA + 7.5, "Rain", "evaporates again\non its way inland", r"$e$"),
        (YB - 13.5, "Runoff", "rain minus\nevaporation", r"$R$"),
        (YC - 19, "Discharge", "runoff by source\nand receiving\nocean, scaled\nto gauges", r"$X,\ K$"),
    ]
    for i, (y, h, t, s_) in enumerate(st):
        T(xr, y, h, fontweight="bold", fontsize=9)
        T(xr, y + 2.6, t, va="top")
        F.f.canvas.get_renderer()
        q = a.text(W - 0.2, y, s_, fontsize=9.5, ha="right", va="center", color=DK, zorder=30)
    for (y, _, t, _), (y2, *_) in zip(st[:-1], st[1:]):
        arr((xr - 2.0, y + 1.6), (xr - 2.0, y2 - 1.8), DK, 0.8)
    for y, *_ in st:
        a.scatter([xr - 2.0], [y], s=11, fc="white", ec=DK, lw=0.8, zorder=21)
    for (y, *_), y0, la_ in ((st[0], YA, None), (st[2], YB, None), (st[3], YC, None)):
        x = edge(y, y0) + (L1 - L0) * KX
        L([x + 0.8, xr - 3.0], [y, y], DK, 0.5, 19, (0, (1, 1.6)))
    # ---- bottom: exchange matrix and the tests ----
    yt, hh = 120.5, 20.0
    mw = 20.0
    x0 = 8.0
    c = mw / 4
    for i in range(4):
        for j in range(4):
            a.add_patch(
                Rectangle(
                    (x0 + j * c, yt + i * c),
                    c,
                    c,
                    fc=mix(RE, 0.42) if i == j else mix(TR, 0.20),
                    ec="white",
                    lw=0.9,
                    zorder=5,
                )
            )
            if i != j:
                a.add_patch(
                    Rectangle(
                        (x0 + j * c, yt + i * c),
                        c,
                        c,
                        fc="none",
                        ec=mix(TR, 0.55),
                        lw=0,
                        hatch="/////",
                        zorder=5.1,
                    )
                )
    for j, q in enumerate(K4):
        a.scatter([x0 + (j + 0.5) * c], [yt - 2.0], s=17, c=[OD[q]], lw=0, zorder=6)
        a.scatter([x0 - 2.0], [yt + (j + 0.5) * c], s=17, c=[OD[q]], lw=0, zorder=6)
    frame(x0, yt, mw, mw)
    (
        T(x0 + mw / 2, yt + mw + 4.4, "Source ocean (columns)\nto receiving ocean (rows)", ha="center")
        if False
        else None
    )
    L([xr - 2.0, xr - 2.0, x0 + mw / 2], [YC - 17.4, yt - 7.2, yt - 7.2], DK, 0.8, 19)
    arr((x0 + mw / 2, yt - 7.2), (x0 + mw / 2, yt - 3.4), DK, 0.8)
    xs = x0 + mw + 9.0
    gw = 3.0
    wt = (W - xs - 4 * gw) / 5
    X = [xs + i * (wt + gw) for i in range(5)]
    xb_ = xs - 4.6
    yb_ = yt - 3.0
    L([x0 + mw + 0.9, xb_, xb_, X[4] + wt / 2], [yt + hh / 2, yt + hh / 2, yb_, yb_], DK, 0.8, 19)
    [arr((x + wt / 2, yb_), (x + wt / 2, yt - 0.1), DK, 0.8, 20, 5.0) for x in X]
    # 1 reversed winds
    la1 = np.arange(9, -9.01, -0.12)
    lo1 = np.linspace(-62, -62 + 18.0 * wt / (hh / 2), int(18 * wt / (hh / 2) / 0.12))
    e_ = dict(w=np.full((721, 1440), 38.0), fe=0, fn=0)
    fe, fn = era["fe"].sum(-1), era["fn"].sum(-1)
    up_ = lambda f: np.repeat(np.repeat(f, 4, 0), 4, 1)
    e_["fe"] = np.r_[up_(fe), up_(fe)[-1:]]
    e_["fn"] = np.r_[up_(fn), up_(fn)[-1:]]
    im, _, _ = vap_rgb(e_, lo1, la1, L=22)
    for k in (0, 1):
        img(np.clip(im, 0, 1), X[0], yt + k * hh / 2, wt, hh / 2)
        y = yt + (k + 0.5) * hh / 2
        p, q = (X[0] + wt - 5, X[0] + 5)
        a.annotate(
            "",
            xy=(q if k == 0 else p, y),
            xytext=(p if k == 0 else q, y),
            zorder=9,
            arrowprops=dict(
                arrowstyle="-|>,head_length=.45,head_width=.2",
                mutation_scale=10,
                color=DK,
                lw=1.3,
                shrinkA=0,
                shrinkB=0,
                joinstyle="miter",
                path_effects=[pe.Stroke(linewidth=3.4, foreground="white"), pe.Normal()],
            ),
        )
    L([X[0], X[0] + wt], [yt + hh / 2] * 2, "white", 1.2, 7)
    # 2 runoff of 47 simulations
    hm = np.load(D + "runoff_simulations.npz")["h"]
    nc, nr = 8, 6
    cw, ch = wt / nc, hh / nr
    for k in range(47):
        h = hm[k].astype(float)[::2, ::2]
        v = np.log10(np.clip(np.nan_to_num(h) / np.nanpercentile(h[h > 0], 95), 1e-3, 1)) / 3 + 1
        c_ = bm(v)
        c_[~np.isfinite(h) | (h == 0)] = (1, 1, 1, 1)
        x, y = X[1] + (k % nc) * cw, yt + (k // nc) * ch
        img(c_, x + 0.18, y + 0.18, cw - 0.36, ch - 0.36, i="antialiased")
        a.add_patch(
            Rectangle((x + 0.18, y + 0.18), cw - 0.36, ch - 0.36, fc="none", ec="#a9b2ba", lw=0.3, zorder=6)
        )
    # 3 prescribed total: two cores of equal height
    r = np.random.default_rng(2)
    v0 = np.array([5.0, 1.1, 2.3, 1.5, 0.8, 2.6, 1.2, 2.5])
    v1 = np.array([3.6, 1.5, 2.0, 2.2, 0.7, 3.4, 1.1, 2.5])
    v1 *= v0.sum() / v1.sum()
    hv = hh - 5
    y0 = yt + 2.5
    cb = ["#8fb0cb", "#dfe5ea", "#a9c3b6", "#e6d6bb", "#cfd8df", "#b7c8dc", "#ece5d6", "#9fb9a9"]
    xa, xb = X[2] + 3.2, X[2] + wt - 3.2 - 4.6
    c0, c1 = np.r_[0, np.cumsum(v0)] / v0.sum() * hv + y0, np.r_[0, np.cumsum(v1)] / v1.sum() * hv + y0
    t = np.linspace(0, 1, 40)
    s_ = t * t * (3 - 2 * t)
    for k in range(8):
        for x, cu in ((xa, c0), (xb, c1)):
            a.add_patch(Rectangle((x, cu[k]), 4.6, cu[k + 1] - cu[k], fc=cb[k], ec="white", lw=0.5, zorder=7))
        xx = xa + 4.6 + (xb - xa - 4.6) * t
        a.fill_between(
            xx,
            c0[k] + (c1[k] - c0[k]) * s_,
            c0[k + 1] + (c1[k + 1] - c0[k + 1]) * s_,
            color=mix(cb[k], 0.45),
            lw=0,
            zorder=6,
        )
    for y in (y0, y0 + hv):
        L([X[2] + 1.2, X[2] + wt - 1.2], [y, y], DK, 0.6, 8, (0, (3, 2)))
    # 4 sea ice lost
    b = F.ax(X[3], yt, wt, hh, projection=ccrs.NorthPolarStereo(central_longitude=-20))
    b.set_extent([-180, 180, 58, 90], PC)
    rr = 3.15e6
    b.set_xlim(-rr * wt / hh, rr * wt / hh)
    b.set_ylim(-rr, rr)
    b.add_patch(Rectangle((-1e7, -1e7), 2e7, 2e7, fc=mix(OD["R"], 0.42), ec="none", zorder=0))
    I = np.load(M + "sea_ice.npz")
    ic = [np.nanmean([np.nan_to_num(i[9:12].mean(0)) for i in I[k]], 0) for k in ("historical", "ssp585")]
    90 - 2.5 * np.arange(73)
    2.5 * np.arange(145)
    cy = [np.c_[q, q[:, :1]] for q in ic]
    cy = [gaussian_filter(zoom(q, 4, order=1), (2, 2)) for q in cy]
    la_, lo_ = np.linspace(90, -90, cy[0].shape[0]), np.linspace(0, 360, cy[0].shape[1])
    q = b.projection.transform_points(PC, *np.meshgrid(lo_, la_))
    n = int(36 / 180 * len(la_))
    xx, yy_ = q[:n, :, 0], q[:n, :, 1]
    b.contourf(xx, yy_, cy[0][:n], levels=[0.15, 2], colors=["#f4f7f9"], zorder=1)
    b.contourf(
        xx,
        yy_,
        np.where(cy[0][:n] > 0.15, cy[1][:n], 1.0),
        levels=[-1, 0.15],
        colors=["none"],
        hatches=["....."],
        zorder=1.5,
    )
    b.contour(xx, yy_, cy[0][:n], levels=[0.15], colors=[DK], linewidths=0.8, zorder=2.5)
    b.contour(
        xx,
        yy_,
        cy[1][:n],
        levels=[0.15],
        colors=[DK],
        linewidths=0.8,
        linestyles=[(0, (2.5, 1.6))],
        zorder=2.5,
    )
    b.add_geometries(ld().geometry, PC, fc="#e6dfd0", ec="#9a958a", lw=0.3, zorder=3)
    b.set_xticks([])
    b.set_yticks([])
    b.spines["geo"].set_linewidth(0.6)
    b.spines["geo"].set_edgecolor(DK)
    # 5 gauge records: months with data in rivers (rows) and years
    m_ = G["has_data"].T.astype(float)
    im = np.ones((*m_.shape, 4))
    c_ = np.array(to_rgb("#6d90ad"))
    im[..., :3] = 1 - m_[..., None] * (1 - c_)
    img(im, X[4], yt, wt, hh, i="antialiased")
    for k in (0, 1, 2, 4):
        frame(X[k], yt, wt, hh)
    for x, t in zip(
        [x0 + mw / 2] + [x + wt / 2 for x in X],
        (
            "Source ocean to\nreceiving ocean",
            "Winds\nreversed",
            "Runoff from 47\nland simulations",
            "Global discharge\nheld constant",
            "Evaporation held\nwhere ice is lost",
            "Gauge records\n1949–2023",
        ),
    ):
        T(x, yt + hh + 4.4, t, ha="center")
    bb = mpl.transforms.Bbox([[-1.0 / 25.4, (H - 149.2) / 25.4], [(W + 1.0) / 25.4, (H - 0.6) / 25.4]])
    [F.f.savefig(FIG + out + "." + x_, dpi=dpi, bbox_inches=bb) for x_ in ("png", "pdf")]
    plt.close(F.f)


if __name__ == "__main__":
    main()
