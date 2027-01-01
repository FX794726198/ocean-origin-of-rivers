"""Textured seas, river-basin portraits, vapour streamlines and keys shared by the main figures."""

from rivers import *
from flows import OD, WQ
from scipy.ndimage import distance_transform_edt as edt
import contourpy
from scipy.ndimage import map_coordinates
from scipy.ndimage import zoom

HOT, ICE, LOSS = CROSS, STAY, "#d6a848"
TR, RE = CROSS, STAY
GREY = "#8b929b"


def ci(v, seed=1):
    r = np.random.default_rng(seed)
    v = np.asarray(v)
    return v.mean(), *np.percentile(v[r.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5])


_rel = None


def sea_shade(k=1.0):
    """soft shading of the sea floor: light and dark layers on a 0.1 degree grid"""
    global _rel
    if _rel is None:
        z = np.load(M + "relief01.npz")["z"].astype(float)
        z = np.where(z > 0, 0, z)
        z = gaussian_filter(z, 1.4, mode=("nearest", "wrap"))
        gy, gx = np.gradient(z)
        la = 89.95 - 0.1 * np.arange(1800)
        gx = gx / np.cos(np.deg2rad(la)).clip(0.2)[:, None]
        s = np.arctan(6.5e-3 * np.hypot(gx, gy))
        a = np.arctan2(-gx, gy)
        r = np.sin(np.pi / 4) * np.cos(s) + np.cos(np.pi / 4) * np.sin(s) * np.cos(np.deg2rad(135) - a)
        _rel = (r / np.sin(np.pi / 4) - 1, z)
    return _rel


def seas2(ax, t=0.16, k=0.55, pal=None, deep=0.10, res=2600):
    """seas tinted by ocean, with the relief of the sea floor; the ocean boundaries are softened"""
    pal = pal or {q: mix(OD[q], t) for q in K4}
    oid = dz()["oid"][:720]
    im = np.zeros((720, 1440, 4))
    for i, q in enumerate(K4):
        im[oid == i + 1] = (*pal[q], 1)
    b = im[..., 3] == 0
    ii = edt(b, return_distances=False, return_indices=True)
    im = im[ii[0], ii[1]]
    la = 89.875 - 0.25 * np.arange(720)
    lo = np.arange(1440) * 0.25 + 0.125
    casp = ((la > 36) & (la < 48))[:, None] & ((lo > 46) & (lo < 55.5))[None]
    im[..., :3] = np.stack([gaussian_filter(im[..., q], 5, mode=("nearest", "wrap")) for q in range(3)], -1)
    im[casp] = (*to_rgb("#eef1f3"), 1)
    im = np.stack([zoom(im[..., q], 2.5, order=1, mode="grid-wrap", grid_mode=True) for q in range(3)], -1)
    s, z = sea_shade()
    d = np.clip(-z / 6000, 0, 1)[..., None]
    im = im * (1 - deep * d)
    im = np.where(
        s[..., None] < 0,
        im * (1 + k * np.clip(s, -0.6, 0)[..., None] * 0.55),
        im + (1 - im) * np.clip(s * k * 1.1, 0, 0.55)[..., None],
    )
    im = np.dstack([np.clip(im, 0, 1), np.ones(im.shape[:2])])
    a = raster(ax, im, z=1, clip=None, res=res)
    rim = getattr(ax, "_rim", None)
    a.set_clip_path(rim if rim is not None else ax.patch, ax.transData if rim is not None else None)
    return a


_rt = None


def root():
    global _rt
    if _rt is None:
        r = net()["dn"].copy()
        for _ in range(16):
            r = r[r]
        _rt = r
    return _rt


def mouth(a, b, qmin=40):
    N = net()
    Q = N["q"].sum(1)
    m = np.where((N["dn"] == np.arange(len(Q))) & (N["oc"] < 5) & (Q > qmin))[0]
    return m[np.argmin((N["la"][m] - a) ** 2 + (N["lo"][m] - b) ** 2)]


def portrait(F, x, y, w, h, mth, kmmm, qmin=0.9, wk=1.0, tint=0.20, cols=None, cen=None):
    """one river basin in an equal-area view at a given scale (km per mm): land tinted by the receiving ocean, rivers by the source of their water"""
    N = net()
    c = root() == mth
    la, lo = N["la"][c].astype(float), N["lo"][c].astype(float)
    a0, b0 = cen or ((la.min() + la.max()) / 2, (lo.min() + lo.max()) / 2)
    pr = ccrs.LambertAzimuthalEqualArea(b0, a0)
    q = pr.transform_points(PC, lo, la)[:, :2]
    X0, X1, Y0, Y1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    u = kmmm * 1e3
    ax = F.ax(x, y, w, h)
    ax.set_xlim(cx - w * u / 2, cx + w * u / 2)
    ax.set_ylim(cy - h * u / 2, cy + h * u / 2)
    ax.axis("off")
    # outline from a smoothed mask of basin cells on the projected plane
    g = 9e3
    nx, ny = int((X1 - X0) / g) + 24, int((Y1 - Y0) / g) + 24
    m = np.zeros((ny, nx))
    i = ((q[:, 1] - Y0) / g).astype(int) + 12
    j = ((q[:, 0] - X0) / g).astype(int) + 12
    m[i, j] = 1
    from scipy.ndimage import binary_closing, binary_fill_holes

    m = binary_fill_holes(binary_closing(m, iterations=3))
    s = gaussian_filter(m.astype(float), 1.3)
    gx, gy = X0 + (np.arange(nx) - 12) * g, Y0 + (np.arange(ny) - 12) * g
    own = K4[int(N["oc"][mth]) - 1]
    V, C = [], []
    for l in contourpy.contour_generator(gx, gy, s).lines(0.5):
        if len(l) < 30:
            continue
        V.append(l)
        k = np.full(len(l), 2)
        k[0] = 1
        k[-1] = 79
        C.append(k)
    P = mpath.Path(np.concatenate(V), np.concatenate(C))
    ax.add_patch(PathPatch(P, fc=mix(OD[own], tint), ec=mix(OD[own], 0.75), lw=0.5, zorder=1))
    # relief inside the basin
    r, _ = shade()
    xx, yy = np.meshgrid(np.linspace(gx[0], gx[-1], 420), np.linspace(gy[-1], gy[0], int(420 * ny / nx)))
    ll = PC.transform_points(pr, xx, yy)
    R = map_coordinates(
        r, [(90 - ll[..., 1]) * 8 - 0.5, (ll[..., 0] % 360) * 8 - 0.5], order=1, mode="grid-wrap"
    )
    t = R / np.sin(np.pi / 4) - 1
    im = np.ones((*t.shape, 4))
    im[..., :3] = np.where(t[..., None] < 0, to_rgb("#6f6a60"), 1.0)
    im[..., 3] = np.where(t < 0, np.clip(-t * 0.8, 0, 0.42), np.clip(t * 1.2, 0, 0.5))
    a = ax.imshow(
        im, extent=[gx[0], gx[-1], gy[0], gy[-1]], zorder=1.5, interpolation="bilinear", aspect="auto"
    )
    a.set_clip_path(P, ax.transData)
    ax.set_xlim(cx - w * u / 2, cx + w * u / 2)
    ax.set_ylim(cy - h * u / 2, cy + h * u / 2)
    Q = N["q"].sum(1).astype(float)
    e = np.where(c & (Q > qmin) & (N["dn"] != np.arange(len(Q))))[0]
    e = e[np.argsort(Q[e])]
    f = N["dn"][e]
    A = pr.transform_points(PC, N["lo"][e].astype(float), N["la"][e].astype(float))[:, :2]
    B = pr.transform_points(PC, N["lo"][f].astype(float), N["la"][f].astype(float))[:, :2]
    sh = N["q"][e] / np.maximum(Q[e], 1e-9)[:, None]
    ax.add_collection(
        LineCollection(
            np.stack([A, B], 1),
            colors=blend(sh, cols or [OD[k] for k in K4]),
            linewidths=WQ(Q[e]) * wk,
            capstyle="round",
            zorder=3,
            rasterized=True,
        ),
        autolim=False,
    )
    o = pr.transform_point(float(N["lo"][mth]), float(N["la"][mth]), PC)
    ax.scatter(*o, s=12, fc="white", ec=INK, lw=0.8, zorder=6)
    return ax, own, (X1 - X0) / u, (Y1 - Y0) / u


def okey(F, x, y, w=4.2, order="APIR", lab=True, dx=dict(A=18.8, P=17.2, I=16.2, R=17.6)):
    for k in order:
        F.f.add_artist(Rectangle((x / F.W, 1 - (y + 1) / F.H), w / F.W, 2.0 / F.H, fc=OD[k], ec="none"))
        F.text(x + w + 1, y, OCN[k], fontsize=8.5, va="center")
        x += dx[k]
    return x


def sw(F, x, y, c, t, w=4.2, h=2.0, gap=1.0, **k):
    F.f.add_artist(
        Rectangle(
            (x / F.W, 1 - (y + h / 2) / F.H),
            w / F.W,
            h / F.H,
            fc=c,
            ec=k.get("ec", "none"),
            lw=k.get("lw", 0),
        )
    )
    F.text(x + w + gap, y, t, fontsize=8.5, va="center")


def ln(F, x, y, w, **k):
    F.f.add_artist(mpl.lines.Line2D([x / F.W, (x + w) / F.W], [1 - y / F.H] * 2, solid_capstyle="butt", **k))


def width(F, t, fs=8.5):
    q = F.text(0, 0, t, fontsize=fs)
    w = q.get_window_extent(F.f.canvas.get_renderer()).width / F.f.dpi * 25.4
    q.remove()
    return w


def vapour2(ax, n=2600, steps=34, seed=3, z=1.5, lw=0.42, amax=0.55, avoid=(), cols=None, ocean_only=True):
    """short trails of the mean vapour transport, coloured by the ocean that supplied the vapour"""
    e = np.load(M + "era1deg.npz")
    lac = 89.625 - np.arange(180)
    u = e["fe"] / 111.2e3
    v = e["fn"] / (111.2e3 * np.cos(np.deg2rad(lac)).clip(0.05))[:, None, None]
    u, v = [
        gaussian_filter(q.astype(float), (1.0, 1.0, 0), mode=("nearest", "wrap", "nearest")) for q in (u, v)
    ]
    U, V = u.sum(-1), v.sum(-1)
    sp = np.hypot(U, V)
    cm = e["cm"].astype(float)
    cm = cm / np.maximum(cm.sum(-1, keepdims=True), 1e-9)
    r = np.random.default_rng(seed)
    f = lambda a, lo, la: map_coordinates(a, [89.625 - la, (lo - 0.375) % 360], order=1, mode="grid-wrap")
    lo = r.uniform(-180, 180, n * 3)
    la = np.degrees(np.arcsin(r.uniform(-0.84, 0.985, n * 3)))
    s = f(sp, lo, la)
    k = r.random(len(s)) < np.clip(s / 140, 0.05, 1)
    lo, la = lo[k][:n], la[k][:n]
    P_ = [(lo.copy(), la.copy())]
    S_ = [f(sp, lo, la)]
    for _ in range(steps):
        a, b = f(U, lo, la), f(V, lo, la)
        m = np.maximum(np.hypot(a, b), 1e-6)
        g = 0.34 * np.clip(m / 160, 0.15, 1.25)
        lo = lo + g * a / m / np.cos(np.deg2rad(la)).clip(0.15)
        la = np.clip(la + g * b / m, -80, 87)
        P_.append((lo.copy(), la.copy()))
        S_.append(m)
    L = np.array([p[0] for p in P_])
    B = np.array([p[1] for p in P_])
    pr = ax.projection
    seg = []
    col = []
    w = []
    cc = [to_rgb(c) for c in (cols or [OD[k] for k in K4])]
    comp = np.stack([f(cm[..., k], L[steps // 2], B[steps // 2]) for k in range(4)], -1)
    O1 = dz()["oid"][:720]
    o1 = map_coordinates(
        O1.astype(float),
        [(90 - B[steps // 2]) * 4 - 0.5, (L[steps // 2] % 360) * 4 - 0.5],
        order=0,
        mode="grid-wrap",
    ).astype(int)
    lost = comp.sum(1) < 0.5
    comp[lost] = np.eye(5)[o1[lost]][:, 1:]
    keep = ~(lost & (o1 == 0))
    C = blend(comp, cc)
    C = np.clip(C * 0.90, 0, 1)
    q = pr.transform_points(PC, L, B)[..., :2]
    oc = dz()["oc"]
    f(np.repeat(np.repeat(np.eye(1), 1, 0), 1, 1) if False else U * 0, L[0], B[0])
    land = (
        map_coordinates(
            (oc[:720] > 0).astype(float), [(90 - B) * 4 - 0.5, (L % 360) * 4 - 0.5], order=0, mode="grid-wrap"
        )
        < 0.5
    )
    for t in range(steps):
        ok = (np.abs(q[t + 1] - q[t]).max(1) < 3e5) & np.isfinite(q[t]).all(1) & np.isfinite(q[t + 1]).all(1)
        if ocean_only:
            ok &= ~land[t] & ~land[t + 1]
        ok &= keep
        fd = np.ones(len(C))
        for x0, y0, x1, y1 in avoid:
            e_ = np.hypot(
                (q[t][:, 0] - (x0 + x1) / 2) / ((x1 - x0) / 2), (q[t][:, 1] - (y0 + y1) / 2) / ((y1 - y0) / 2)
            )
            fd *= np.clip((e_ - 0.85) / 0.75, 0, 1)
        seg.append(np.stack([q[t], q[t + 1]], 1)[ok])
        col.append(np.c_[C, fd * amax * ((t + 1) / steps) ** 1.6][ok])
        w.append((lw * (0.55 + 0.75 * (t + 1) / steps) * np.ones(len(C)))[ok])
    lc = LineCollection(
        np.concatenate(seg),
        colors=np.concatenate(col),
        linewidths=np.concatenate(w),
        capstyle="butt",
        zorder=z,
        transform=ax.transData,
        rasterized=True,
    )
    ax.add_collection(lc, autolim=False)
    lc.set_clip_path(ax._rim, ax.transData)


def extent(mth):
    """width and height of a basin (km) in its own equal-area view"""
    N = net()
    c = root() == mth
    la, lo = N["la"][c].astype(float), N["lo"][c].astype(float)
    pr = ccrs.LambertAzimuthalEqualArea((lo.min() + lo.max()) / 2, (la.min() + la.max()) / 2)
    q = pr.transform_points(PC, lo, la)[:, :2]
    return np.ptp(q[:, 0]) / 1e3, np.ptp(q[:, 1]) / 1e3
