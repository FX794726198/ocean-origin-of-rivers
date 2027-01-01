"""Vapour sheet of Figure 1 (one real hour, line integral convolution along the vapour flux) and its drainage sheet."""

from fig01_relief import *
from PIL import Image
from scipy.ndimage import map_coordinates


def sm(a, lo, la):
    return map_coordinates(
        a.astype(float), np.meshgrid((90 - la) * 4, (lo % 360) * 4, indexing="ij"), order=1, mode="grid-wrap"
    )


def lic(u, v, n, L=26, seed=4):
    H, W = u.shape
    r = np.random.default_rng(seed).random((H, W))
    r = gaussian_filter(r, 0.9)
    m = np.maximum(np.hypot(u, v), 1e-6)
    u, v = u / m, v / m
    y0, x0 = np.mgrid[0:H, 0:W].astype(float)
    out = r.copy()
    wt = np.ones((H, W))
    for s in (1, -1):
        x, y = x0.copy(), y0.copy()
        for k in range(1, L + 1):
            uu = map_coordinates(u, [y, x], order=1, mode="nearest")
            vv = map_coordinates(v, [y, x], order=1, mode="nearest")
            x += s * uu * 1.1
            y -= s * vv * 1.1
            w = 0.5 * (1 + np.cos(np.pi * k / (L + 1)))
            out += w * map_coordinates(r, [y, x], order=1, mode="nearest")
            wt += w
    o = out / wt
    lo, hi = np.percentile(o, [2, 98])
    return np.clip((o - lo) / (hi - lo), 0, 1)


def vap_rgb(e, lo, la, seed=4, L=34):
    w, fe, fn = [sm(gaussian_filter(e[k], s), lo, la) for k, s in (("w", 0.6), ("fe", 0.8), ("fn", 0.8))]
    T = lic(fe, fn, None, L=L, seed=seed)
    c = np.load(M + "era1deg.npz")["cm"].astype(float)
    c /= np.maximum(c.sum(-1, keepdims=True), 1e-9)
    g = np.meshgrid(89.5 - la + 0, (lo % 360) - 0.5, indexing="ij")
    ok = c.sum(-1) > 0.5
    oid = dz()["oid"][:720][2::4, 2::4].astype(int)
    loc = np.eye(5)[oid][..., 1:]
    c = np.where(ok[..., None], c, loc)
    wt = (c.sum(-1) > 0.5).astype(float)
    G = lambda a, q: gaussian_filter(a, (q, q), mode=("nearest", "wrap"))
    c = np.stack([G(c[..., k] * wt, 2.2) / np.maximum(G(wt, 2.2), 1e-6) for k in range(4)], -1)
    sh = np.stack([map_coordinates(c[..., k], g, order=1, mode="grid-wrap") for k in range(4)], -1)
    sh /= np.maximum(sh.sum(-1, keepdims=True), 1e-9)
    col = blend(sh, [OD[k] for k in K4])
    a = np.clip((w - 8) / 52, 0, 1) ** 1.15
    d = a * (0.50 + 0.62 * T)
    d = np.clip(d, 0, 1)[..., None]
    im = 1 - d * (1 - col * 0.96)
    return im, w, T


if __name__ == "__main__":
    e = dict(np.load(D + "era_hour.npz"))
    st = 0.05
    lo = np.arange(L0 + st / 2, L1, st)
    la = np.arange(B1 - st / 2, B0, -st)
    im, w, T = vap_rgb(e, lo, la)
    f, a = canvas(20)
    a.imshow(im, extent=[L0, L1, B0, B1], interpolation="bilinear")
    a.add_patch(PathPatch(clipsea(a), fc="none", ec="#59656f", lw=1.5, alpha=0.75, zorder=3))
    t = grab(f)[..., :3]
    Image.fromarray(t).save(D + "tex_vap.png")
    Z = gaussian_filter(w, 5)[::4, ::4] / 60 * 2.0
    r = sheet(t, Z - Z.min(), "vap", amb=0.80, dif=0.42)
    Image.fromarray(r).save(D + "vap.png")
    # drainage sheet
    f, a = canvas(20)
    z = dz()
    oc = z["basin"][:720][
        np.ix_(np.clip(((90 - la) * 4).astype(int), 0, 719), ((lo % 360) * 4).astype(int) % 1440)
    ].astype(int)
    k = edt(oc == 0, return_distances=False, return_indices=True)
    o = oc[k[0], k[1]]
    cc = np.array([to_rgb("#ece9e2")] + [mix(OD[q], 0.34) for q in K4] + [to_rgb("#ece9e2")] * 3)[
        np.clip(o, 0, 7)
    ]
    cc = np.stack([gaussian_filter(cc[..., i], 2.2) for i in range(3)], -1)
    a.imshow(cc, extent=[L0, L1, B0, B1], zorder=1)
    P = clipsea(a)
    a.add_patch(PathPatch(P, fc="#f7f9fb", ec="#8b959e", lw=1.3, zorder=3))
    N = net()
    Q = N["q"].sum(1).astype(float)
    dn = N["dn"]
    i = np.where(
        (Q > 2)
        & (N["oc"] < 5)
        & (N["lo"] > L0)
        & (N["lo"] < L1)
        & (N["la"] > B0)
        & (N["la"] < B1)
        & (dn != np.arange(len(dn)))
    )[0]
    j = dn[i]
    seg = np.stack([np.c_[N["lo"][i], N["la"][i]], np.c_[N["lo"][j], N["la"][j]]], 1)
    a.add_collection(
        LineCollection(
            seg,
            colors=[to_rgb(OD[K4[int(N["oc"][x]) - 1]]) for x in i],
            linewidths=np.clip(0.45 + 0.36 * Q[i] ** 0.36, 0.5, 7),
            capstyle="round",
            zorder=4,
        )
    )
    t = grab(f)[..., :3]
    r = sheet(t, np.zeros((40, 80)), "drain", light=False)
    Image.fromarray(r).save(D + "drain.png")
