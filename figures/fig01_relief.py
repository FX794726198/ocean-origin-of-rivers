"""Relief block of Figure 1: South America, the Atlantic, Africa and the western Indian Ocean.

fig01.py reads the finished layers data/route/land.npz and drain.npz. Running this file renders them again and needs pyvista and
data/route/dem_merc.npy, which is not stored here: elevation (m) in Web Mercator at zoom level 5 (256 pixels per tile), columns 8
to 23 and rows 13 to 19 of https://s3.amazonaws.com/elevation-tiles-prod/terrarium/5/{column}/{row}.png.
"""

import numpy as np
from rivers import *
import pyvista as pv
from flows import OD
from scipy.ndimage import distance_transform_edt as edt
from shapely.geometry import box
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
import shapely

D = M + "route/"
L0, L1, B0, B1 = -87.0, 79.0, -35.0, 22.0
SH, FV = 0.34, 0.76  # shear of the sheets, foreshortening of latitude
KZ = 5.2e-4  # degrees of height per metre (drawn), above the sea


def dem(step=0.05):
    A = np.load(D + "dem_merc.npy")
    n = 32 * 256
    lo = np.arange(L0 + step / 2, L1, step)
    la = np.arange(B1 - step / 2, B0, -step)
    x = (lo + 180) / 360 * n - 8 * 256 - 0.5
    y = (1 - np.log(np.tan(np.deg2rad(la)) + 1 / np.cos(np.deg2rad(la))) / np.pi) / 2 * n - 13 * 256 - 0.5
    return lo, la, map_coordinates(A, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest")


def clipsea(a):

    g = ld().clip(box(L0 - 1, B0 - 1, L1 + 1, B1 + 1)).geometry
    sea = box(L0 - 1, B0 - 1, L1 + 1, B1 + 1).difference(shapely.union_all(list(g)))
    vs = []
    cs = []
    for p in (sea.geoms if hasattr(sea, "geoms") else [sea]):
        for r in [p.exterior, *p.interiors]:
            v = np.array(r.coords)[:, :2]
            vs.append(v)
            c = np.full(len(v), 2)
            c[0] = 1
            c[-1] = 79
            cs.append(c)
    return mpath.Path(np.concatenate(vs), np.concatenate(cs))


def canvas(px=26):
    W, H = int((L1 - L0) * px), int((B1 - B0) * px)
    f = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(L0, L1)
    a.set_ylim(B0, B1)
    a.axis("off")
    f.patch.set_alpha(0)
    return f, a


def grab(f):
    f.canvas.draw()
    im = np.asarray(f.canvas.buffer_rgba()).copy()
    plt.close(f)
    return im


def oidmap(lo, la, t, soft=14):
    o = dz()["oid"][:720][
        np.ix_(np.clip(((90 - la) * 4).astype(int), 0, 719), ((lo % 360) * 4).astype(int) % 1440)
    ]
    k = edt(o == 0, return_distances=False, return_indices=True)
    o = o[k[0], k[1]]
    c = np.array([[1, 1, 1]] + [mix(OD[q], t) for q in K4])[o]
    return np.stack([gaussian_filter(c[..., i], soft) for i in range(3)], -1)


def relief_tex(lo, la, z):
    f, a = canvas()
    ext = [L0, L1, B0, B1]
    t = np.clip(np.maximum(z, 0) / 4200, 0, 1) ** 0.75
    c0, c1, c2 = [np.array(to_rgb(c)) for c in ("#f4efe3", "#dccfb7", "#fbf9f5")]
    col = np.where(
        t[..., None] < 0.55,
        c0 + (c1 - c0) * (t / 0.55)[..., None],
        c1 + (c2 - c1) * ((t - 0.55) / 0.45)[..., None],
    )
    a.imshow(col, extent=ext, interpolation="bilinear", zorder=1)
    s = np.minimum(z, 0)
    s = gaussian_filter(s, 1.2)
    gy, gx = np.gradient(s)
    h = np.clip((gx + gy) * -0.0042, -0.5, 0.5)
    base = oidmap(lo, la, 0.36)
    dp = np.clip(-s / 6200, 0, 1)[..., None]
    base = base * (1.05 - 0.14 * dp)
    base = np.where(
        h[..., None] < 0, base * (1 + h[..., None] * 0.55), base + (1 - base) * h[..., None] * 0.9
    )
    im = a.imshow(np.clip(base, 0, 1), extent=ext, interpolation="bilinear", zorder=2)
    P = clipsea(a)
    im.set_clip_path(P, a.transData)
    a.add_patch(PathPatch(P, fc="none", ec="#7d8790", lw=1.5, zorder=3))
    N = net()
    q = N["q"].astype(float)
    Q = q.sum(1)
    sh = q / np.maximum(Q, 1e-9)[:, None]
    dn = N["dn"]
    i = np.where(
        (Q > 0.9)
        & (N["oc"] < 5)
        & (N["lo"] > L0)
        & (N["lo"] < L1)
        & (N["la"] > B0)
        & (N["la"] < B1)
        & (dn != np.arange(len(dn)))
    )[0]
    i = i[np.argsort(Q[i])]
    j = dn[i]
    seg = np.stack([np.c_[N["lo"][i], N["la"][i]], np.c_[N["lo"][j], N["la"][j]]], 1)
    a.add_collection(
        LineCollection(
            seg,
            colors=blend(sh[i], [OD[k] for k in K4]),
            linewidths=np.clip(0.45 + 0.50 * Q[i] ** 0.36, 0.5, 10),
            capstyle="round",
            zorder=4,
        )
    )
    return grab(f)


def sheet(tex, Z, name, W=3400, light=True, amb=0.62, dif=0.70, alpha=False):
    ny, nx = Z.shape
    lo = np.linspace(L0, L1, nx) - L0
    la = np.linspace(B1, B0, ny) - B0
    X, Y = np.meshgrid(lo, la)
    g = pv.StructuredGrid(X + SH * Y, Y, Z)
    u = X / X.max()
    v = Y / Y.max()
    g.active_texture_coordinates = np.c_[u.ravel("F"), v.ravel("F")]
    w = L1 - L0 + SH * (B1 - B0)
    el = np.arcsin(FV)
    top = max(Z.max(), 0.5) * np.cos(el) + 0.6
    bot = max(-Z.min(), 0.0) * np.cos(el) + 0.6
    h = (B1 - B0) * FV + top + bot
    H = int(W * h / w)
    p = pv.Plotter(off_screen=True, window_size=(W, H), lighting="none")
    for pos, i in (((-90, 120, 95), 0.70), ((40, -60, 150), 0.22)):
        l = pv.Light(position=(w / 2 + pos[0], 28 + pos[1], pos[2]), focal_point=(w / 2, 28, 0), intensity=i)
        l.positional = False
        p.add_light(l)
    p.add_mesh(
        g,
        texture=pv.Texture(tex),
        smooth_shading=True,
        ambient=amb if light else 1.0,
        diffuse=dif if light else 0.0,
        specular=0,
        lighting=light,
    )
    cy = ((B1 - B0) * FV + top - bot) / 2
    d = np.array([0, -np.cos(el), FV])
    upv = np.array([0, FV, np.cos(el)])
    ce = np.array([w / 2, 0, 0]) + upv * cy
    p.camera_position = [tuple(ce + d * 400), tuple(ce), tuple(upv)]
    p.enable_parallel_projection()
    p.camera.parallel_scale = h / 2
    p.camera.clipping_range = (1, 900)
    p.enable_anti_aliasing("ssaa")
    im = p.screenshot(None, transparent_background=True, return_img=True)
    p.close()
    np.savez_compressed(D + name + ".npz", im=im, ext=np.array([0, w, -bot, h - bot]))
    return im


if __name__ == "__main__":
    lo, la, z = dem()
    t = relief_tex(lo, la, z)
    Image_ = __import__("PIL.Image").Image
    Image_.fromarray(t[..., :3]).save(D + "tex_land.png")
    zz = np.maximum(gaussian_filter(z, 0.9), 0) * KZ
    im = sheet(t[..., :3], zz[::2, ::2], "land")
    Image_.fromarray(im).save(D + "land.png")
    np.savez(D + "front.npz", lo=lo, z=z[-1], lz=z[:, 0], la=la)
