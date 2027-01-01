"""Palette, global equal-area maps, coastlines, drainage divides and ocean shading shared by all figures."""

import os, numpy as np, geopandas as gpd
import plotkit as fk
import matplotlib as mpl, matplotlib.path as mpath
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch, Rectangle
import cartopy.crs as ccrs
from scipy.ndimage import gaussian_filter
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures", "out", "")
M = os.path.join(ROOT, "data", "")
os.makedirs(FIG, exist_ok=True)
INK = "#3a4551"
MUTE = "#76808a"
HAIR = "#b3bac1"
NOLAND = "#efece5"
LAND = "#f6f3ec"
SLATE = "#46535f"
OC = dict(A="#4f83b8", P="#4fa48e", I="#e29c58", R="#9a86c6")
OCN = dict(A="Atlantic", P="Pacific", I="Indian", R="Arctic")
K4 = "APIR"
STAY = "#6792bb"
CROSS = "#c75f73"  # returns to source ocean / enters another ocean
mpl.rcParams.update(
    {
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "savefig.facecolor": "white",
        "font.sans-serif": ["Liberation Sans", "Arial"],
    }
)


def mix(c, t, w="#ffffff"):
    a, b = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple(a * t + b * (1 - t))


PC = ccrs.PlateCarree()
CL = 11
_ld = None


def ld():
    global _ld
    if _ld is None:
        _ld = gpd.read_file(fk.ne("ne_50m_land"))
    return _ld


_dz = None


def dz():
    global _dz
    if _dz is None:
        z = np.load(M + "drain025.npz")
        _dz = {k: z[k] for k in z.files}
    return _dz


def gmap(F, x, y, w, lat0=-57, lat1=83.5, lw=0.5, lab=True):
    """Robinson world map with a drawn rim; returns ax and height (mm). x,y,w in mm from top left."""
    pr = ccrs.Robinson(central_longitude=CL)
    la = np.linspace(lat0, lat1, 120)
    e = 0.02
    q = lambda lo, la: pr.transform_points(PC, np.asarray(lo, float), np.asarray(la, float))[:, :2]
    west = q(np.full(120, CL - 180 + e), la)
    east = q(np.full(120, CL + 180 - e), la)
    top = q(np.linspace(CL - 180 + e, CL + 180 - e, 200), np.full(200, lat1))
    bot = q(np.linspace(CL + 180 - e, CL - 180 + e, 200), np.full(200, lat0))
    v = np.r_[west, top, east[::-1], bot]
    X0, X1, Y0, Y1 = v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()
    h = w * (Y1 - Y0) / (X1 - X0)
    ax = F.ax(x, y, w, h, projection=pr)
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    P = mpath.Path(v, closed=True)
    ax.set_boundary(P, transform=ax.transData)
    ax.spines["geo"].set_linewidth(lw)
    ax.spines["geo"].set_edgecolor(INK)
    for a in (-30, 0, 30, 60):
        ax.plot(
            np.linspace(CL - 180 + e, CL + 180 - e, 300),
            np.full(300, a),
            transform=PC,
            color=HAIR,
            lw=0.3,
            ls=(0, (3, 2.4)),
            zorder=0.6,
        )
    for o in range(-150, 181, 30):
        if abs(((o - CL + 180) % 360) - 180) < 179:
            ax.plot(
                np.full(100, o),
                np.linspace(lat0, lat1, 100),
                transform=PC,
                color=HAIR,
                lw=0.3,
                ls=(0, (3, 2.4)),
                zorder=0.6,
            )
    if lab:
        for a in (-30, 0, 30, 60):
            p = q([CL - 180 + e], [a])[0]
            ax.annotate(
                f"{abs(a)}°{'N' if a>0 else 'S' if a<0 else ''}",
                p,
                xytext=(-2.2, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8.5,
                annotation_clip=False,
            )
    ax._rim = P
    return ax, h


def landpath(ax):
    if not hasattr(ax, "_lp"):
        g = ld().geometry
        pr = ax.projection
        vs = []
        cs = []
        for geom in g:
            for poly in (geom.geoms if hasattr(geom, "geoms") else [geom]):
                if poly.bounds[3] < -58:
                    continue
                pg = pr.project_geometry(poly, PC)
                for p in (pg.geoms if hasattr(pg, "geoms") else [pg]):
                    if p.is_empty or p.geom_type != "Polygon":
                        continue
                    for r in [p.exterior, *p.interiors]:
                        a = np.array(r.coords)[:, :2]
                        vs.append(a)
                        c = np.full(len(a), 2)
                        c[0] = 1
                        c[-1] = 79
                        cs.append(c)
        ax._lp = mpath.Path(np.concatenate(vs), np.concatenate(cs))
    return ax._lp


def coast(ax, lw=0.3, ec="#8d959c", fc="none", z=6):
    ax.add_patch(PathPatch(landpath(ax), fc=fc, ec=ec, lw=lw, zorder=z, transform=ax.transData))


def raster(ax, rgba, z=2, clip="land", res=2600):
    """rgba on a regular lat(90→−90) lon(0→360) grid, drawn in the map projection and clipped to vector land."""
    pr = ax.projection
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ny = int(res * (y1 - y0) / (x1 - x0))
    X, Y = np.meshgrid(np.linspace(x0, x1, res), np.linspace(y1, y0, ny))
    ll = PC.transform_points(pr, X, Y)
    lo, la = ll[..., 0], ll[..., 1]
    H, W = rgba.shape[:2]
    ok = np.isfinite(lo) & np.isfinite(la)
    i = np.clip(((90 - np.where(ok, la, 0)) / 180 * H).astype(int), 0, H - 1)
    j = ((np.where(ok, lo, 0) % 360) / 360 * W).astype(int) % W
    im = rgba[i, j]
    im = np.where(ok[..., None], im, 0)
    a = ax.imshow(
        im, extent=[x0, x1, y0, y1], origin="upper", zorder=z, interpolation="nearest", transform=ax.transData
    )
    if clip == "land":
        a.set_clip_path(landpath(ax), ax.transData)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    return a


def up(a, f=8, s=0.8, wrap=True):
    """1° (or coarser) field on lat(90→−90),lon(0→360) block grid → finer grid, smoothed; last axis free."""
    if a.ndim == 2:
        a = a[..., None]
    p = np.concatenate([a[:, -6:], a, a[:, :6]], 1)
    o = np.stack(
        [
            gaussian_filter(
                np.repeat(np.repeat(p[..., k].astype(float), f, 0), f, 1), s * f / 1.6, mode="nearest"
            )
            for k in range(a.shape[-1])
        ],
        -1,
    )
    o = o[:, 6 * f : -6 * f]
    return o if o.shape[-1] > 1 else o[..., 0]


_dv = {}


def divides(ax, lw=0.8, c=INK, z=5, inland=True, sig=2.0):
    """drainage divides between oceans, smoothed vectors clipped to land"""
    b = dz()["basin"][:720].astype(int)
    if "c" not in _dv:
        import contourpy

        bb = np.concatenate([b, b[:, :40]], 1)
        oc = dz()["oc"][:720]
        np.concatenate([oc, oc[:, :40]], 1)
        segs = []
        S = np.stack([gaussian_filter((bb == k).astype(float), sig) for k in range(1, 6)], -1)
        np.argmax(S, -1)
        np.sort(S, -1)
        lo = 0.125 + 0.25 * np.arange(1480) - 0.125
        la = 90 - 0.25 * np.arange(720)
        for k in range(1, 6):
            d = S[..., k - 1] - np.max(np.delete(S, k - 1, -1), -1)
            segs += [
                (k, l)
                for l in contourpy.contour_generator(lo, la, d).lines(0.0)
                if len(l) > 14
                and not (
                    ((l[:, 0].mean() + 180) % 360 - 180) > -75
                    and ((l[:, 0].mean() + 180) % 360 - 180) < -12
                    and l[:, 1].mean() > 58.5
                )
            ]
        _dv["c"] = segs
    lp = landpath(ax)
    nr = getattr(ax, "_near", None)
    for k, l in _dv["c"]:
        if k == 5 or True:
            q = ax.projection.transform_points(PC, l[:, 0], l[:, 1])[:, :2]
            q = q if nr is None else np.where(nr(l[:, 0], l[:, 1])[:, None], q, np.nan)
            j = np.where(np.abs(np.diff(q[:, 0])) > 2e6)[0]
            q = np.insert(q, j + 1, np.nan, 0)
            (ln,) = ax.plot(
                q[:, 0],
                q[:, 1],
                color=c,
                lw=lw if k != 5 else lw * 0.5,
                zorder=z,
                solid_joinstyle="round",
                transform=ax.transData,
            )
            ln.set_clip_path(lp, ax.transData)


def rivers(ax, maxrank=4, c="white", z=4, w=(0.75, 0.28), alpha=0.95):
    g = gpd.read_file(fk.ne("ne_50m_rivers_lake_centerlines_scale_rank"))
    g = g[g.geometry.notna()]
    k = "scalerank"
    g = g[(g[k] <= maxrank)]
    for r, geom in zip(g[k], g.geometry):
        for l in (geom.geoms if hasattr(geom, "geoms") else [geom]):
            a = np.array(l.coords)[:, :2]
            q = ax.projection.transform_points(PC, a[:, 0], a[:, 1])[:, :2]
            nr = getattr(ax, "_near", None)
            q = q if nr is None else np.where(nr(a[:, 0], a[:, 1])[:, None], q, np.nan)
            if np.nanmax(np.r_[0, np.abs(np.diff(q[:, 0]))]) > 2e6:
                continue
            if False and np.abs(np.diff(q[:, 0])).max() > 2e6:
                continue
            ax.plot(
                q[:, 0],
                q[:, 1],
                color=c,
                lw=max(w[1], w[0] - 0.09 * r),
                zorder=z,
                alpha=alpha,
                solid_capstyle="round",
                transform=ax.transData,
            )


def xy(ax, lo, la):
    return ax.projection.transform_point(lo, la, PC)


def head(F, x, y, items, gap=3.2, sw=3.4, fs=8.5):
    """one-line key in the header strip next to the panel letter; items=(colour,label) or (drawfn,label)"""
    r = F.f.canvas.get_renderer()
    ax = F.ax(x, y, 1, 1)
    ax.remove()
    for c, l in items:
        if c is not None:
            F.f.add_artist(
                Rectangle(
                    (x / F.W, 1 - (y + 2.45) / F.H),
                    sw / F.W,
                    2.3 / F.H,
                    fc=c,
                    ec="none",
                    transform=F.f.transFigure,
                )
            )
            x += sw + 1.0
        t = F.text(x, y + 1.3, l, fontsize=fs, va="center", ha="left")
        x += t.get_window_extent(r).width / F.f.dpi * 25.4 + gap
    return x


def done(F, name, dpi=450):
    F.save(FIG + name, dpi=dpi)
