"""Discs of Atlantic and Arctic rivers for the two opposite responses."""

from rivers import *
from scipy.ndimage import map_coordinates
import shapely

HOT, ICE, LOSS = CROSS, STAY, "#d6a848"
TR, RE = CROSS, STAY  # enters another ocean, returns to its source ocean, decrease


def disc(F, x, y, d, pr, rad, c0, lim):
    """circular map of diameter d (mm); rad = rim radius in projection metres; c0 = centre (lon, lat); lim = visible angular distance"""
    ax = F.ax(x, y, d, d, projection=pr)
    ax.set_xlim(-rad * 1.004, rad * 1.004)
    ax.set_ylim(-rad * 1.004, rad * 1.004)
    t = np.linspace(0, 2 * np.pi, 361)
    P = mpath.Path(np.c_[rad * np.cos(t), rad * np.sin(t)], closed=True)
    ax.set_boundary(P, transform=ax.transData)
    ax.spines["geo"].set_linewidth(0.6)
    ax.spines["geo"].set_edgecolor(INK)
    ax._rim = P
    a0, b0 = np.radians(c0)
    ax._near = lambda lo, la: np.sin(b0) * np.sin(np.radians(la)) + np.cos(b0) * np.cos(
        np.radians(la)
    ) * np.cos(np.radians(lo) - a0) > np.cos(np.radians(lim))
    rim = shapely.Point(0, 0).buffer(rad * 0.9995, 180)
    vs = []
    cs = []
    for geom in ld().geometry:
        for poly in (geom.geoms if hasattr(geom, "geoms") else [geom]):
            if poly.bounds[3] < -58:
                continue
            try:
                pg = shapely.make_valid(pr.project_geometry(poly, PC)).intersection(rim)
            except Exception:
                continue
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
    return ax


def lands(ax, k=0.8, z=2):
    pg = PathPatch(ax._lp, fc=LAND, ec="none", zorder=z, transform=ax.transData)
    ax.add_patch(pg)
    r, _ = shade()
    t = r / np.sin(np.pi / 4) - 1
    im = np.ones((*r.shape, 4))
    im[..., :3] = to_rgb("#8c8473")
    im[..., 3] = np.clip(-t * 0.95, 0, 0.55) * k
    raster(ax, im, z=z + 0.1)
    im = np.ones((*r.shape, 4))
    im[..., 3] = np.clip(t * 1.6, 0, 0.7) * k
    raster(ax, im, z=z + 0.12)


def fine(d, sig=0.55):
    z = np.nan_to_num(d)
    yy = np.linspace(0, 72, 1440)
    xx = (np.arange(2880) + 0.5) / 2880 * 144
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    s = gaussian_filter(np.concatenate([z] * 3, 1), sig, mode="nearest")[:, 143:290]
    return map_coordinates(s, [Y, X + 1], order=1)


def grat(ax, lats, lons, la0, la1, al=0.6):
    for a in lats:
        ax.plot(
            np.linspace(-180, 180, 721),
            np.full(721, a),
            transform=PC,
            color="#aab4bd",
            lw=0.3,
            ls="-",
            zorder=1.6,
            alpha=al,
        )
    for o in lons:
        ax.plot(
            np.full(200, o),
            np.linspace(la0, la1, 200),
            transform=PC,
            color="#aab4bd",
            lw=0.3,
            ls="-",
            zorder=1.6,
            alpha=al,
        )


WC = lambda d, k=1.25: np.clip((0.16 + 0.23 * np.abs(d) ** 0.44) * k, 0.25, 6.5)


def ice(months=(9, 10, 11)):
    a = []
    b = []
    I = dict(np.load(M + "sea_ice.npz"))
    for i in range(len(I["models"])):
        z = {k: I[k][i] for k in ("historical", "ssp585")}
        h, s = [z[k][list(months)].mean(0) for k in ("historical", "ssp585")]
        k = 100.0 if np.nanmax(h) <= 1.5 else 1.0
        a.append(h * k)
        b.append(s * k)
    return np.nanmean(a, 0), np.nanmean(b, 0)
