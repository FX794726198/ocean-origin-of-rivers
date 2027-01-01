# tables of the article and its appendices as csv files in tables/out
import numpy as np, pandas as pd, csv, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "figures"))
M = os.path.join(ROOT, "data", "")
T = os.path.join(ROOT, "tables", "out", "")
S = np.load(M + "si.npz", allow_pickle=True)
os.makedirs(T, exist_ok=True)
mn = lambda s: str(s).replace("-", "−")


def w(n, rows):
    csv.writer(open(T + f"table{n}.csv", "w", newline="")).writerows(rows)
    print("Table", n, len(rows) - 1, "rows")


f = lambda v: f"{v:,.0f}"
sv = lambda v: mn(f"{v/31557:+.3f}")
g = lambda v, n=1: "–" if not np.isfinite(v) else mn(f"{v:.{n}f}")
K = S["K_era"]
N = ["Atlantic", "Pacific", "Indian", "Arctic"]
R = [["Receiving ocean"] + [f"From {n}" for n in N] + ["Total received", "From other oceans (%)"]]
for i, n in enumerate(N):
    R.append([n] + [f(v) for v in K[i]] + [f(K[i].sum()), f"{100*(1-K[i,i]/K[i].sum()):.1f}"])
R.append(["Total supplied"] + [f(v) for v in K.sum(0)] + [f(K.sum()), f"{100*(1-np.trace(K)/K.sum()):.1f}"])
R.append(
    ["Returning to its source (%)"]
    + [f"{100*K[i,i]/K[:,i].sum():.1f}" for i in range(4)]
    + [f"{100*np.trace(K)/K.sum():.1f}", ""]
)
w("A.1", R)
EP = pd.read_csv(M + "ocean_budget.csv").values
R = [
    [
        "Ocean basin",
        "Evaporation (Sv)",
        "Precipitation (Sv)",
        "River water received (Sv)",
        "River water supplied (Sv)",
        "Net transfer by rivers (Sv)",
        "Evaporation minus precipitation and rivers (Sv)",
        "Net transfer relative to this difference (%)",
    ]
]
for i, n in enumerate(N):
    e, p = EP[i]
    r, s = K[i].sum() / 31557, K[:, i].sum() / 31557
    d = e - p - r
    R.append(
        [
            n,
            f"{e:.2f}",
            f"{p:.2f}",
            f"{r:.3f}",
            f"{s:.3f}",
            mn(f"{r-s:+.3f}"),
            mn(f"{d:+.2f}"),
            "–" if abs(r - s) < 0.02 else f"{100*abs(r-s)/abs(d):.0f}",
        ]
    )
w("A.2", R)
B = pd.read_csv(M + "basins_large.csv").set_index("bi")
V = pd.read_csv(M + "validation.csv")
nm = {
    0: "Amazon",
    1: "Ganges–Brahmaputra",
    2: "Yangtze",
    3: "Congo",
    4: "Orinoco",
    5: "Paraná",
    6: "Mississippi",
    7: "Magdalena",
    8: "Yenisei",
    9: "Nile",
    10: "Irrawaddy",
    11: "Lena",
    12: "Mekong",
    13: "Ob",
    14: "Amur",
    15: "Pearl",
    16: "Tocantins",
    17: "Mamberamo",
    18: "St Lawrence",
    19: "Mackenzie",
    20: "Niger",
    21: "Danube",
    22: "Salween",
    23: "Sepik",
    24: "Zambezi",
    25: "Yukon",
    26: "Columbia",
    27: "Atrato",
    28: "Indus",
    30: "Uruguay",
    34: "Ogooué",
    35: "Pechora",
    36: "Kolyma",
    37: "Northern Dvina",
    38: "Fraser",
    40: "Sanaga",
    45: "Yellow",
    47: "Godavari",
}
R = [
    [
        "River",
        "Enters",
        "Area (10⁶ km²)",
        "Runoff, ERA5 (km³ yr⁻¹)",
        "Discharge, observed (km³ yr⁻¹)",
        "From Atlantic (%)",
        "From Pacific (%)",
        "From Indian (%)",
        "From Arctic (%)",
        "Returning (%)",
        "Course relative to vapour",
    ]
]
for i, n in nm.items():
    r = B.loc[i]
    v = V[V.bi == i]
    R.append(
        [n, N[int(r.oc) - 1], f"{r.A:.2f}", f(r.R_km3), f(v.obs.iloc[0]) if len(v) else "–"]
        + [f"{100*r[k]:.0f}" for k in ("sA", "sP", "sI", "sR")]
        + [f"{100*r.home:.0f}", "Against" if r.cos < -0.3 else "With" if r.cos > 0.3 else "Across"]
    )
w("A.3", R)


def row(l, K):
    return (
        [l, f"{100*(1-np.trace(K)/K.sum()):.1f}"]
        + [f"{100*K[i,i]/K[:,i].sum():.0f}" for i in range(4)]
        + [sv(K[i].sum() - K[:, i].sum()) for i in range(4)]
    )


R = [
    [
        "Estimate",
        "Entering another ocean (%)",
        "Atlantic returning (%)",
        "Pacific returning (%)",
        "Indian returning (%)",
        "Arctic returning (%)",
        "Atlantic net (Sv)",
        "Pacific net (Sv)",
        "Indian net (Sv)",
        "Arctic net (Sv)",
    ]
]
for l, k in (
    ("ERA5, 1991–2020 (main estimate)", "era"),
    ("ERA5, observed discharge applied at each river mouth", "mouth"),
    ("One tracer layer, 5.6° grid", "2l_c"),
    ("Two tracer layers", "2l_3"),
    ("Two tracer layers, no exchange", "2l_0"),
    ("Two tracer layers, tenfold exchange", "2l_10"),
    ("Particle tracking", "utrack"),
    ("ERA5, 2024", "era2024"),
    ("ERA5, 2025", "era2025"),
    ("Second analysis, 2024", "cfs2024"),
    ("Second analysis, 2025", "cfs2025"),
    ("Second analysis, 2026", "cfs2026"),
    ("Reversed winds, ERA5", "rev"),
    ("Reversed winds, second analysis, 2024", "cfsrev2024"),
    ("Reversed winds, second analysis, 2025", "cfsrev2025"),
):
    R.append(row(l, S["K_" + k]))
w("B.1", R)
W = np.load(M + "warm.npz", allow_pickle=True)
X = W["X14"]
ML = list(W["ML"])
Z = np.load(M + "fig3.npz", allow_pickle=True)
fo = lambda A: 100 * (1 - np.trace(A) / A.sum())
mis = lambda A: A.sum() - np.trace(A)
at = lambda A, i: 100 * (1 - A[i, i] / A[i].sum())
R = [
    [
        "Model",
        "Member",
        "Entering another ocean 1985–2014 (%)",
        "2071–2100, SSP2-4.5 (%)",
        "2071–2100, SSP5-8.5 (%)",
        "Water returning, change (%)",
        "Water entering another ocean, change (%)",
        "Atlantic share from other oceans, change (%)",
        "Arctic share from other oceans, change (%)",
        "Total share on 1.25° grid, change (%)",
    ]
]
m125 = list(Z["m125"])
Q = []
for m in sorted(ML):
    h, a, b = X[ML.index(m)]
    q = [
        fo(h),
        fo(a) if np.isfinite(a).all() else np.nan,
        fo(b),
        100 * (np.trace(b) / np.trace(h) - 1),
        100 * (mis(b) / mis(h) - 1),
        at(b, 0) - at(h, 0),
        at(b, 3) - at(h, 3),
        (lambda c: fo(c[1]) - fo(c[0]))(Z["X125"][m125.index(m)]) if m in m125 else np.nan,
    ]
    Q.append(q)
    R.append([m, "r1i1p1f2" if m in ("CNRM-CM6-1", "CNRM-ESM2-1") else "r1i1p1f1"] + [g(v) for v in q])
R.append(["Mean", ""] + [g(v) for v in np.nanmean(Q, 0)])
w("C.1", R)
MEM = pd.read_csv(M + "members39.csv").set_index("model").member
E = pd.read_csv(M + "ens585.csv").set_index("m")
E2 = pd.read_csv(M + "ens245.csv").set_index("m")
O = pd.read_csv(M + "ens585own.csv").set_index("m")
R = [
    [
        "Model name",
        "Member",
        "Warming since 1985–2014 (°C)",
        "Water returning, change (%)",
        "Water entering another ocean, change (%)",
        "Total share from other oceans, change (%)",
        "Atlantic share, change (%)",
        "Total share, own runoff, change (%)",
        "Total share, SSP2-4.5, change (%)",
    ]
]
Q = []
for m in sorted(E.index, key=str.lower):
    r = E.loc[m]
    q = [r.dT, r.hm, r.wr, r.dG, r.dA, O.dG.get(m, np.nan), E2.dG.get(m, np.nan)]
    Q.append(q)
    R.append([m, MEM[m]] + [g(v) for v in q])
R.append(["Mean", ""] + [g(v) for v in np.nanmean(Q, 0)])
w("C.2", R)

D = np.load(M + "isimip47.npz", allow_pickle=True)
c = [str(x) for x in D["cols"]]
T8 = pd.DataFrame(D["T"], columns=c)
T8["hm_"] = [str(x) for x in D["hm"]]
from appendix_panels import NAME

R = [
    [
        "Hydrological model",
        "Simulations",
        "Total runoff, change (%)",
        "Water returning, change (%)",
        "Water entering another ocean, change (%)",
        "Total share from other oceans, change (%)",
        "Atlantic share, change (%)",
        "Arctic share, change (%)",
    ]
]
C = ["Q", "hm", "wr", "dG", "dA", "dR"]
for m in sorted(T8.hm_.unique(), key=lambda k: NAME[k].lower()):
    q = T8[T8.hm_ == m]
    R.append([NAME[m], str(len(q))] + [g(v) for v in q[C].mean()])
R.append(["Mean of simulations", str(len(T8))] + [g(v) for v in T8[C].mean()])
w("F.1", R)

# S9, S10: runoff of every hydrological simulation combined with the vapour source of every climate model
Cx = pd.read_csv(M + "cross47x14.csv")
r2 = lambda v, n=1: mn(f"{v:.{n}f}")
R = [
    [
        "Land area",
        "Global share, mean change (%)",
        "Global share, range (%)",
        "Pairs with a rise in the global share",
        "Atlantic share, mean change (%)",
        "Pairs with a rise in the Atlantic share",
        "Arctic share, mean change (%)",
        "Pairs with a fall in the Arctic share",
        "Atlantic inflow kept (%)",
        "Arctic inflow kept (%)",
    ]
]
KP = dict(
    all=(100, 100), noSA=(55, 100), noNH=(90, 1), noboth=(45, 1)
)  # share of the present river inflow of each ocean that the selection keeps
for k, l in (
    ("all", "All land"),
    ("noSA", "Without tropical South America"),
    ("noNH", "Without land north of 50° N"),
    ("noboth", "Without both"),
):
    q = Cx[Cx["mask"] == k]
    R.append(
        [
            l,
            r2(q.dG.mean()),
            f"{r2(q.dG.min())} to {r2(q.dG.max())}",
            str(int((q.dG > 0).sum())),
            r2(q.dA.mean()),
            str(int((q.dA > 0).sum())),
            r2(q.dR.mean()) if KP[k][1] > 5 else "–",
            str(int((q.dR < 0).sum())) if KP[k][1] > 5 else "–",
            str(KP[k][0]),
            str(KP[k][1]),
        ]
    )
w("F.2", R)
R = [
    [
        "Vapour source from",
        "All land, mean change (%)",
        "Simulations with a rise",
        "Without both regions, mean change (%)",
        "Simulations with a rise ",
    ]
]
for m in sorted(ML, key=str.lower):
    a, b = (Cx[(Cx.src == m) & (Cx["mask"] == k)].dG for k in ("all", "noboth"))
    R.append([m, r2(a.mean()), str(int((a > 0).sum())), r2(b.mean()), str(int((b > 0).sum()))])
a, b = (Cx[Cx["mask"] == k].dG for k in ("all", "noboth"))
R.append(["All pairs", r2(a.mean()), str(int((a > 0).sum())), r2(b.mean()), str(int((b > 0).sum()))])
w("F.3", R)
# S11: land regions
G = pd.read_csv(M + "regions.csv")
iv = lambda a, b, c, n: f'{mn(f"{a:,.{n}f}")} ({mn(f"{b:,.{n}f}")} to {mn(f"{c:,.{n}f}")})'
R = [
    [
        "Land area",
        "Contribution to the rise in the share (%)",
        "Models with a positive contribution",
        "Water entering another ocean, change (km³ yr⁻¹)",
        "Water returning, change (km³ yr⁻¹)",
    ]
]
for i, r in G.iterrows():
    R.append(
        [r.region.replace("North of 50N", "Land north of 50° N")]
        + [
            iv(r.share_mean, r.share_lo, r.share_hi, 1),
            str(int(r.share_n_up)),
            iv(r.transfer_mean, r.transfer_lo, r.transfer_hi, 0),
            iv(r.return_mean, r.return_lo, r.return_hi, 0),
        ]
    )
xo = np.load(M + "region_ocean.npz")["X"].astype(float).sum(2)
qo = xo.sum(3)
ow_ = np.einsum("mpdd->mpd", xo)
tr_ = qo - ow_
hb = (tr_.sum(2) / qo.sum(2)).mean(1)[:, None]
co = 100 * ((tr_[:, 1] - tr_[:, 0]) - hb * (qo[:, 1] - qo[:, 0])) / qo.sum(2).mean(1)[:, None]


def cv(v, n):
    v = np.asarray(v, float)
    r_ = np.random.default_rng(1)
    q = np.percentile(v[r_.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5])
    z0 = lambda t: (
        mn(f"{t+0:,.{n}f}").replace("−0.0", "0.0") if abs(t) < 0.5 * 10 ** -n else mn(f"{t:,.{n}f}")
    )
    return f"{z0(v.mean())} ({z0(q[0])} to {z0(q[1])})"


for d_, n_ in enumerate(("Atlantic", "Pacific", "Indian Ocean", "Arctic Ocean")):
    R.insert(
        -1,
        [
            f"Rivers entering the {n_}",
            cv(co[:, d_], 1),
            str(int((co[:, d_] > 0).sum())),
            cv(tr_[:, 1, d_] - tr_[:, 0, d_], 0),
            cv(ow_[:, 1, d_] - ow_[:, 0, d_], 0),
        ],
    )
R[0][0] = "Land or receiving ocean"
w("E.1", R)
# S12: paths of the additional water
A7 = W["A"]
dA = A7[:, 1] - A7[:, 0]
CN = [
    "North America",
    "South America",
    "Europe",
    "Northern Asia",
    "Africa",
    "Southern and eastern Asia",
    "Oceania",
]
rg = np.random.default_rng(3)
P = [(dA[:, c, d, k].mean(), c, d, k) for c in range(7) for d in range(4) for k in range(4) if d != k]
P.sort(reverse=True)
tot = sum(p[0] for p in P)
R = [
    [
        "Source ocean",
        "Land",
        "Receiving ocean",
        "1985–2014 (km³ yr⁻¹)",
        "Change (km³ yr⁻¹)",
        "95% interval",
        "Models with an increase",
    ]
]
n0 = 0
for v, c, d, k in P:
    if v < 20:
        continue
    x = dA[:, c, d, k]
    b = np.percentile(x[rg.integers(0, 14, (20000, 14))].mean(1), [2.5, 97.5])
    n0 += v
    R.append(
        [
            N[k],
            CN[c],
            N[d],
            f(A7[:, 0, c, d, k].mean()),
            f(v),
            f"{mn(f(b[0]))} to {mn(f(b[1]))}",
            f"{int((x>0).sum())}",
        ]
    )
h0 = sum(A7[:, 0, c, d, k].mean() for v, c, d, k in P)
tt = np.array([sum(dA[m, c, d, k] for v, c, d, k in P) for m in range(14)])
b = np.percentile(tt[np.random.default_rng(1).integers(0, 14, (20000, 14))].mean(1), [2.5, 97.5])
oth = np.array([sum(dA[m, c, d, k] for v, c, d, k in P if v < 20) for m in range(14)])
bo = np.percentile(oth[rg.integers(0, 14, (20000, 14))].mean(1), [2.5, 97.5])
R.append(
    [
        "All other paths",
        "",
        "",
        f(sum(A7[:, 0, c, d, k].mean() for v, c, d, k in P if v < 20)),
        f(oth.mean()),
        f"{mn(f(bo[0]))} to {mn(f(bo[1]))}",
        f"{int((oth>0).sum())}",
    ]
)
R.append(["All paths", "", "", f(h0), f(tot), f"{f(b[0])} to {f(b[1])}", f"{int((tt>0).sum())}"])
w("G.1", R)
print("paths listed", n0 / tot)
# S13: sea ice and the source of Arctic river water
d = pd.read_csv(M + "ice_models.csv").sort_values("m", key=lambda s: s.str.lower())
R = [
    [
        "Climate model",
        "Sea-ice area 1985–2014 (10⁶ km²)",
        "Sea-ice area 2071–2100 (10⁶ km²)",
        "Arctic evaporation, change (%)",
        "Part of this rise where ice is lost (%)",
        "Arctic water in Arctic rivers, change (%)",
        "Share from other oceans, change (%)",
        "With ice-loss evaporation held (%)",
        "With all Arctic evaporation held (%)",
        "With other Arctic evaporation held (%)",
    ]
]
Q = []
for _, r in d.iterrows():
    q = [
        r.ice0,
        r.ice1,
        100 * r.dE / r.E0,
        100 * r.dZ / r.dE,
        100 * (r.own1 / r.own0 - 1),
        r.full,
        r.fixZ,
        r.fixE,
        r.fixO,
    ]
    Q.append(q)
    R.append([r.m] + [g(v, 0 if i in (2, 3, 4) else 1 if i < 2 else 2) for i, v in enumerate(q)])
q = np.mean(Q, 0)
R.append(["Mean"] + [g(v, 0 if i in (2, 3, 4) else 1 if i < 2 else 2) for i, v in enumerate(q)])
w("H.1", R)

# Table B.2: other limits of the source oceans
d = pd.read_csv(M + "ocean_boundaries.csv")
R = [
    [
        "Ocean boundaries",
        "Share entering another ocean, 1991–2020 (%)",
        "Share in climate models, 1985–2014 (%)",
        "Change in share by 2071–2100 (%)",
        "Models with a rise",
        "Change in water entering another ocean (%)",
        "Change in water returning (%)",
    ]
]
iv = lambda a, b, c: f"{g(a)} ({g(b)} to {g(c)})".replace("−0.0", "0.0")
for _, r in d.iterrows():
    R.append(
        [
            r.boundaries,
            f"{r.now_era:.1f}",
            f"{r.now_models:.1f}",
            iv(r.rise, r.lo, r.hi),
            f"{int(r.n_up)} of {int(r.n)}",
            iv(r.transfer, r.tlo, r.thi),
            iv(r.ret, r.rlo, r.rhi),
        ]
    )
w("B.2", R)


# Table C.3: origin of the river water gained and lost
def ci(v, n=20000, s=1):
    v = np.asarray(v, float)
    r = np.random.default_rng(s)
    q = np.percentile(v[r.integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])
    return v.mean(), *q


def c_(v, d=0):
    a, b, e = ci(v)
    return mn(f"{a:,.{d}f} ({b:,.{d}f} to {e:,.{d}f})")


def row(nm, v):
    v = np.asarray(v, float)
    k = v[:, 1] - v[:, 3]
    return [nm, c_(v[:, 0]), c_(v[:, 1]), c_(v[:, 2]), c_(v[:, 3]), c_(k), f"{int((k>0).sum())} of {len(k)}"]


def pc(P):
    t = np.asarray(P)
    return np.c_[
        t[..., 0], 100 * t[..., 1] / t[..., 0], t[..., 2], 100 * t[..., 3] / np.maximum(t[..., 2], 1e-9)
    ]


z = np.load(M + "gainloss2.npz")
h = np.load(M + "gainloss2_ghm.npz")
a = np.load(M + "amazon_hold.npz")
R = [
    [
        "Calculation",
        "Water gained (km³ yr⁻¹)",
        "Gain from another ocean (%)",
        "Water lost (km³ yr⁻¹)",
        "Loss from another ocean (%)",
        "Difference (%)",
        "Runs with a positive difference",
    ],
    row("All land, high emissions", z["R_main"]),
]
for d, n in enumerate(("Atlantic", "Pacific", "Indian Ocean", "Arctic Ocean")):
    R.append(row(f"Rivers entering the {n}", pc(z["X_main"][:, d])))
R.append(row("All land, 5 arcmin network", pc(np.load(M + "gainloss_hs5.npz")["P"].sum(1))))
for n, k in (
    ("All land, by grid cell", "cells"),
    ("All land, middle scenario", "s245"),
    ("All land, own runoff", "own"),
):
    R.append(row(n, z["R_" + k]))
R.append(row("All land, hydrological models", pc(h["A"].sum(1))))
for n, k in (
    ("Without tropical South America", "noSA"),
    ("Without land north of 50° N", "noNH"),
    ("Without both", "neither"),
):
    R.append(row(n, z["R_" + k]))
for n, k in (
    ("Amazon discharge held at present", "held"),
    ("Amazon discharge 6.5% higher than at present", "up6.49"),
    ("The same, with the projected global total", "same_total"),
    ("Global river discharge held at present", "nogrow_side_as_projected"),
    ("The same, with the Amazon 6.5% higher than at present", "nogrow_side_up"),
):
    R.append(row(n, a[k][:, [9, 1, 10, 2]]))
for n, k in (
    ("Hydrological models, Amazon held at present", "held"),
    ("Hydrological models, Amazon 6.5% higher", "up"),
    ("Hydrological models, global discharge held at present", "nogrow_side"),
    ("The same, with the Amazon 6.5% higher", "nogrow_side_up"),
):
    R.append(row(n, a["hydro_" + k][:, [3, 1, 4, 2]]))
w("C.3", R)

# Table 2: gain and loss of river water under prescribed changes in discharge
R = [
    [
        "Future discharge",
        "Simulations",
        "Gain from another ocean (%)",
        "Loss from another ocean (%)",
        "Gain minus loss (%)",
        "Rise in the share (%)",
        "Simulations with a rise",
    ]
]
for s, T_ in (
    ("14 climate models", ("projected", "held", "up6.49", "nogrow_side_as_projected", "nogrow_side_up")),
    (
        "47 hydrological simulations",
        ("hydro_projected", "hydro_held", "hydro_up", "hydro_nogrow_side", "hydro_nogrow_side_up"),
    ),
):
    for n, k in zip(
        (
            "Projected discharge",
            "Amazon held at present",
            "Amazon 6.5% above present",
            "Global total held at present",
            "Global total held, Amazon 6.5% above present",
        ),
        T_,
    ):
        v = a[k]
        R.append(
            [
                n,
                s,
                c_(v[:, 1]),
                c_(v[:, 2]),
                c_(v[:, 1] - v[:, 2]),
                c_(v[:, 0], 1),
                f"{int((v[:,0]>0).sum())} of {len(v)}",
            ]
        )
w("2", R)
