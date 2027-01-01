"""Page layout in millimetres and type sizes."""

import os, urllib.request
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ style
FS = dict(tick=8.5, legend=8.5, label=9, title=9, letter=11, min=7)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS["tick"],
        "axes.labelsize": FS["label"],
        "axes.titlesize": FS["title"],
        "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["legend"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.labelpad": 2,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.edgecolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#222222",
        "axes.labelcolor": "#222222",
        "lines.linewidth": 0.9,
        "lines.markersize": 3.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "hatch.linewidth": 0.4,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
    }
)
INK = "#222222"


# ------------------------------------------------------------------ millimetre layout
class Fig:
    """Figure laid out in millimetres from the top-left corner. Plan column x and row tops as shared constants (cols(), rows())
    so panels in a row share top and height and panels in a column share left edge and width."""

    def __init__(self, w=183, h=150):
        self.W, self.H = w, h
        self.f = plt.figure(figsize=(w / 25.4, h / 25.4))

    def ax(self, x, y, w, h, **k):
        return self.f.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **k)

    def cols(self, left, widths, gap):
        xs, x = [], left
        for w in widths:
            xs.append(x)
            x += w + gap
        return xs

    def rows(self, top, heights, gap=2.5):
        ys, y = [], top
        for h in heights:
            ys.append(y)
            y += h + gap
        return ys

    def letter(self, x, y, s):
        return self.f.text(
            x / self.W, 1 - y / self.H, s, fontsize=FS["letter"], fontweight="bold", va="top", ha="left"
        )

    def text(self, x, y, s, **k):
        return self.f.text(x / self.W, 1 - y / self.H, s, **k)

    def save(self, stem, dpi=450, formats=("png", "pdf")):
        os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
        for f in formats:
            self.f.savefig(f"{stem}.{f}", dpi=dpi)
        plt.close(self.f)


# ------------------------------------------------------------------ maps
NE_DIR = os.environ.get("NE_DIR", os.path.expanduser("~/.cache/natural_earth"))
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{}.geojson"


def ne(name="ne_50m_land"):
    """Path to a Natural Earth GeoJSON layer (downloaded once)."""
    os.makedirs(NE_DIR, exist_ok=True)
    p = os.path.join(NE_DIR, name + ".geojson")
    if not os.path.exists(p):
        urllib.request.urlretrieve(NE_URL.format(name), p)
    return p
