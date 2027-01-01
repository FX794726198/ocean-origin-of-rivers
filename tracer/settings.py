"""Folders, models and constants shared by the scripts in tracer/ and analysis/.

Large downloads and intermediate fields go to raw/, which is not part of the repository. Set RAW_DIR to keep them elsewhere.
"""

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.environ.get("RAW_DIR", os.path.join(ROOT, "raw"))

OCEANS = ["Atlantic", "Pacific", "Indian", "Arctic"]  # codes 1 to 4, inland drainage is 5
RE = 6.371e6  # radius of the Earth (m)
KM3 = 31557e-9  # kg per second to km3 per year
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31.0])

# climate models with daily humidity and wind on pressure levels
MODELS = [
    "CanESM5",
    "CNRM-ESM2-1",
    "MPI-ESM1-2-LR",
    "IITM-ESM",
    "INM-CM5-0",
    "INM-CM4-8",
    "IPSL-CM6A-LR",
    "CNRM-CM6-1",
    "MRI-ESM2-0",
    "GFDL-CM4",
    "CESM2-WACCM",
    "CMCC-CM2-SR5",
    "NorESM2-MM",
    "EC-Earth3",
]
MODELS_245 = [m for m in MODELS if m not in ("CanESM5", "IITM-ESM")]
MODELS_ICE = [m for m in MODELS if m != "IITM-ESM"]
MEMBER = {"CNRM-CM6-1": "r1i1p1f2", "CNRM-ESM2-1": "r1i1p1f2"}  # all others r1i1p1f1
PERIOD = {"historical": 1985, "ssp585": 2071, "ssp245": 2071}  # first of 30 years

ERA5_STORE = "gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
CMIP6_CATALOGUE = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"


def raw(*parts):
    """Path below raw/; the folder is created if needed."""
    p = os.path.join(RAW, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def data(name):
    return os.path.join(DATA, name)


def member(model):
    return MEMBER.get(model, "r1i1p1f1")


def cmip6_catalogue(variables, tables, experiments):
    """Rows of the public CMIP6 catalogue on Google Cloud for the given variables."""
    import pandas as pd

    p = raw("pangeo-cmip6.csv")
    if not os.path.exists(p):
        import urllib.request

        urllib.request.urlretrieve(CMIP6_CATALOGUE, p)
    cols = ["source_id", "experiment_id", "member_id", "table_id", "variable_id", "grid_label", "zstore"]
    c = pd.read_csv(p, usecols=cols)
    return c[c.variable_id.isin(variables) & c.table_id.isin(tables) & c.experiment_id.isin(experiments)]


def open_cmip6(catalogue, model, run, experiment, table, variable):
    import xarray as xr

    c = catalogue
    c = c[(c.source_id == model) & (c.member_id == run) & (c.experiment_id == experiment)]
    c = c[(c.table_id == table) & (c.variable_id == variable)]
    if not len(c):
        return None
    return xr.open_zarr(c.zstore.iloc[-1], storage_options={"token": "anon"}, chunks=None, consolidated=None)
