# Ocean origin of rivers

Code and data for the article *Uneven runoff change sends a growing share of river water to an ocean other than its source*.

Every river carries water that evaporated from an ocean. This repository follows the vapour from the ocean where it rose, through rain and repeated evaporation over land, down the river network to the ocean that receives the river. It gives the exchange of river water among the Atlantic, Pacific, Indian and Arctic Oceans today and with warming, and holds everything needed to draw the figures and tables of the article.

## Contents

| Folder | Content |
|---|---|
| `tracer/` | Vapour fluxes, ocean tags, river network and the tests with water storage and sea ice |
| `river_accounting/` | River mouths, matched gauges, exchange matrices, and the water that rivers gain and lose, with its own [README](river_accounting/README.md) |
| `figures/` | One script for each figure of the article, and `appendix_figures.py` for the figures of the appendices |
| `tables/` | Tables of the article and its appendices as csv files |
| `data/` | Results that the figures and tables read, described in [data/README.md](data/README.md) |

## Figures and tables

```
pip install -r requirements.txt
python figures/render_all.py            # all figures, about two minutes
python figures/render_all.py fig02 fig06
python tables/make_tables.py
python river_accounting/gain_and_loss.py
```

The scripts write the figures to `figures/out/` and the tables to `tables/out/`. Neither folder is stored here. The first run downloads coastlines from [Natural Earth](https://www.naturalearthdata.com) to `~/.cache/natural_earth` (set `NE_DIR` to change the place). Tested with Python 3.13, numpy 2.5, matplotlib 3.11 and cartopy 0.26.

Figure `figN` in `figures/` is Figure N. Table 1 lists the data sources below. Table G.2 is `river_accounting/atlantic_river_water_by_model.csv` and Table I.1 is `river_accounting/gain_loss_observed_and_models.csv`. Intervals come from random resampling, so their last digit can differ from the article by one.

## Tracer

The main calculation is in `tracer/tagging.py` (Equations 1 to 3 of the article). Each grid cell exchanges vapour with its neighbours through separate eastward, westward, northward and southward monthly fluxes. Evaporation from the sea carries the label of its ocean, and evaporation from land the annual mean composition of the rain that falls there.

To run it from the original fields, go to `tracer/` and call the scripts in this order. They read public cloud archives without an account and write to `raw/`, which is not part of the repository (set `RAW_DIR` to change the place). The fluxes of the 14 climate models need the longest time, because about 1,200 model years of daily fields are read.

| Step | Script | Result |
|---|---|---|
| 1 | `ocean_map.py` | Ocean labels and a first drainage map from ERA5 orography |
| 2 | `river_network.py` | River mouths and receiving oceans from HydroSHEDS. Put `hyd_glo_dir_5m.zip` and `hyd_glo_msk_5m.zip` in `raw/hydrosheds/` |
| 3 | `era5_fluxes.py 0` to `era5_fluxes.py 7` | Monthly fluxes of ERA5 for 1991-2020 on a 1 degree grid, from 2,304 sampled hours |
| 4 | `era5_tagging.py`, `era5_tagging.py --reversed` | Present source of rain and runoff, and the test with reversed winds |
| 5 | `cmip6_fluxes.py` | Monthly fluxes of 14 climate models on a 2.5 degree grid |
| 6 | `cmip6_tagging.py` | Source shares, runoff and exchange matrix of each model and period |
| 7 | `cmip6_climate.py` | Temperature, snowfall and sea ice of the models |
| 8 | `storage.py MODEL EXPERIMENT` | Tests with snow and soil water (Appendix D) |
| 9 | `arctic_evaporation.py MODEL` | Part of sea-ice loss in the Arctic source of rivers (Appendix H) |

`MODEL` is a name from the list in `settings.py` and `EXPERIMENT` is `historical`, `ssp245` or `ssp585`. The results of steps 1 to 9, and of the further tests in the appendices, are stored in `data/` in the form that the figures and tables need.

## Data sources

| Data | Use | Source |
|---|---|---|
| ERA5 reanalysis | Tracing of present river water, individual years, two-layer test | https://doi.org/10.24381/cds.adbb2d47 |
| HydroSHEDS version 1 | River basins and mouths | https://www.hydrosheds.org |
| Terrain Tiles | Relief in the maps | https://registry.opendata.aws/terrain-tiles/ |
| Observed river discharge | Scaling, evaluation and past changes | https://doi.org/10.5281/zenodo.17379716 |
| Climate Forecast System version 2 | Second global analysis | https://registry.opendata.aws/noaa-cfs/ |
| Tracked moisture flows reconciled with ERA5 | Independent tracing method | https://doi.org/10.5281/zenodo.19101962 |
| Global Precipitation Climatology Project | Precipitation for past changes | https://doi.org/10.7289/V56971M6 |
| CMIP6 | Projections and sea ice | https://pangeo-data.github.io/pangeo-cmip6-cloud/ |
| ISIMIP3b | Runoff of global hydrological models | https://data.isimip.org |

## Licence

The code is released under the [MIT licence](LICENSE). The files in `data/` and `river_accounting/` are derived from the sources above, whose terms apply to them.
