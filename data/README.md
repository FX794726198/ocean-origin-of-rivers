# Stored results

Arrays are in compressed numpy files and tables in csv files. Oceans follow the order Atlantic, Pacific, Indian, Arctic, as receiving ocean first and source ocean second. Codes in files are 1 to 4 in this order and 5 for inland drainage, or 0 to 3 where noted. River water is in km3 per year. Model arrays start with the 14 traced models in the order of `ML`. Grids of 2.5 degrees have 73 rows from 90 N to 90 S and 144 columns from 0 E, grids of 1 degree have 180 rows from the north and 360 columns from 0 E, and grids of 0.25 degrees have 721 rows and 1,440 columns.

| File | Content |
|---|---|
| `era1deg.npz` | Present climate in ERA5 on the 1 degree grid: source shares of rain (`s`), runoff (`ro`, kg per second), vapour fluxes, land share and share draining to each ocean |
| `reversed_winds.npz` | Source shares with reversed winds |
| `obs.npz`, `today.npz` | Exchange matrix scaled to observed discharge (`K`), discharge of 3,582 coastal boxes in 1949-2024 (`qy`) and their present source shares |
| `si.npz` | Exchange matrices with other data sets and methods (`K_*`, Table B.1) and river water in individual years |
| `ocean_boundaries.csv`, `ocean_budget.csv` | Test with other ocean boundaries (Table B.2), evaporation and precipitation over each ocean |
| `warm.npz` | 14 climate models: exchange matrices for 1985-2014, SSP2-4.5 and SSP5-8.5 (`X14`), by land group (`A`), and maps of runoff that returns and that is transferred |
| `region_ocean.npz`, `regions.npz`, `regions.csv`, `leave.npz` | Contribution of tropical South America, the land north of 50 N and all other land to the change |
| `gainloss2.npz`, `gainloss_src.npz`, `gainloss_hs5.npz` | Water that rivers gain and lose, by receiving ocean and by source, and on the 5 arcmin network |
| `gainloss2_ghm.npz`, `isimip47.npz`, `cross47x14.csv` | The same and the change in shares for 47 hydrological simulations, and combined with the vapour source of each climate model |
| `amazon_hold.npz` | Tests with prescribed discharge of the Amazon and of the whole world |
| `dec.npz`, `fig3.npz`, `warmcurves.npz`, `members39.csv`, `ens*.csv` | Parts of the change due to runoff and vapour source, alternative assumptions, and change with warming in 39 models |
| `fig5.npz`, `sea_ice.npz`, `arctic_evaporation.npz`, `ice_models.csv` | Atlantic and Arctic Oceans: change of source shares and evaporation, sea ice, and the test with present evaporation |
| `hist17.npz`, `gauges_matched.csv`, `validation.csv` | Comparison with river discharge records, and records against reanalysis runoff |
| `basins158.csv`, `basins_large.csv` | River basins: mouth, receiving ocean, area, runoff, source shares, and the angle between river course and vapour flux (`cos`) |
| `paths.npz` | Example paths of transferred water from the source ocean to the river mouth |
| `drain025.npz` | HydroSHEDS drainage on the 0.25 degree grid: receiving ocean (`basin`), cell of the mouth (`outl`), sea mask (`oc`) and ocean label (`oid`) |
| `network.npz`, `network_water.npz`, `network_change.npz` | 5 arcmin river network for the maps: cells, downstream steps, river water by source ocean, and projected change of returning and transferred water |
| `orography025.npz`, `relief01.npz`, `relief/`, `greenland25.npz` | Elevation, relief blocks of Figure 4 and a mask of Greenland |
| `route/` | Input of Figure 1: one hour of ERA5, rendered layers, samples of model runoff and the extent of the discharge records |
