# Data and code for: Satellite Evapotranspiration of Persistent Florida Citrus Groves in the Huanglongbing Era: Reference ET, Canopy and Soil Water Storage

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24534651.svg)](https://doi.org/10.5281/zenodo.24534651)

Hugo Rodrigues, Range Cattle Research and Education Center, Institute of Food and Agricultural
Sciences, University of Florida, Ona, FL, USA.

This archive holds the scripts, derived data and figures behind every number, table and figure
of the article in *Land* (MDPI), manuscript land-4762742, Special Issue "Monitoring and Modelling
the Water and Carbon Dynamics in the Soil-Plant-Atmosphere Continuum".

- **Version 1.1** corresponds to the first revision of the manuscript and its Supplementary
  Materials. It adds scripts 27–36 and their outputs: the full 2004–2010 tower record,
  alternative treatments of the FAWN wind record, reference points for the canopy index and
  for land use in 2005, the CDL and NASS citrus areas, Sentinel-2 winter greenness, storm
  rainfall and an extended placebo set for the hurricanes, and the sensitivity analyses of the
  revision (block sizes, spatial dependence, multiple comparisons, missing data, cell
  threshold, variants of Equation (6)).
- **Version 1.0** corresponds to the submitted manuscript (https://doi.org/10.5281/zenodo.24534652).

All versions: https://doi.org/10.5281/zenodo.24534651.

## Contents

| Folder | Content |
| --- | --- |
| `scripts/` | Python scripts 01–36 (workflow, figures, the manuscript build and the Supplementary Materials build). `WORKFLOW.md` describes each script and the order of execution. |
| `data/raw/` | Inputs that are not served by Google Earth Engine: FAWN daily reports and station list (`fawn/`), ERA5-Land and gridMET wind at the FAWN stations (`fawn/wind_reanalysis_at_stations.csv`), HURDAT2 best tracks (`hurdat/`), the USGS NWIS daily ET record of site 271042081462301, May 2004 to August 2010 (`usgs/`), and county and state boundaries from Census TIGER 2018 (`boundaries/`). |
| `data/processed/` | Derived tables (CSV). Monthly cell series are in `data/processed/series/`. Reference point sheets and image chips are in `data/processed/reference_sheets/`. |
| `figures/` | Figures 1–9 of the article and Supplementary Figure S1 (PNG and PDF). |

Earth Engine inputs (OpenET v2.1, gridMET, ERA5-Land, USDA CDL, NAIP, Sentinel-2, USFS TCC) are
not redistributed; their identifiers are in Table 1 of the article and in the scripts. gNATSGO
rasters are read from the Microsoft Planetary Computer (`scripts/22_canopy_soils.py`). The
reference point chips are cut from NAIP imagery (USDA Farm Production and Conservation Business
Center), which is in the public domain.

## Main derived tables

| File | Content |
| --- | --- |
| `citrus_cells_1km.csv` | The 1698 one-kilometre analysis cells: id, Albers centre (EPSG:5070), county, persistent-citrus share and area (ha). |
| `series/openet_cells_<year>.csv`, `series/<model>/` | Monthly OpenET ET (ensemble and six models), gridMET ET₀ and valid-pixel count per cell. |
| `series/fawn_eto_cells[_windclim].csv` | Monthly FAWN ET₀ per cell (measured wind / wind-standardized). |
| `series/fawn_eto_cells_<treatment>.csv` | Monthly FAWN ET₀ per cell under the four alternative wind treatments: `detrended`, `era5`, `gridmet` (station climatology scaled by the daily reanalysis anomaly) and `fao_2ms`. |
| `series/extra/` | OpenET bias-corrected gridMET ET₀ and the SSEBop clear-observation count per cell-month. |
| `fawn_stations.csv`, `fawn_daily.csv`, `fawn_station_monthly*.csv` | FAWN station list, daily FAO-56 inputs and monthly station ET₀ (raw, scaled, wind-standardized and alternative wind treatments). |
| `annual_cells_<eto>[_<model>].csv`, `annual_region_<eto>[_<model>].csv` | Annual ET, ET₀ and K~c,act~ per cell and per region (common cell-year support across the four ET₀ scenarios). No ET₀ suffix = raw gridMET; `_gridmet_bc`, `_fawn`, `_fawn_windclim`. |
| `trend_robustness.csv` | Trends, period contrasts (100 × Δln) with three bootstrap intervals, decomposition and sup-F break test. |
| `model_comparison.csv` | Results per OpenET product on the cell-years common to all seven. |
| `tower_*.csv` | Evaluation at the Arcadia citrus ET tower: monthly pairs, metrics, bias by calendar month and by year, and the change between 2004–2006 and 2008–2010. |
| `wind_*.csv` | Wind trends at the stations, the effect of wind standardization on ET₀, and results under the alternative wind treatments. |
| `hurricane_*.csv` | Wind and rainfall exposure per cell and event, event curves, gradients, joint wind–rainfall fits, placebo slopes (nine Septembers and 136 storm-free months) and pre-event checks. |
| `kc_*_vs_ifas*.csv` | Monthly observed coefficients and the difference from the historical UF/IFAS curve. |
| `naip_*.csv`, `soils_cells_citrus.csv`, `structure_soil_*.csv` | NAIP canopy index, histograms and flight dates; gNATSGO soil water storage over citrus pixels; canopy and soil analyses. |
| `reference_*.csv` | The 240 reference points, their labels (2005, 2019, 2023), the accuracy of the canopy index, the paired change in crown share and the 2005 land use. |
| `s2_*.csv` | Sentinel-2 winter NDVI per cell, regional trajectories, within-winter change, agreement with NAIP and Equation (6) with Sentinel-2 canopy change. |
| `cdl_citrus_area.csv` | Citrus area mapped by the CDL each year in the citrus belt, against the persistent mask. |
| `rev_*.csv` | Sensitivity analyses of the first revision (script 31): block sizes, autocorrelation, spatial correlogram, effective number of cells, multiple comparisons, missing data, product consistency, cell threshold, Equation (6) variants and NAIP flight date. |

## Where each result comes from

| Article item | Script | Output |
| --- | --- | --- |
| Figure 1 | `15_fig_map.py` | `figures/fig_study_area` |
| Section 3.1, Figure 2, Table S2 | `05`, `06`, `18`, `30_wind_alternatives.py`, `07_fig_eto_sensitivity.py` | `eto_station_*`, `eto_drivers_*`, `fawn_cv*`, `wind_*.csv`, `figures/fig_eto_sensitivity` |
| Section 3.2, Table 5, Figure 3, Table S1 | `12_validate_tower.py`, `13_fig_tower.py`, `31_revision_sensitivity.py` | `tower_*.csv`, `rev_tower_bias.csv`, `figures/fig_tower_validation` |
| Section 3.3, Table 6, Figures 4 and 5, Tables S3a–S3c | `03_summarize_series.py`, `19_trend_robustness.py`, `20_fig_decomposition.py`, `04_fig_kc_trend.py`, `31` | `annual_region_*`, `trend_robustness.csv`, `rev_block_sizes.csv`, `rev_autocorrelation.csv`, `rev_spatial_correlogram.csv`, `rev_effective_n.csv`, `rev_multiple_comparisons.csv`, `figures/fig_decomposition`, `figures/fig_kc_trend*` |
| Section 3.4, Tables S4a and S4b | `17_extract_extra.py`, `21_observability.py`, `31` | `observability_*.csv`, `rev_coverage.csv`, `rev_missing_by_season.csv`, `rev_missing_treatments.csv` |
| Section 3.5, Table 7, Figure 6, Tables S5a and S5b | `14_model_comparison.py`, `31` | `model_comparison.csv`, `rev_model_consistency.csv`, `rev_model_cell_rank_corr.csv`, `figures/fig_model_comparison` |
| Section 3.6, Tables 4 and 8, Figure 7, Table S6 | `08_hurricane_events.py` (`exposure`, `events`, `pretrend`), `33_hurricane_revision.py`, `09_fig_hurricane_events.py` | `hurricane_*.csv`, `figures/fig_hurricane_events` |
| Section 3.7, Tables 9–11, Figure 8, Tables S7–S10, Figure S1 | `22_canopy_soils.py`, `25_naip_canopy.py`, `23_structure_soil.py naip`, `24_fig_structure_soil.py`, `26_canopy_tables.py`, `27_sentinel2_greenness.py`, `28_cdl_citrus_area.py`, `29_reference_points.py`, `31`, `32_sentinel2_analysis.py`, `35_fig_s1_sentinel2.py` | `structure_soil_*_naip.csv`, `reference_*.csv`, `s2_*.csv`, `cdl_citrus_area.csv`, `rev_share_threshold.csv`, `rev_eq6_*.csv`, `rev_naip_flight_date.csv`, `figures/fig_structure_soil`, `figures/fig_s1_sentinel2` |
| Section 3.8, Table 12, Figure 9 | `10_kc_vs_ifas.py`, `11_fig_kc_vs_ifas.py` | `kc_gap_vs_ifas*.csv`, `figures/fig_kc_vs_ifas` |
| Manuscript and Supplementary Materials | `16_build_manuscript.py`, `36_build_supplement.py` | Word files (need the manuscript sources and the MDPI template, which are not archived) |

## Reproducing

Python 3.13 with the packages in `requirements.txt`. Scripts that read Earth Engine need an
authenticated account and the environment variable `EE_PROJECT` set to your own Earth Engine
project. Every analysis step after the extraction (scripts 03, 04, 07, 09–11, 13, 14, 19–21,
23, 24, 31, 32 and 35, and the `score` step of script 29) runs from the CSV files in this
archive without Earth Engine. Bootstrap intervals use fixed random seeds.

## Licences

Code (`scripts/`): MIT License (`LICENSE-CODE`). Derived data and figures: Creative Commons
Attribution 4.0 International (`LICENSE-DATA`). Third-party inputs in `data/raw/` keep the terms
of their providers (FAWN, University of Florida; NOAA National Hurricane Center; U.S. Geological
Survey; U.S. Census Bureau; ECMWF Copernicus ERA5-Land; gridMET, University of California
Merced); the U.S. federal data are in the public domain.

## Citation

Please cite the article and this archive (see `CITATION.cff`).
