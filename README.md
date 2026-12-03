# Code for Wasserstein and Steenburgh (2027)

Python scripts that produce the figures in Wasserstein and Steenburgh (2027), a study
of the basin-range-effects on precipitation in central Wasatch Range, Utah, during a
23–24 January 2017 event. The analysis compares two WRF simulations:

- **CNTRL**: the control simulation
- **NOUP**: the sensitivity simulation compared with CNTRL throughout the paper

Two periods are analyzed:

- **Pre-trough:** 0300–0900 UTC 23 January 2017
- **Post-trough:** 2100 UTC 23 January – 0400 UTC 24 January 2017
 
<!-- > **Citation:** -->

## Contents

```
Wasserstein_Steenburgh_2027_code/
├── Fig01_study_area_map.py ... Fig15_vapor_flux.py   one script per figure
├── traj_io.py                   reader for LAGRANTO trajectory files (Figs 9, 10, 14)
├── data/
│   ├── SWIVT_precip_QC_summary.csv   manual station QC calls (Figs 3, 7)
│   └── KMTX_Radar_QPE_ZS_*.npz       KMTX radar-estimated precipitation, one per period (Fig 3)
└── Fig/                         output figures (Fig_01.png ... Fig_15.png)
```

Each script makes exactly one figure and saves it to `Fig/Fig_NN.png` next to
the script.

| Figure | Script | Description |
|---|---|---|
| 1 | `Fig01_study_area_map.py` | Study-area map and west–east terrain profile |
| 2 | `Fig02_domain_map.py` | WRF domains, terrain, analysis boxes |
| 3 | `Fig03_era5_radar_overview.py` | ERA5 IVT / 500-hPa height / 700-hPa T and wind, and KMTX radar-estimated precipitation with station totals |
| 4 | `Fig04_era5_time_height.py` | ERA5 IVT and time–height section at Salt Lake City |
| 5 | `Fig05_wrf_synoptic_overview.py` | WRF CNTRL synoptic overview (counterpart of Fig. 3 top row) |
| 6 | `Fig06_wrf_time_height.py` | WRF CNTRL IVT and time–height section at Salt Lake City |
| 7 | `Fig07_precip_validation.py` | WRF CNTRL precipitation vs. station observations; Alta Collins time series |
| 8 | `Fig08_precip_difference.py` | CNTRL, NOUP, and CNTRL − NOUP precipitation for both periods |
| 9 | `Fig09_w_plan_view_trajectories.py` | Period 1 vertical velocity, water paths, and Lone Peak back-trajectories |
| 10 | `Fig10_traj_cross_sections.py` | Period 1 cross sections along the Lone Peak trajectory |
| 11 | `Fig11_snow_growth_profiles.py` | Period 1 Wasatch-box snow growth and hydrometeor profiles |
| 12 | `Fig12_w_plan_view.py` | Period 2 vertical velocity and cross-section line |
| 13 | `Fig13_cross_sections.py` | Period 2 cross sections along the bent W→NE line |
| 14 | `Fig14_q_trajectories.py` | Period 2 specific humidity along central Wasatch back-trajectories |
| 15 | `Fig15_vapor_flux.py` | Period 2 water vapor flux at 2000 m MSL and along the bent cross section |

Some scripts also print diagnostics used in the manuscript.

## Running

Set the data paths at the top of each script, then run it from any
directory. For example, Fig. 8 needs only the CNTRL and NOUP WRF output.
Point it at the directories holding each run's `wrfout_d03_*` files:

```python
# Fig08_precip_difference.py
CNTRL_PATH = '/path/to/CNTRL/wrfout/'
NOUP_PATH  = '/path/to/NOUP/wrfout/'
```

then run

```bash
python Fig08_precip_difference.py      # writes Fig/Fig_08.png
```

Figs 3 and 7 also download station data from the Synoptic Data API; set
your API token first with `export SYNOPTIC_TOKEN=<your token>` (csh/tcsh:
`setenv SYNOPTIC_TOKEN <token>`).

Scripts that average 2-min WRF output over a period (e.g. Figs 9–15) read
many large files and can take several minutes.

## Software

The scripts were run with Python 3.8 and:

| Package | Version |
|---|---|
| numpy | 1.24.2 |
| scipy | 1.10.0 |
| pandas | 1.5.3 |
| xarray | 2022.11.0 |
| matplotlib | 3.7.0 |
| cartopy | 0.21.1 |
| netCDF4 | 1.6.2 |
| wrf-python | 1.3.4.1 |
| metpy | 1.5.1 |
| arm-pyart | (provides the `pyart_HomeyerRainbow` colormap, Fig. 15) |
| geopandas | 0.12.2 |
