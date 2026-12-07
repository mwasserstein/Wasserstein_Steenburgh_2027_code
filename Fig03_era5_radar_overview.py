#!/usr/bin/env python3
"""
Figure 3: ERA5 synoptic overview and KMTX radar-estimated precipitation
=======================================================================
  (a) / (c)  time-mean ERA5 IVT (filled), 500-hPa geopotential height (black),
             700-hPa temperature (red), and 700-hPa wind barbs for the
             pre-trough and post-trough periods
  (b) / (d)  KMTX 0.5 deg radar-estimated accumulated precipitation
             (Z = 75*S^2) over the same two periods, on the WRF Lambert
             projection, cropped to the box outlined in white on (a)/(c),
             with 30 m USGS DEM terrain contours and quality-controlled
             Synoptic station precipitation totals (numbers in boxes colored
             on the radar precipitation colormap)
Pre-trough period:  23 Jan 2017 03-09 UTC
Post-trough period: 23 Jan 2017 21 UTC - 24 Jan 2017 04 UTC

Station totals come from the Synoptic Data API (set the SYNOPTIC_TOKEN
environment variable to your API token). Only stations marked USE in
data/SWIVT_precip_QC_summary.csv are plotted, thinned so no two are
closer than THIN_KM (the wetter station of a close pair is kept).

Radar accumulations are not computed here; they are loaded from .npz files
(arrays 'accum', 'grid_lon', 'grid_lat') in data/, one per period. They
hold KMTX lowest-tilt (0.5 deg) reflectivity converted to precipitation
rate with Z = 75*S^2 and accumulated over each period.

Output: Fig/Fig_03.png
"""

import os
import glob
import datetime
from datetime import timedelta
import json
import urllib.request as req
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from metpy.units import units
import metpy.calc as mpcalc
from scipy.ndimage import gaussian_filter
from netCDF4 import Dataset
import wrf
import warnings
warnings.filterwarnings('ignore')

# ── Constants ────────────────────────────────────────────────────────────────
g = 9.80665  # m s⁻²

# ── Paths ────────────────────────────────────────────────────────────────────
# ERA5 pressure-level (iso) and surface (sfc) files, in YYYYMM/ subdirectories
base_path_iso = 'PATH/TO/DATA/era5/iso/'
base_path_sfc = 'PATH/TO/DATA/era5/sfc/'

# CNTRL wrfout files (one d03 file is read, only for the map projection)
WRF_path = 'PATH/TO/DATA/CNTRL/'
domain   = 3

# 30 m USGS DEM (same file as Figure 1)
TERRAIN_FILE = 'PATH/TO/DATA/nutahterrain_USGS30m.nc'

# Radar accumulation .npz files (shipped with this repository)
script_dir = os.path.dirname(os.path.abspath(__file__))
RADAR_DIR  = os.path.join(script_dir, 'data')

# Manual station QC calls (shipped with this repository)
qc_csv_path = os.path.join(script_dir, 'data', 'SWIVT_precip_QC_summary.csv')

# Minimum spacing (km) between plotted stations
THIN_KM = 3.0

# Figures are written to Fig/ next to this script
fig_dir = os.path.join(script_dir, 'Fig')
os.makedirs(fig_dir, exist_ok=True)


# ── Period definitions ───────────────────────────────────────────────────────
def hourly_range(start, end):
    """Inclusive list of hourly datetimes from start to end."""
    n_hours = int((end - start).total_seconds() // 3600) + 1
    return [start + timedelta(hours=h) for h in range(n_hours)]


# (name, start, end) — naive UTC datetimes
PERIODS = [
    ('Pre-trough period',  datetime.datetime(2017, 1, 23, 3),  datetime.datetime(2017, 1, 23, 9)),
    ('Post-trough period', datetime.datetime(2017, 1, 23, 21), datetime.datetime(2017, 1, 24, 4)),
]
# Column headers centered above each period's top (ERA5) panel
PERIOD_TITLES = [
    'Pre-trough period\n(0300\u20130900 UTC 23 Jan 2017)',
    'Post-trough period\n(2100 UTC 23 Jan\u20130400 UTC 24 Jan 2017)',
]
era5_panel_labels  = ['(a)', '(c)']
radar_panel_labels = ['(b)', '(d)']

props = dict(boxstyle='round', facecolor='white', alpha=0.8)

##################################################
################# ERA5 (top row) ################
##################################################
# ── Map domain and projection ────────────────────────────────────────────────
# Chosen to roughly match the WRF d01 extent (Figure 5)
left_longitude  = -123.41
right_longitude = -103.12
bottom_latitude =  34.45
top_latitude    =  46.19

central_lon = 0.5 * (left_longitude + right_longitude)
central_lat = 0.5 * (bottom_latitude + top_latitude)

datacrs = ccrs.PlateCarree()
mapcrs  = ccrs.LambertConformal(
    central_longitude=central_lon,
    central_latitude=central_lat,
    standard_parallels=(30, 60),
    cutoff=0,
)

# Subsets for data loading
lat_slice = slice(55, 25)   # ERA5 lat is descending (N→S)
lon_slice = slice(-128, -98)
lev_slice = slice(200, 1000)

# Inner map extent outlined in white on (a)/(c) and used for (b)/(d)
box_lon_min, box_lon_max = -112.890, -111.400
box_lat_min, box_lat_max = 40.250, 41.000

# ── IVT color scheme ─────────────────────────────────────────────────────────
# Yellow (#ebf15e) sits in the 200-250 slot so the yellow→orange break aligns
# with the AR-threshold contour at 250 kg/m/s.
def ivt_fill_colors():
    return ['#3488c4', '#4ea8bc', '#68bca8', '#b6ec8c',
            '#ebf15e', '#dfae31', '#d06932', '#be2b32',
            '#950002', '#750546']

clevs_ivt = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450]

# 700-hPa temperature contour interval (°C)
T_INTERVAL = 2
# Minimum spacing between labels on the same temperature contour (axes fraction)
T_LABEL_MIN_DIST = 0.3


# ── Contour label thinning ───────────────────────────────────────────────────
def clabel_thinned(ax, cs, min_dist, **kwargs):
    """Label every level in `cs`, but drop labels closer than `min_dist`
    (axes fraction) to an already-kept label on the same level. Candidate
    positions come from a non-inline clabel pass; the kept ones are then
    redrawn inline so dropped labels leave no gaps in the lines."""
    texts = ax.clabel(cs, inline=False, **kwargs)
    data_to_axes = ax.transData + ax.transAxes.inverted()
    kept_by_level, kept_xy = {}, []
    for t in texts:
        xy = t.get_position()
        ax_xy = np.asarray(data_to_axes.transform(xy))
        prev = kept_by_level.setdefault(t.get_text(), [])
        if all(np.hypot(*(ax_xy - p)) >= min_dist for p in prev):
            prev.append(ax_xy)
            kept_xy.append(xy)
        t.remove()
    for attr in ('labelTexts', 'labelCValues', 'labelXYs'):
        if hasattr(cs, attr):
            setattr(cs, attr, [])
    if not kept_xy:
        return []
    return ax.clabel(cs, manual=kept_xy, inline=True, **kwargs)


def load_era5_for_time(dt):
    """Load ERA5 iso + sfc files and return processed fields for one time step."""
    YYYY = dt.year
    mm   = dt.month
    DD   = dt.day

    iso_path = base_path_iso + f'{YYYY}{mm:02d}/'
    sfc_path = base_path_sfc + f'{YYYY}{mm:02d}/'
    tag      = f'{YYYY}{mm:02d}{DD:02d}'

    # Open iso pressure-level variables
    ds_z = xr.open_dataset(glob.glob(iso_path + f'*_z.ll025sc.{tag}00_{tag}23.WE.nc')[0])
    ds_u = xr.open_dataset(glob.glob(iso_path + f'*_u.ll025uv.{tag}00_{tag}23.WE.nc')[0])
    ds_v = xr.open_dataset(glob.glob(iso_path + f'*_v.ll025uv.{tag}00_{tag}23.WE.nc')[0])
    ds_q = xr.open_dataset(glob.glob(iso_path + f'*_q.ll025sc.{tag}00_{tag}23.WE.nc')[0])
    ds_t = xr.open_dataset(glob.glob(iso_path + f'*_t.ll025sc.{tag}00_{tag}23.WE.nc')[0])

    # Open surface variables
    ds_sp  = xr.open_dataset(glob.glob(sfc_path + f'*_sp.ll025sc.{tag}00_{tag}23.WE.nc')[0])
    ds_2d  = xr.open_dataset(glob.glob(sfc_path + f'*_2d.ll025sc.{tag}00_{tag}23.WE.nc')[0])
    ds_10u = xr.open_dataset(glob.glob(sfc_path + f'*_10u.ll025sc.{tag}00_{tag}23.WE.nc')[0])
    ds_10v = xr.open_dataset(glob.glob(sfc_path + f'*_10v.ll025sc.{tag}00_{tag}23.WE.nc')[0])

    # Normalize sfc datasets: rename valid_time→time and drop expver if present
    sfc_datasets = []
    for ds in [ds_sp, ds_2d, ds_10u, ds_10v]:
        if 'valid_time' in ds.dims:
            ds = ds.rename({'valid_time': 'time'})
        if 'expver' in ds.coords:
            ds = ds.drop_vars(['expver', 'number'], errors='ignore')
        sfc_datasets.append(ds)

    iso = xr.merge([ds_z, ds_u, ds_v, ds_q, ds_t])
    sfc = xr.merge(sfc_datasets)

    # Fix longitudes if stored 0–360
    if iso.longitude.values.max() > 180:
        iso = iso.assign_coords(longitude=(((iso.longitude + 180) % 360) - 180)).sortby('longitude')
    if sfc.longitude.values.max() > 180:
        sfc = sfc.assign_coords(longitude=(((sfc.longitude + 180) % 360) - 180)).sortby('longitude')

    # Select the single time step and spatial subset
    t64  = np.datetime64(dt)
    iso  = iso.sel(time=t64, level=lev_slice, latitude=lat_slice, longitude=lon_slice)
    sfc  = sfc.sel(time=t64, latitude=lat_slice, longitude=lon_slice)

    # ── IVT calculation ──────────────────────────────────────────────────────
    # Mask pressure-level moisture flux where level is below surface
    sp_hpa = sfc['sp'] * 0.01  # Pa → hPa

    uxq = iso['u'] * iso['q']
    vxq = iso['v'] * iso['q']
    uxq = uxq.where(sp_hpa > iso['level'], other=0.0)
    vxq = vxq.where(sp_hpa > iso['level'], other=0.0)

    # Vertically integrate (hPa → Pa factor of 100)
    uivt = -uxq.integrate('level') * 100.0 / g
    vivt = -vxq.integrate('level') * 100.0 / g

    # Surface layer: between actual surface and lowest pressure level above ground
    sfcq_raw = mpcalc.specific_humidity_from_dewpoint(
        sfc['sp'].values * units.Pa,
        sfc['d2m'].values * units.kelvin,
    )
    sfcq = xr.DataArray(sfcq_raw.magnitude, dims=sfc['d2m'].dims,
                        coords=sfc['d2m'].coords)
    sfcuxq = sfc['u10'] * sfcq
    sfcvxq = sfc['v10'] * sfcq

    # Find lowest pressure level above ground at each grid point
    lowestp = xr.full_like(sp_hpa, fill_value=iso['level'].values[0])
    for lev in iso['level'].values:
        lowestp = lowestp.where(sp_hpa <= lev, other=lev)

    lowestp_uxq = uxq.where(iso['level'] == lowestp).max(dim='level')
    lowestp_vxq = vxq.where(iso['level'] == lowestp).max(dim='level')

    sfcl_uivt = 0.5 * (sfcuxq + lowestp_uxq) * (sfc['sp'] - lowestp * 100.0) / g
    sfcl_vivt = 0.5 * (sfcvxq + lowestp_vxq) * (sfc['sp'] - lowestp * 100.0) / g

    # Sum column and surface-layer vector components before taking the magnitude
    ivt = np.sqrt((uivt + sfcl_uivt)**2 + (vivt + sfcl_vivt)**2)

    # ── 500-hPa geopotential height ──────────────────────────────────────────
    hght_500 = iso['z'].sel(level=500).values / g

    # ── 700-hPa winds (knots) and temperature (°C) ───────────────────────────
    u_700 = iso['u'].sel(level=700).values * 1.94384
    v_700 = iso['v'].sel(level=700).values * 1.94384
    t_700 = iso['t'].sel(level=700).values - 273.15

    lons, lats = np.meshgrid(iso['longitude'].values, iso['latitude'].values)

    return ivt.values, hght_500, u_700, v_700, t_700, lons, lats


def load_era5_period_mean(times):
    """Load ERA5 fields for each time in `times` and return the time mean of each field."""
    ivt_list, hght_list, u_list, v_list, t_list = [], [], [], [], []
    lons = lats = None
    for dt in times:
        print(f'  loading {dt.strftime("%Y-%m-%d %H%M UTC")} …')
        ivt, hght_500, u_700, v_700, t_700, lons, lats = load_era5_for_time(dt)
        ivt_list.append(ivt)
        hght_list.append(hght_500)
        u_list.append(u_700)
        v_list.append(v_700)
        t_list.append(t_700)

    ivt_mean      = np.mean(ivt_list, axis=0)
    hght_500_mean = gaussian_filter(np.mean(hght_list, axis=0), sigma=2.0)
    u_700_mean    = gaussian_filter(np.mean(u_list, axis=0), sigma=2.0)
    v_700_mean    = gaussian_filter(np.mean(v_list, axis=0), sigma=2.0)
    t_700_mean    = gaussian_filter(np.mean(t_list, axis=0), sigma=2.0)

    return ivt_mean, hght_500_mean, u_700_mean, v_700_mean, t_700_mean, lons, lats


def plot_era5_panel(ax, period_name, times, panel_label):
    """Draw one time-mean ERA5 IVT panel; returns the IVT contourf."""
    ivt, hght_500, u_700, v_700, t_700, lons, lats = load_era5_period_mean(times)

    ax.set_extent([left_longitude, right_longitude,
                   bottom_latitude, top_latitude], crs=datacrs)

    # ── Geopolitical boundaries
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.6, zorder=100)
    ax.add_feature(cfeature.STATES.with_scale('50m'),    linewidth=0.3, zorder=100)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'),   linewidth=0.4, zorder=100)

    # ── IVT filled contours
    cf = ax.contourf(
        lons, lats, ivt,
        clevs_ivt, colors=ivt_fill_colors(), extend='max',
        transform=datacrs, transform_first=True,
    )

    # ── 500-hPa geopotential height contours
    clevs_500 = np.arange(0, 8000, 60)
    cs500 = ax.contour(
        lons, lats, hght_500,
        clevs_500, colors='black', linewidths=0.8,
        transform=datacrs, transform_first=True,
    )
    labels500 = ax.clabel(cs500, fmt='%d', fontsize=10, inline=True,
                           inline_spacing=2)
    for label in labels500:
        label.set_bbox(dict(boxstyle='round,pad=0.1', facecolor='white',
                             edgecolor='none', alpha=0.7))
        label.set_zorder(300)

    # ── 700-hPa temperature contours (red): dashed ≤ 0°C, solid > 0°C
    clevs_700_t = np.arange(-48, 48, T_INTERVAL)
    clevs_cold  = clevs_700_t[clevs_700_t <= 0]
    clevs_warm  = clevs_700_t[clevs_700_t >  0]
    cs_t_cold = ax.contour(
        lons, lats, t_700, clevs_cold,
        colors='red', linewidths=0.6, linestyles='dashed',
        transform=datacrs, transform_first=True,
    )
    cs_t_warm = ax.contour(
        lons, lats, t_700, clevs_warm,
        colors='red', linewidths=0.6, linestyles='solid',
        transform=datacrs, transform_first=True,
    )
    labels_t = []
    for cs_t in (cs_t_cold, cs_t_warm):
        labels_t += clabel_thinned(ax, cs_t, T_LABEL_MIN_DIST, fmt='%d',
                                   fontsize=10, inline_spacing=2)
    for label in labels_t:
        label.set_bbox(dict(boxstyle='round,pad=0.1', facecolor='white',
                             edgecolor='none', alpha=0.7))
        label.set_zorder(300)

    # ── 700-hPa wind barbs
    ax.barbs(
        lons, lats, u_700, v_700,
        transform=datacrs, length=4.0,
        linewidth=0.4, zorder=55,
        color='black', alpha=0.9,
        regrid_shape=24,   # barb thinning; higher is more barbs
    )

    # ── White box outlining the inner map extent
    ax.add_patch(mpatches.Rectangle(
        (box_lon_min, box_lat_min),
        box_lon_max - box_lon_min,
        box_lat_max - box_lat_min,
        transform=datacrs, fill=False,
        edgecolor='white', linewidth=1.6, zorder=54,
    ))

    ax.text(0.02, 0.98, f'{panel_label} Synoptic composite',
            transform=ax.transAxes, bbox=props,
            fontsize=9, fontweight='bold',
            va='top', zorder=400)
    return cf


##################################################
################# Radar (bottom row) ############
##################################################
# KMTX 0.5 deg Z-S accumulations (Z = 75*S^2) on the WRF Lambert projection,
# cropped to the inner box outlined in white on the ERA5 panels, with 30 m
# USGS DEM terrain.

# -- KSLC location -----------------------------------------------------------
kslc_lon, kslc_lat = -111.9779, 40.7884


def load_cached_accum(period_name, start, end):
    """Load the radar accumulation array (mm) and its lat/lon grid for a period."""
    p = os.path.join(
        RADAR_DIR,
        f'KMTX_Radar_QPE_ZS_{start.strftime("%Y%m%d%H%M")}_{end.strftime("%Y%m%d%H%M")}.npz')
    if not os.path.exists(p):
        raise FileNotFoundError(f'{period_name}: no radar QPE array at {p}')
    c = np.load(p)
    accum, glon, glat = c['accum'], c['grid_lon'], c['grid_lat']
    print(f'{period_name}: loaded {p}')
    print(f'  accum max {accum.max():.2f} mm, mean {accum.mean():.2f} mm, grid {accum.shape}')
    return glon, glat, accum


# -- WRF projection (used only for the map projection) ----------------------
wrf_files = sorted(glob.glob(WRF_path + f'wrfout_d0{domain}_*'))
if not wrf_files:
    raise FileNotFoundError(f'No wrfout_d0{domain} files in {WRF_path}')

_ds_proj  = Dataset(wrf_files[0])
cart_proj = wrf.get_cartopy(var=None, wrfin=_ds_proj)
_ds_proj.close()

# -- Terrain: 30 m USGS DEM
_ds_terr = xr.open_dataset(TERRAIN_FILE, decode_times=False)
_ds_terr = _ds_terr.sel(lat=slice(41.4, 40.2), lon=slice(-113.2, -111.2))
terr_elev = gaussian_filter(_ds_terr['elevation'].values, sigma=4)
terr_lons = _ds_terr['lon'].values
terr_lats = _ds_terr['lat'].values
_ds_terr.close()

# -- Map extent (same box as the white outline on the ERA5 panels) ----------
radar_extent = [box_lon_min, box_lon_max, box_lat_min, box_lat_max]
TERR_LEVELS  = np.arange(500, 4001, 500)

# -- Precip accumulation colormap
PRECIP_LEVELS = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30]
PRECIP_CMAP   = mpl.colormaps.get_cmap('Spectral_r').copy()
PRECIP_CMAP.set_under('white')  # accumulations below the lowest level render white
PRECIP_NORM   = mpl.colors.BoundaryNorm(PRECIP_LEVELS, PRECIP_CMAP.N, extend='max')


##################################################
################# Station observations ##########
##################################################
# Synoptic API period precipitation totals (synopticlabs QC on), restricted to
# the stations marked USE in the manual per-station QC summary (as in Figure 7).
# https://docs.synopticdata.com/services/
API_ROOT  = "https://api.synopticdata.com/v2/"
API_TOKEN = os.environ.get('SYNOPTIC_TOKEN', '')
if not API_TOKEN:
    raise RuntimeError('Set the SYNOPTIC_TOKEN environment variable to your Synoptic API token '
                       '(e.g. setenv SYNOPTIC_TOKEN <token>)')

# Same box as the radar panels: lon_min, lat_min, lon_max, lat_max
bbox_string = f'{box_lon_min},{box_lat_min},{box_lon_max},{box_lat_max}'

qc_df   = pd.read_csv(qc_csv_path)
use_ids = set(qc_df.loc[qc_df['USE'] == 1, 'STID'])
print(f'Loaded QC summary from {qc_csv_path}: {len(use_ids)} USE stations')


def get_synoptic_precip(start, end):
    """Return (stn_precips, stn_lats, stn_lons, stn_ids) of period totals (mm)
    inside the radar box, sorted by amount ascending."""
    api_url = os.path.join(API_ROOT, 'stations/precip')
    api_url += ('?bbox={}&start={}&end={}&pmode=totals'
                '&qc=on&qc_remove_data=on&qc_flags=on&qc_checks=synopticlabs'
                '&token={}').format(bbox_string, start.strftime('%Y%m%d%H%M'),
                                    end.strftime('%Y%m%d%H%M'), API_TOKEN)

    use_data = json.loads(req.urlopen(api_url).read())

    stn_precips, stn_lats, stn_lons, stn_ids = [], [], [], []
    for stn_data in use_data['STATION']:
        total = stn_data['OBSERVATIONS']['precipitation'][0]['total']
        if total is None:
            continue
        stn_precips.append(total)
        stn_lats.append(float(stn_data['LATITUDE']))
        stn_lons.append(float(stn_data['LONGITUDE']))
        stn_ids.append(stn_data.get('STID', ''))

    stn_precips = np.array(stn_precips)
    stn_lats    = np.array(stn_lats)
    stn_lons    = np.array(stn_lons)
    stn_ids     = np.array(stn_ids)

    # Keep stations inside the map (ax.text markers are not clipped to the axes)
    mask = ((stn_lons >= box_lon_min) & (stn_lons <= box_lon_max) &
            (stn_lats >= box_lat_min) & (stn_lats <= box_lat_max))

    arg_sort = np.argsort(stn_precips[mask])
    return (stn_precips[mask][arg_sort], stn_lats[mask][arg_sort],
            stn_lons[mask][arg_sort], stn_ids[mask][arg_sort])


def thin_stations(period_obs, keep_ids, min_km):
    """Greedy thinning of the keep_ids stations so no two kept stations are
    within min_km of each other. Stations are visited in order of decreasing
    mean total over the periods they report in, so the wetter station of a
    close pair is the one kept. The same set is used for every period so both
    panels show the same stations. Returns the set of kept STIDs."""
    lat_of, lon_of, totals = {}, {}, {}
    for stn_precips, stn_lats, stn_lons, stn_ids in period_obs:
        for val, lat, lon, sid in zip(stn_precips, stn_lats, stn_lons, stn_ids):
            if sid not in keep_ids:
                continue
            lat_of[sid], lon_of[sid] = lat, lon
            totals.setdefault(sid, []).append(val)

    order = sorted(totals, key=lambda sid: np.mean(totals[sid]), reverse=True)
    # Always keep Collins (CLN), which is the highlighted reference station
    if 'CLN' in order:
        order.remove('CLN')
        order.insert(0, 'CLN')
    kept  = []
    for sid in order:
        # Equirectangular distance; plenty accurate over a ~100 km map
        too_close = any(
            6371.0 * np.hypot(np.radians(lon_of[sid] - lon_of[k]) * np.cos(np.radians(lat_of[sid])),
                              np.radians(lat_of[sid] - lat_of[k])) < min_km
            for k in kept)
        if not too_close:
            kept.append(sid)
    print(f'Thinned {len(order)} stations to {len(kept)} with {min_km:g} km minimum spacing')
    return set(kept)


def plot_station_obs(ax, obs, keep_ids):
    """Overlay station precipitation totals (obs from get_synoptic_precip) as
    numbers in boxes filled with the radar precip colormap (white below the
    lowest level), keeping only keep_ids."""
    stn_precips, stn_lats, stn_lons, stn_ids = obs
    mask = np.isin(stn_ids, list(keep_ids))
    print(f'  {mask.sum()} stations plotted')
    for val, lat, lon, sid in zip(stn_precips[mask], stn_lats[mask], stn_lons[mask], stn_ids[mask]):
        # Collins (CLN) gets a thicker outline
        lw = 1.5 if sid == 'CLN' else 0.4
        ax.text(lon, lat, s=round(val, 1),
                size=5, transform=datacrs, zorder=150,
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', ec='k', lw=lw,
                          fc=PRECIP_CMAP(PRECIP_NORM(val))))


def plot_radar_panel(ax, period_name, start, end, panel_label):
    """Draw one KMTX radar accumulation panel (station obs are added after
    thinning); returns the precip pcolormesh."""
    glon, glat, accum = load_cached_accum(period_name, start, end)

    ax.set_extent(radar_extent, crs=datacrs)

    # -- Map features
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.5,  zorder=100)
    ax.add_feature(cfeature.STATES.with_scale('50m'),    linewidth=0.25, zorder=100)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'),   linewidth=0.25, zorder=100)
    ax.set_facecolor('gainsboro')

    # -- Precipitation accumulation fill
    cf_p = ax.pcolormesh(glon, glat, accum,
                         cmap=PRECIP_CMAP, norm=PRECIP_NORM, shading='auto',
                         transform=datacrs, zorder=2)

    # -- Terrain contours (30 m USGS DEM)
    ax.contour(terr_lons, terr_lats, terr_elev, levels=TERR_LEVELS,
               colors='black', linewidths=1.0,
               transform=datacrs, zorder=21)

    # -- KSLC marker (Alta/CLN is marked by its thick-outlined station box)
    ax.scatter(kslc_lon, kslc_lat, zorder=200, color='white', s=120,
               edgecolor='black', linewidth=0.7, marker='v', transform=datacrs)

    ax.text(0.02, 0.98, f'{panel_label} Accumulated precipitation',
            transform=ax.transAxes, bbox=props,
            fontsize=9, fontweight='bold',
            va='top', ha='left', zorder=400)
    return cf_p


##################################################
################# Figure ########################
##################################################
plt.rcParams.update({'font.size': 9})

# Axes are placed explicitly after plotting (see "Panel layout" below) so all
# four maps have the same width.
fig = plt.figure(figsize=(10, 8.5), facecolor='white')
gs  = fig.add_gridspec(2, 2)

era5_axes  = [fig.add_subplot(gs[0, j], projection=mapcrs)  for j in range(2)]
radar_axes = [fig.add_subplot(gs[1, j], projection=cart_proj) for j in range(2)]

period_obs = []
for j, (period_name, start, end) in enumerate(PERIODS):
    print(f'\n===== {period_name}: {start} -> {end} =====')
    cf_ivt = plot_era5_panel(era5_axes[j], period_name, hourly_range(start, end),
                             era5_panel_labels[j])
    cf_radar = plot_radar_panel(radar_axes[j], period_name, start, end,
                                radar_panel_labels[j])
    period_obs.append(get_synoptic_precip(start, end))

# ── Panel layout: all four maps the same width ───────────────────────────────
# Each map's height follows from its own projected aspect ratio (set by
# set_extent), and the figure height is set so everything fits exactly.
FIG_W     = 10.0   # figure width (in)
MARGIN_L  = 0.1    # left margin (in)
MARGIN_R  = 1.4    # right margin, room for the colorbars (in)
MARGIN_TB = 0.1    # top / bottom margin (in)
H_GAP     = 0.12   # gap between columns (in)
V_GAP     = 0.12   # gap between rows (in)


def map_aspect(ax):
    """Height / width of the map in its own projection coordinates."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(y1 - y0) / abs(x1 - x0)


panel_w = (FIG_W - MARGIN_L - MARGIN_R - H_GAP) / 2
h_top   = panel_w * map_aspect(era5_axes[0])
h_bot   = panel_w * map_aspect(radar_axes[0])
FIG_H   = MARGIN_TB + h_bot + V_GAP + h_top + MARGIN_TB
fig.set_size_inches(FIG_W, FIG_H)

for j in range(2):
    x = MARGIN_L + j * (panel_w + H_GAP)
    era5_axes[j].set_position([x / FIG_W, (MARGIN_TB + h_bot + V_GAP) / FIG_H,
                               panel_w / FIG_W, h_top / FIG_H])
    radar_axes[j].set_position([x / FIG_W, MARGIN_TB / FIG_H,
                                panel_w / FIG_W, h_bot / FIG_H])
print(f'Panel width {panel_w:.2f} in; top row {h_top:.2f} in, bottom row {h_bot:.2f} in tall; '
      f'figure {FIG_W:.1f} x {FIG_H:.2f} in')

# ── Period headers above the top row ─────────────────────────────────────────
for ax, title in zip(era5_axes, PERIOD_TITLES):
    ax.text(0.5, 1.02, title, transform=ax.transAxes,
            ha='center', va='bottom', fontsize=11, color='black',
            fontweight='bold',
            clip_on=False)

# ── Colorbars to the right of each row ───────────────────────────────────────
# Draw first so cartopy's fixed aspect has settled the final axes positions.
fig.canvas.draw()


def add_row_colorbar(row_axes, cf, label, ticks, extend, drawedges=False):
    pos_r = row_axes[-1].get_position()
    pos_l = row_axes[0].get_position()
    y0 = min(pos_l.y0, pos_r.y0)
    y1 = max(pos_l.y1, pos_r.y1)
    cax = fig.add_axes([pos_r.x1 + 0.015, y0, 0.018, y1 - y0])
    cb = fig.colorbar(cf, cax=cax, orientation='vertical', ticks=ticks, extend=extend,
                      drawedges=drawedges)
    cb.set_label(label, fontsize=11)
    cb.ax.tick_params(labelsize=9)
    return cb


add_row_colorbar(era5_axes, cf_ivt,
                 'Integrated Vapor Transport (kg m$^{-1}$ s$^{-1}$)', clevs_ivt, 'max',
                 drawedges=True)
add_row_colorbar(radar_axes, cf_radar,
                 'Radar-estimated\nAccumulated Precipitation (mm)', PRECIP_LEVELS, 'max',
                 drawedges=True)

# ── Station observations and save ────────────────────────────────────────────
# USE stations thinned to at least THIN_KM apart to declutter
keep_ids = thin_stations(period_obs, use_ids, THIN_KM)
for ax, obs in zip(radar_axes, period_obs):
    plot_station_obs(ax, obs, keep_ids)

save_path = os.path.join(fig_dir, 'Fig_03.png')
fig.savefig(save_path, dpi=300, bbox_inches='tight')
print(f'Figure saved to {save_path}')
plt.close()
