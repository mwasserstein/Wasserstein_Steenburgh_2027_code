#!/usr/bin/env python3
"""
Figure 5: WRF (CNTRL) synoptic overview
=======================================
Plots time-mean WRF d01 IVT (filled), 500-hPa geopotential height (black),
700-hPa temperature (red), and 700-hPa wind barbs for Period 1
(23 Jan 2017 0300-0900 UTC) and Period 2 (23 Jan 2017 2100 UTC -
24 Jan 2017 0400 UTC) as a two-panel figure, with all WRF fields
time-averaged over each period. WRF counterpart of Figure 3.

Output: Fig/Fig_05.png
"""

import os
import glob
import warnings
import datetime
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
from netCDF4 import Dataset
from wrf import getvar, to_np, latlon_coords, interplevel

warnings.filterwarnings('ignore')

# ── Constants ─────────────────────────────────────────────────────────────────
g = 9.80665  # m s⁻²

# ── Period definitions (hourly WRF times to average over each period) ────────
def hourly_range(start, end):
    """Inclusive list of hourly datetimes from start to end."""
    n_hours = int((end - start).total_seconds() // 3600) + 1
    return [start + datetime.timedelta(hours=h) for h in range(n_hours)]


period1_times = hourly_range(
    datetime.datetime(2017, 1, 23, 3),
    datetime.datetime(2017, 1, 23, 9),
)
period2_times = hourly_range(
    datetime.datetime(2017, 1, 23, 21),
    datetime.datetime(2017, 1, 24, 4),
)

periods = [
    ('Pre-trough period', period1_times),
    ('Post-trough period', period2_times),
]
panel_labels = ['(a)', '(b)']
# Column headers centered above each period's panel
PERIOD_TITLES = [
    'Pre-trough period\n(0300\u20130900 UTC 23 Jan 2017)',
    'Post-trough period\n(2100 UTC 23 Jan\u20130400 UTC 24 Jan 2017)',
]
period_time_labels = [
    '23 Jan 2017 0300-0900 UTC',
    '23 Jan 2017 2100 UTC - 24 Jan 2017 0400 UTC',
]

# ── Paths ─────────────────────────────────────────────────────────────────────
# Directory containing the CNTRL simulation's wrfout files
wrf_run_path = 'PATH/TO/DATA/CNTRL/'
domain       = 1   # outermost domain (d01)

# Figures are written to Fig/ next to this script
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')

# ── Find WRF files ─────────────────────────────────────────────────────────────
all_files = sorted(glob.glob(wrf_run_path + f'wrfout_d0{domain}_*'))
if not all_files:
    raise FileNotFoundError(f'No wrfout_d0{domain} files found in {wrf_run_path}')
print(f'Found {len(all_files)} domain-{domain} files')

def fname_to_dt(filepath):
    fname     = os.path.basename(filepath)
    time_part = fname.split(f'wrfout_d0{domain}_')[1]
    return datetime.datetime.strptime(time_part[:19], '%Y-%m-%d_%H:%M:%S')

file_dts = [fname_to_dt(f) for f in all_files]

def find_nearest_file(target_dt):
    idx = min(range(len(file_dts)),
              key=lambda i: abs((file_dts[i] - target_dt).total_seconds()))
    return all_files[idx], file_dts[idx]

# ── Map projection ────────────────────────────────────────────────────────────
datacrs = ccrs.PlateCarree()
mapcrs  = ccrs.LambertConformal(
    central_longitude=-111.5,
    central_latitude=41.0,
    standard_parallels=(30, 60),
)

# ── Domain extent: inscribed rectangle ────────────────────────────────────────
# Nested WRF domains are LCC grids, so their footprint in lat/lon is curved,
# not a rectangle. Using the corner-to-corner box would show blank area past
# the real domain edge, so instead use the "inscribed" rectangle: the
# tightest lon/lat box that is still fully covered by data at every row/
# column, trimmed slightly (0.05-0.2°) on each side for margin.
def inscribed_extent(fpath):
    ds = Dataset(fpath)
    z  = getvar(ds, 'z', timeidx=0)
    lats, lons = to_np(latlon_coords(z)[0]), to_np(latlon_coords(z)[1])
    ds.close()
    west  = lons.min(axis=1).max() + 0.2
    east  = lons.max(axis=1).min() - 0.05
    south = lats.min(axis=0).max() + 0.05
    north = lats.max(axis=0).min() - 0.1
    return [west, east, south, north]

left_longitude, right_longitude, bottom_latitude, top_latitude = inscribed_extent(all_files[0])

_ds0_meta  = Dataset(all_files[0])
_lats = _ds0_meta.variables['XLAT'][0]
_lons = _ds0_meta.variables['XLONG'][0]
_ds0_meta.close()

# ── IVT color scheme (same as Figure 3) ───────────────────────────────────────
def ivt_fill_colors():
    return ['#3488c4', '#4ea8bc', '#68bca8', '#b6ec8c',
            '#ebf15e', '#dfae31', '#d06932', '#be2b32',
            '#950002', '#750546']

clevs_ivt = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450]

# Alta, UT location
alta_lon, alta_lat = -111.6383, 40.5763

# Smoothing of the synoptic fields (500-hPa hght, 700-hPa wind/temp): Gaussian
# length scale (km), converted to grid points using the d01 grid spacing
# (~50 km matches ERA5 sigma=2 at 0.25°). Raise for smoother contours.
SMOOTH_KM = 50.0
with Dataset(all_files[0]) as _ds:
    dx_km = _ds.DX / 1000.0
smooth_sigma = SMOOTH_KM / dx_km
print(f'd0{domain} DX = {dx_km:.1f} km → smoothing sigma = {smooth_sigma:.1f} grid points')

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


# ── Data loading / processing helper ─────────────────────────────────────────
def nan_gaussian_filter(field, sigma):
    """Gaussian filter that ignores NaNs (e.g. 700 hPa below ground) instead of
    spreading them; points that were NaN stay NaN."""
    valid = np.isfinite(field)
    num = gaussian_filter(np.where(valid, field, 0.0), sigma=sigma)
    den = gaussian_filter(valid.astype(float), sigma=sigma)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[~valid] = np.nan
    return out


def load_wrf_for_time(fpath):
    """Load one wrfout file and return IVT, 500-hPa hght, 700-hPa u/v/temp."""
    ds = Dataset(fpath)

    qvapor  = getvar(ds, 'QVAPOR',  timeidx=0).values          # mixing ratio, kg/kg (nz,ny,nx)
    qvapor  = qvapor / (1.0 + qvapor)                           # -> specific humidity, kg/kg
    ua      = getvar(ds, 'ua',      timeidx=0).values          # m/s, earth-relative
    va      = getvar(ds, 'va',      timeidx=0).values          # m/s, earth-relative
    z       = getvar(ds, 'z',       timeidx=0).values          # m (geopotential height)
    tc      = getvar(ds, 'tc',      timeidx=0).values          # °C
    pres_hpa = getvar(ds, 'pressure', timeidx=0).values        # hPa
    pres_pa  = pres_hpa * 100.0                                 # Pa

    # ── IVT (trapezoidal column + surface-layer term) ────────────────────────
    uivt_col = -np.trapz(qvapor * ua, pres_pa, axis=0) / g
    vivt_col = -np.trapz(qvapor * va, pres_pa, axis=0) / g

    psfc = ds.variables['PSFC'][0]   # Pa
    u10  = ds.variables['U10'][0]    # m/s
    v10  = ds.variables['V10'][0]    # m/s
    q2   = ds.variables['Q2'][0]     # 2-m mixing ratio, kg/kg
    q2   = q2 / (1.0 + q2)           # -> specific humidity, kg/kg

    dp = psfc - pres_pa[0]
    uivt_sfc = 0.5 * (u10 * q2 + ua[0] * qvapor[0]) * dp / g
    vivt_sfc = 0.5 * (v10 * q2 + va[0] * qvapor[0]) * dp / g

    # Sum vector components before taking magnitude
    ivt = np.hypot(uivt_col + uivt_sfc, vivt_col + vivt_sfc)

    # ── 500-hPa geopotential height ──────────────────────────────────────────
    hght_500 = interplevel(z, pres_hpa, 500).values

    # ── 700-hPa winds (knots) ─────────────────────────────────────────────────
    u_700 = interplevel(ua, pres_hpa, 700).values * 1.94384
    v_700 = interplevel(va, pres_hpa, 700).values * 1.94384

    # ── 700-hPa temperature (°C) ─────────────────────────────────────────────
    t_700 = interplevel(tc, pres_hpa, 700).values

    ds.close()

    return (ivt.values if hasattr(ivt, 'values') else ivt,
            hght_500, u_700, v_700, t_700)


def load_wrf_period_mean(times):
    """Load WRF fields for each time in `times` and return the time mean of each field."""
    ivt_list, hght_list, u_list, v_list, t_list = [], [], [], [], []
    for dt in times:
        fpath, matched_dt = find_nearest_file(dt)
        print(f'  {dt.strftime("%Y-%m-%d %H%M UTC")} → {os.path.basename(fpath)} '
              f'(matched {matched_dt.strftime("%H%M UTC %d %b")})')
        ivt, hght_500, u_700, v_700, t_700 = load_wrf_for_time(fpath)
        ivt_list.append(ivt)
        hght_list.append(hght_500)
        t_list.append(t_700)
        u_list.append(u_700)
        v_list.append(v_700)

    ivt_mean      = np.mean(ivt_list, axis=0)
    # NaN-aware filter: 700 hPa is below ground over the highest terrain
    hght_500_mean = nan_gaussian_filter(np.nanmean(hght_list, axis=0), sigma=smooth_sigma)
    u_700_mean    = nan_gaussian_filter(np.nanmean(u_list, axis=0), sigma=smooth_sigma)
    v_700_mean    = nan_gaussian_filter(np.nanmean(v_list, axis=0), sigma=smooth_sigma)
    t_700_mean    = nan_gaussian_filter(np.nanmean(t_list, axis=0), sigma=smooth_sigma)

    return ivt_mean, hght_500_mean, u_700_mean, v_700_mean, t_700_mean


# ── Figure ───────────────────────────────────────────────────────────────────
plt.rcParams.update({'font.size': 9})

fig, axes = plt.subplots(
    1, 2,
    figsize=(9.5, 5),
    subplot_kw={'projection': mapcrs},
)

props   = dict(boxstyle='round', facecolor='white', alpha=0.8)
regrid  = 25   # barb thinning

for idx, ((period_name, times), ax) in enumerate(zip(periods, axes.flat)):
    print(f'Processing {period_name} ({period_time_labels[idx]}) …')
    ivt, hght_500, u_700, v_700, t_700 = load_wrf_period_mean(times)

    ax.set_extent([left_longitude, right_longitude,
                   bottom_latitude, top_latitude], crs=datacrs)

    # ── Geopolitical boundaries
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.6, zorder=100)
    ax.add_feature(cfeature.STATES.with_scale('50m'),    linewidth=0.3, zorder=100)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'),   linewidth=0.4, zorder=100)

    # ── IVT filled contours
    cf = ax.contourf(
        _lons, _lats, ivt,
        clevs_ivt, colors=ivt_fill_colors(), extend='max',
        transform=datacrs, transform_first=True,
    )

    # ── 500-hPa geopotential height contours
    clevs_500 = np.arange(0, 8000, 60)
    cs500 = ax.contour(
        _lons, _lats, hght_500,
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
        _lons, _lats, t_700, clevs_cold,
        colors='red', linewidths=0.6, linestyles='dashed',
        transform=datacrs, transform_first=True,
    )
    cs_t_warm = ax.contour(
        _lons, _lats, t_700, clevs_warm,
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
        _lons, _lats, u_700, v_700,
        transform=datacrs, length=4.0,
        linewidth=0.4, zorder=3,
        color='black', alpha=0.9,
        regrid_shape=regrid,
    )

    # ── Alta marker
    ax.scatter(
        alta_lon, alta_lat,
        zorder=200, color='white', s=60,
        edgecolor='black', linewidth=0.7,
        marker='*', transform=datacrs,
    )

    # ── Panel label
    ax.text(0.02, 0.98, f'{panel_labels[idx]} Synoptic composite',
            transform=ax.transAxes, bbox=props,
            fontsize=9, fontweight='bold',
            va='top', zorder=400)

    # ── Period header centered above the panel
    ax.text(0.5, 1.02, PERIOD_TITLES[idx], transform=ax.transAxes,
            ha='center', va='bottom', fontsize=11, color='black',
            fontweight='bold',
            clip_on=False)

# ── Shared colorbar ───────────────────────────────────────────────────────────
cbar_ax = fig.add_axes([0.15, 0.18, 0.70, 0.025])
cbar = fig.colorbar(cf, cax=cbar_ax, orientation='horizontal', extend='max')
cbar.set_label('Integrated Vapor Transport (kg m$^{-1}$ s$^{-1}$)', fontsize=12)
cbar.set_ticks(clevs_ivt)
cbar.ax.tick_params(labelsize=10)

plt.tight_layout(rect=[0, 0.1, 1, 1])

plt.subplots_adjust(wspace=0.02)

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(fig_dir, exist_ok=True)
save_path = os.path.join(fig_dir, 'Fig_05.png')
fig.savefig(save_path, dpi=300, bbox_inches='tight')
print(f'Figure saved to {save_path}')
plt.close()
