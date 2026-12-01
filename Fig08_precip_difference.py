"""
Figure 8: CNTRL vs NOUP precipitation
=====================================
  (a)        Hourly WRF accumulated precipitation at Alta Collins (CLN) in
             CNTRL and NOUP, with both periods shaded
  (b)-(d)    Period 1 (pre-trough) d03 accumulated precipitation in CNTRL,
             NOUP, and CNTRL - NOUP
  (e)-(g)    Same for Period 2 (post-trough); (e)/(f) also outline the
             Stansbury, Oquirrh, and Wasatch analysis boxes
Period 1: 23 Jan 2017 03 UTC - 23 Jan 2017 09 UTC
Period 2: 23 Jan 2017 21 UTC - 24 Jan 2017 04 UTC

Also prints, for each period, CLN and box-averaged precipitation in both
simulations.

Output: Fig/Fig_08.png
"""

import os
import glob
import warnings
import datetime
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
from netCDF4 import Dataset
import wrf
from wrf import getvar

warnings.filterwarnings('ignore')

# CLN station (Alta, UT) — for WRF time series only
TARGET_LAT = 40.5763
TARGET_LON = -111.6383

# ── Hardcoded period timestamps ────────────────────────────────────────────────
PERIOD1_START = datetime.datetime(2017, 1, 23,  3)
PERIOD1_END   = datetime.datetime(2017, 1, 23,  9)
PERIOD2_START = datetime.datetime(2017, 1, 23, 21)
PERIOD2_END   = datetime.datetime(2017, 1, 24,  4)

# ── Mountain-range boxes (d03 grid indices; same as Figure 2)
MOUNTAIN_BOXES = {
    'Stansburys': dict(we_s=123, we_e=189, sn_s=214, sn_e=376),
    'Oquirrhs':   dict(we_s=230, we_e=302, sn_s=200, sn_e=373),
    'Wasatch':    dict(we_s=380, we_e=460, sn_s=280, sn_e=370),
}

# ── Paths ──────────────────────────────────────────────────────────────────────
# Directories containing the wrfout files for each simulation
CNTRL_PATH = 'PATH/TO/DATA/CNTRL/'
NOUP_PATH  = 'PATH/TO/DATA/NOUP/'
domain     = 3

# Figures are written to Fig/ next to this script
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(fig_dir, exist_ok=True)

# ── File discovery ─────────────────────────────────────────────────────────────
def get_files_and_dts(run_path):
    files = sorted(glob.glob(run_path + f'wrfout_d0{domain}_*'))
    if not files:
        raise FileNotFoundError(f'No wrfout_d0{domain} files in {run_path}')
    def to_dt(f):
        return datetime.datetime.strptime(
            os.path.basename(f).split(f'wrfout_d0{domain}_')[1][:19], '%Y-%m-%d_%H:%M:%S')
    dts = [to_dt(f) for f in files]
    print(f'{run_path}: {len(files)} domain-{domain} files')
    return files, dts

files1, dts1 = get_files_and_dts(CNTRL_PATH)
files2, dts2 = get_files_and_dts(NOUP_PATH)

def nearest_file(files, dts, target_dt):
    idx = min(range(len(dts)), key=lambda i: abs((dts[i] - target_dt).total_seconds()))
    return files[idx], dts[idx]

# ── Terrain ────────────────────────────────────────────────────────────────────
def load_terrain(files):
    ds = Dataset(files[0])
    lats = ds.variables['XLAT'][0]
    lons = ds.variables['XLONG'][0]
    hgt  = ds.variables['HGT'][0]
    ds.close()
    return lats, lons, gaussian_filter(hgt, sigma=1)

lats1, lons1, terr1 = load_terrain(files1)
lats2, lons2, terr2 = load_terrain(files2)

# ── Projection ─────────────────────────────────────────────────────────────────
_ds_proj  = Dataset(files1[0])
cart_proj = wrf.get_cartopy(var=None, wrfin=_ds_proj)
geobounds = wrf.geo_bounds(wrfin=_ds_proj)
_ds_proj.close()

bottom_latitude = geobounds.bottom_left.lat
left_longitude  = geobounds.bottom_left.lon
top_latitude    = geobounds.top_right.lat
right_longitude = geobounds.top_right.lon
extent  = [left_longitude, right_longitude - 0.035, bottom_latitude, top_latitude]
datacrs = ccrs.PlateCarree()

# ── Contour levels ─────────────────────────────────────────────────────────────
P1_DIFF_LEVELS   = np.arange(-6, 7, 1)      # 13 levels → 12 bands; white at 5,6 (−1→0, 0→1)
P2_DIFF_LEVELS   = np.arange(-15, 15.2, 3)  # 11 levels → 10 bands; white at 4,5 (−3→0, 0→3)
terr_levels      = np.arange(500, 4001, 500)

# -- Precip accumulation colormap (same as Figures 3 and 7)
PRECIP_LEVELS = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30]
PRECIP_CMAP   = mpl.colormaps.get_cmap('Spectral_r').copy()
PRECIP_CMAP.set_under('white')  # accumulations below the lowest level render white
PRECIP_NORM   = mpl.colors.BoundaryNorm(PRECIP_LEVELS, PRECIP_CMAP.N, extend='max')

# ── Custom diff colormaps: bwr with white center bands ─────────────────────────
def make_diff_cmap(n_bands, white_indices):
    # Sample n_bands + 2 colors so the extend='both' triangles (< min, > max)
    # get their own dedicated colors instead of reusing the end band's color.
    all_colors  = plt.cm.bwr(np.linspace(0, 1, n_bands + 2))
    band_colors = all_colors[1:-1].copy()
    for i in white_indices:
        band_colors[i] = [1.0, 1.0, 1.0, 1.0]
    cmap = mcolors.ListedColormap(band_colors)
    cmap.set_under(all_colors[0])
    cmap.set_over(all_colors[-1])
    return cmap

cmap_diff_p1 = make_diff_cmap(12, [5, 6])   # −1→1 white
cmap_diff_p2 = make_diff_cmap(10, [4, 5])   # −3→3 white

# ── Data loading helpers ───────────────────────────────────────────────────────
def load_accum_precip(files, dts, start_dt, end_dt, label):
    f_s, ms = nearest_file(files, dts, start_dt)
    f_e, me = nearest_file(files, dts, end_dt)
    print(f'  {label}: {ms.strftime("%H%M %d %b")} → {me.strftime("%H%M %d %b")}')
    ds_s = Dataset(f_s); ds_e = Dataset(f_e)
    accum = getvar(ds_e, 'RAINNC', timeidx=0).values - getvar(ds_s, 'RAINNC', timeidx=0).values
    ds_s.close(); ds_e.close()
    return accum

def add_map_features(ax):
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.5,  zorder=100)
    ax.add_feature(cfeature.STATES.with_scale('50m'),    linewidth=0.25, zorder=100)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'),   linewidth=0.25, zorder=100)
    ax.set_extent(extent)

def add_terrain_contour(ax, lons, lats, terr, alpha=0.8):
    ax.contour(lons, lats, terr, terr_levels,
               colors='k', linewidths=0.5, alpha=alpha, transform=datacrs, zorder=21)

def add_cln_star(ax):
    ax.plot(TARGET_LON, TARGET_LAT, marker='*', markersize=14, color='k',
            markeredgecolor='white', markeredgewidth=0.8, transform=datacrs, zorder=110)

def draw_mountain_boxes(ax, xlong, xlat, color='black', lw=1.2, linestyle='--'):
    """Outline each MOUNTAIN_BOX along d03 grid points (same as Figure 2)."""
    for b in MOUNTAIN_BOXES.values():
        we = slice(b['we_s'], b['we_e'] + 1)
        sn = slice(b['sn_s'], b['sn_e'] + 1)
        lon_edge = np.concatenate([
            xlong[b['sn_s'], we], xlong[sn, b['we_e']],
            xlong[b['sn_e'], we][::-1], xlong[sn, b['we_s']][::-1],
        ])
        lat_edge = np.concatenate([
            xlat[b['sn_s'], we], xlat[sn, b['we_e']],
            xlat[b['sn_e'], we][::-1], xlat[sn, b['we_s']][::-1],
        ])
        ax.plot(lon_edge, lat_edge, transform=datacrs,
                color=color, lw=lw, linestyle=linestyle, zorder=110)

def _nearest_idx(times, target):
    return min(range(len(times)), key=lambda i: abs((times[i] - target).total_seconds()))

# ── Hourly WRF time series at CLN grid point ──────────────────────────────────
def extract_ts(files, dts, lats, lons):
    dist    = np.sqrt((lats - TARGET_LAT)**2 + (lons - TARGET_LON)**2)
    i_pt, j_pt = np.unravel_index(np.argmin(dist), dist.shape)
    files_ts = [(f, dt) for f, dt in zip(files, dts) if dt.minute == 0 and dt.second == 0]
    ts_times, ts_precip = [], []
    for f, dt in files_ts:
        ds = Dataset(f)
        ts_precip.append(getvar(ds, 'RAINNC', timeidx=0).values[i_pt, j_pt] +
                         getvar(ds, 'RAINC',  timeidx=0).values[i_pt, j_pt])
        ts_times.append(dt)
        ds.close()
    return ts_times, np.array(ts_precip)

print('Extracting hourly CLN time series ...')
ts_times1, ts_precip1 = extract_ts(files1, dts1, lats1, lons1)
ts_times2, ts_precip2 = extract_ts(files2, dts2, lats2, lons2)

# ── Precipitation accumulations ────────────────────────────────────────────────
print('Loading period 1 ...')
p1_r1   = load_accum_precip(files1, dts1, PERIOD1_START, PERIOD1_END, 'CNTRL')
p1_r2   = load_accum_precip(files2, dts2, PERIOD1_START, PERIOD1_END, 'NOUP')
p1_diff = p1_r1 - p1_r2

print('Loading period 2 ...')
p2_r1   = load_accum_precip(files1, dts1, PERIOD2_START, PERIOD2_END, 'CNTRL')
p2_r2   = load_accum_precip(files2, dts2, PERIOD2_START, PERIOD2_END, 'NOUP')
p2_diff = p2_r1 - p2_r2

# ── Period summary: CLN point precip + box-averaged precip ─────────────────────
def box_mean(data, bx):
    return np.nanmean(data[bx['sn_s']:bx['sn_e'], bx['we_s']:bx['we_e']])

summary = [
    ('Pre-trough period', PERIOD1_START, PERIOD1_END, p1_r1, p1_r2),
    ('Post-trough period', PERIOD2_START, PERIOD2_END, p2_r1, p2_r2),
]
for pname, t0, t1, accum1, accum2 in summary:
    print(f'\n{pname}: {t0.strftime("%H%M UTC %d %b")} → {t1.strftime("%H%M UTC %d %b %Y")}')
    print(f'{"":<22}{"CNTRL (mm)":>12}{"NOUP (mm)":>12}{"CNTRL−NOUP (mm)":>18}'
          f'{"CNTRL/NOUP":>13}{"% chg CNTRL→NOUP":>19}{"% chg NOUP→CNTRL":>19}')

    def print_row(label, v1, v2):
        ratio  = v1 / v2 if v2 != 0 else np.nan
        pct_cn = (v2 - v1) / v1 * 100 if v1 != 0 else np.nan
        pct_nc = (v1 - v2) / v2 * 100 if v2 != 0 else np.nan
        print(f'{label:<22}{v1:>12.2f}{v2:>12.2f}{v1 - v2:>18.2f}{ratio:>13.2f}'
              f'{pct_cn:>+18.1f}%{pct_nc:>+18.1f}%')

    cln1 = ts_precip1[_nearest_idx(ts_times1, t1)] - ts_precip1[_nearest_idx(ts_times1, t0)]
    cln2 = ts_precip2[_nearest_idx(ts_times2, t1)] - ts_precip2[_nearest_idx(ts_times2, t0)]
    print_row('Collins (CLN)', cln1, cln2)
    for name, bx in MOUNTAIN_BOXES.items():
        print_row(name + ' box avg', box_mean(accum1, bx), box_mean(accum2, bx))
print()

# ── Figure ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({'font.size': 12})

fig = plt.figure(figsize=(16, 18), facecolor='white')
# Outer GridSpec: time series row + map section
outer_gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.75, 4.0], hspace=-0.1)
# Inner GridSpec: two map rows with negative hspace to close the cartopy aspect-ratio gap
inner_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer_gs[1],
                                            height_ratios=[1, 1], hspace=-0.28, wspace=0.05)

ax_ts      = fig.add_subplot(outer_gs[0])
ax_p1_r1   = fig.add_subplot(inner_gs[0, 0], projection=cart_proj)
ax_p1_r2   = fig.add_subplot(inner_gs[0, 1], projection=cart_proj)
ax_p1_diff = fig.add_subplot(inner_gs[0, 2], projection=cart_proj)
ax_p2_r1   = fig.add_subplot(inner_gs[1, 0], projection=cart_proj)
ax_p2_r2   = fig.add_subplot(inner_gs[1, 1], projection=cart_proj)
ax_p2_diff = fig.add_subplot(inner_gs[1, 2], projection=cart_proj)

props = dict(boxstyle='round', facecolor='white', alpha=0.8)

# ── Time series panel ──────────────────────────────────────────────────────────
cntrl_color = '#1565C0'   # deep blue
noup_color  = '#2CA02C'   # deep green

ax_ts.plot(ts_times1, ts_precip1, color=cntrl_color, linewidth=2.5, label='CNTRL')
ax_ts.plot(ts_times2, ts_precip2, color=noup_color,  linewidth=2.5, label='NOUP')

period_bounds = [(PERIOD1_START, PERIOD1_END), (PERIOD2_START, PERIOD2_END)]
period_colors = ['#FFA500', '#9B59B6']
period_names  = ['Pre-trough period', 'Post-trough period']

for (t0, t1), color, pname in zip(period_bounds, period_colors, period_names):
    ax_ts.axvspan(t0, t1, alpha=0.25, color=color)
    ax_ts.axvline(t0, color=color, linewidth=2.5, zorder=5)
    ax_ts.axvline(t1, color=color, linewidth=2.5, zorder=5)

    i0 = _nearest_idx(ts_times1, t0); i1 = _nearest_idx(ts_times1, t1)
    j0 = _nearest_idx(ts_times2, t0); j1 = _nearest_idx(ts_times2, t1)
    cntrl_tot = ts_precip1[i1] - ts_precip1[i0]
    noup_tot  = ts_precip2[j1] - ts_precip2[j0]

    mid = t0 + (t1 - t0) / 2
    ax_ts.text(mid, 1.02, pname,
               transform=ax_ts.get_xaxis_transform(),
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax_ts.text(mid, 0.96,
               f'CNTRL: {cntrl_tot:.1f} mm\nNOUP: {noup_tot:.1f} mm',
               transform=ax_ts.get_xaxis_transform(),
               ha='center', va='top', fontsize=9,
               bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.7))

ax_ts.legend(loc='upper center', fontsize=10)
ax_ts.set_ylabel('Accumulated Precipitation (mm)')
ax_ts.set_xlabel('Time (UTC)')
ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%H%M\n%b %-d'))
ax_ts.xaxis.set_major_locator(mdates.HourLocator(interval=3))
ax_ts.set_ylim(0, None)
ax_ts.tick_params(axis='both', labelsize=10)
ax_ts.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax_ts.set_xlim(ts_times1[0], ts_times1[-1])
ax_ts.text(0.01, 0.97, '(a)', transform=ax_ts.transAxes,
           fontsize=11, fontweight='bold', va='top', bbox=props, zorder=130)

# ── Map panels (store contourf handles for colorbars placed after draw) ────────
cf_store = []   # list of (ax, cf, ticks, xlabel, extend)

row_data = [
    (ax_p1_r1, ax_p1_r2, ax_p1_diff,
     p1_r1, p1_r2, p1_diff,
     PRECIP_LEVELS, P1_DIFF_LEVELS, cmap_diff_p1,
     'Pre-trough period', ['(b)', '(c)', '(d)'], False),
    (ax_p2_r1, ax_p2_r2, ax_p2_diff,
     p2_r1, p2_r2, p2_diff,
     PRECIP_LEVELS, P2_DIFF_LEVELS, cmap_diff_p2,
     'Post-trough period', ['(e)', '(f)', '(g)'], True),
]

for (ax_r1, ax_r2, ax_diff,
     r1_data, r2_data, diff_data,
     precip_levels, diff_levels, cmap_diff,
     period_str, plabels, all_boxes) in row_data:

    # CNTRL
    add_map_features(ax_r1)
    cf1 = ax_r1.contourf(lons1, lats1, r1_data,
                          levels=precip_levels, cmap=PRECIP_CMAP, norm=PRECIP_NORM, extend='max',
                          transform=datacrs, zorder=20)
    add_terrain_contour(ax_r1, lons1, lats1, terr1)
    add_cln_star(ax_r1)
    if all_boxes:   # (e)/(f): dashed Stansbury/Oquirrh/Wasatch boxes, as in Figure 2
        draw_mountain_boxes(ax_r1, lons1, lats1)
    ax_r1.text(0.02, 0.98, f'{plabels[0]} CNTRL {period_str}',
               transform=ax_r1.transAxes, bbox=props,
               fontsize=11, fontweight='bold', va='top', zorder=130)
    cf_store.append((ax_r1, cf1, precip_levels, 'Accumulated Precipitation (mm)', 'max'))

    # NOUP
    add_map_features(ax_r2)
    cf2 = ax_r2.contourf(lons2, lats2, r2_data,
                          levels=precip_levels, cmap=PRECIP_CMAP, norm=PRECIP_NORM, extend='max',
                          transform=datacrs, zorder=20)
    add_terrain_contour(ax_r2, lons2, lats2, terr2)
    add_cln_star(ax_r2)
    if all_boxes:   # (e)/(f): dashed Stansbury/Oquirrh/Wasatch boxes, as in Figure 2
        draw_mountain_boxes(ax_r2, lons2, lats2)
    ax_r2.text(0.02, 0.98, f'{plabels[1]} NOUP {period_str}',
               transform=ax_r2.transAxes, bbox=props,
               fontsize=11, fontweight='bold', va='top', zorder=130)
    cf_store.append((ax_r2, cf2, precip_levels, 'Accumulated Precipitation (mm)', 'max'))

    # Difference (CNTRL − NOUP)
    add_map_features(ax_diff)
    cf_d = ax_diff.contourf(lons1, lats1, diff_data,
                             levels=diff_levels, cmap=cmap_diff, extend='both',
                             transform=datacrs, zorder=20)
    add_terrain_contour(ax_diff, lons1, lats1, terr1, alpha=0.4)
    add_cln_star(ax_diff)
    ax_diff.text(0.02, 0.98, f'{plabels[2]} CNTRL−NOUP {period_str}',
                 transform=ax_diff.transAxes, bbox=props,
                 fontsize=11, fontweight='bold', va='top', zorder=130)
    cf_store.append((ax_diff, cf_d, diff_levels[::2], 'Difference (mm)', 'both'))

# ── Colorbars: positioned to exactly match the rendered map width ──────────────
# Force a draw so that all transforms (including GeoAxes aspect-ratio
# adjustments) are fully resolved before we read axis positions.
fig.canvas.draw()

def add_colorbar_at_map_width(fig, ax, cf, ticks, xlabel, extend):
    """Add a horizontal colorbar whose left/right edges match the rendered map."""
    # Transform the bottom-left and bottom-right corners of the map extent
    # from PlateCarree through the map projection into data (projected) coords,
    # then into display pixels, then into figure-fraction coordinates.
    xl, yb = cart_proj.transform_point(extent[0], extent[2], datacrs)
    xr, _  = cart_proj.transform_point(extent[1], extent[2], datacrs)
    x0d, y0d = ax.transData.transform([xl, yb])
    x1d, _   = ax.transData.transform([xr, yb])
    fw, fh   = fig.get_size_inches() * fig.dpi
    x0f, x1f = x0d / fw, x1d / fw
    y0f      = y0d / fh
    cb_h = 0.013   # colorbar height in figure fraction
    cb_p = 0.014   # pad between map bottom and colorbar top
    cax  = fig.add_axes([x0f, y0f - cb_p - cb_h, x1f - x0f, cb_h])
    cb   = fig.colorbar(cf, cax=cax, orientation='horizontal', extend=extend,
                        drawedges=True)
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([str(int(t)) for t in ticks], fontsize=10)
    cb.ax.set_xlabel(xlabel, fontsize=10)
    return cb

for (ax, cf, ticks, xlabel, extend) in cf_store:
    add_colorbar_at_map_width(fig, ax, cf, ticks, xlabel, extend)

# ── Save ───────────────────────────────────────────────────────────────────────
save_path = os.path.join(fig_dir, 'Fig_08.png')
fig.savefig(save_path, dpi=300, bbox_inches='tight')
print(f'\nFigure saved → {save_path}')
plt.close()
