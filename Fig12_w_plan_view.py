"""
Figure 12: Period 2 vertical velocity
=====================================
One row, CNTRL (left) | NOUP (right): time-mean vertical velocity (w,
contourf) at 3000 m MSL, with time-mean 3000 m wind barbs (kt), hillshaded
terrain above 3000 m, terrain contours, state borders, and the Period 2
cross-section line (black with a white halo; square = start, diamond = bend,
circle = end) plotted in Figure 13.

Every field is averaged over ALL times within Period 2
(T0-T1, 2100 UTC 23 Jan - 0400 UTC 24 Jan 2017, every TIME_FREQ).

Output: Fig/Fig_12.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LightSource
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FormatStrFormatter
from netCDF4 import Dataset
from scipy.ndimage import gaussian_filter
from wrf import getvar, to_np, latlon_coords, interplevel, geo_bounds
import pandas as pd

DOMAIN          = 'd03'
W_LEVS          = np.arange(-7, 7.1, 0.5)  # m/s vertical velocity levels
PLAN_VIEW_LEVEL = 3000.0                   # m MSL height for the plan-view w/wind map
BARB_SKIP       = 15                       # thin the wind barbs to every Nth grid point
TER_LEVS        = np.arange(1000, 3501, 500)  # m terrain contours
TER_STYLE       = dict(colors='black', linewidths=1.7)

# Gray hillshade over terrain above HILLSHADE_MIN (m MSL), drawn semi-
# transparently over the w fill (sun from the NW, 315 deg az / 45 deg alt)
HILLSHADE_MIN   = 3000.0
HILLSHADE_ALPHA = 0.6
HILLSHADE_LIGHT = LightSource(azdeg=315, altdeg=45)

# Custom seismic colormap with -0.5 to 0.5 m/s set to white
_base   = plt.get_cmap('seismic')
_n      = len(W_LEVS) - 1
_colors = [_base(i / (_n - 1)) for i in range(_n)]
_white_mask = (W_LEVS[:-1] >= -0.5) & (W_LEVS[1:] <= 0.5)
for _i in np.nonzero(_white_mask)[0]:
    _colors[_i] = (1.0, 1.0, 1.0, 1.0)
W_CMAP = ListedColormap(_colors)

PROJ = ccrs.PlateCarree()

# ── Period 2 configuration ─────────────────────────────────────────────────────
T0        = '2017-01-23_21:00:00'
T1        = '2017-01-24_04:00:00'
TIME_FREQ = '2min'

# Period 2 cross section (same as Figure 13): two straight legs,
# (lat0, lon0) -> bend (latb, lonb) -> (lat1, lon1).
CROSS_SECTIONS = {
    'bent_W_to_NE':       dict(lat0=40.42656, lon0=-112.8, latb=40.42656, lonb=-111.91841,
                               lat1=40.65547, lon1=-111.45),
}
CS_COLOR = 'black'   # cross-section line/markers (white halo/edges on the map)

# Publication panel-label style (white box, bold, upper-left)
LABEL_PROPS = dict(boxstyle='round', facecolor='white', alpha=0.8)


def cs_points(cs):
    """(lat, lon) vertices of a cross section: start, optional bend, end."""
    pts = [(cs['lat0'], cs['lon0'])]
    if 'latb' in cs:
        pts.append((cs['latb'], cs['lonb']))
    pts.append((cs['lat1'], cs['lon1']))
    return pts


# ── Settings ───────────────────────────────────────────────────────────────────
CS_NAME = 'bent_W_to_NE'   # cross section line to draw

run1, run2 = 'CNTRL', 'NOUP'   # left, right column
RUNS = [run1, run2]

print(f'Plan view (w + wind barbs at {PLAN_VIEW_LEVEL:.0f} m MSL), period 2 time-mean '
      f'({CS_NAME}): {run1} vs {run2}, {DOMAIN}')

# ── Paths ──────────────────────────────────────────────────────────────────────
# Directories containing the wrfout files for each simulation
WRF_DIRS = {
    'CNTRL': 'PATH/TO/DATA/CNTRL/',
    'NOUP':  'PATH/TO/DATA/NOUP/',
}

def run_dir_for(run):
    return WRF_DIRS[run]

# Figures are written to Fig/ next to this script
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(fig_dir, exist_ok=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def xs_to_np(field_xr):
    arr = to_np(field_xr)
    if isinstance(arr, np.ma.MaskedArray):
        arr = arr.filled(np.nan)
    return arr.astype(float)


def sample_times(t_start, t_end, freq):
    ts0 = pd.Timestamp(t_start.replace('_', ' '))
    ts1 = pd.Timestamp(t_end.replace('_', ' '))
    return [ts.strftime('%Y-%m-%d_%H:%M:%S')
            for ts in pd.date_range(ts0, ts1, freq=freq)]


def load_data(run, t_str):
    """Loads the plan-view fields for one run/timestep."""
    fpath = run_dir_for(run) + f'wrfout_{DOMAIN}_{t_str}'
    if not os.path.exists(fpath):
        raise FileNotFoundError(f'File not found: {fpath}')
    nc = Dataset(fpath)

    _gb = geo_bounds(wrfin=nc)

    z_3d  = getvar(nc, 'z',   timeidx=0)
    wa_3d = getvar(nc, 'wa',  timeidx=0)
    ua_3d = getvar(nc, 'ua',  timeidx=0)
    va_3d = getvar(nc, 'va',  timeidx=0)
    ter   = getvar(nc, 'ter', timeidx=0)

    lats, lons = latlon_coords(ter)

    w_plan_np = xs_to_np(interplevel(wa_3d, z_3d, PLAN_VIEW_LEVEL))
    u_plan_np = xs_to_np(interplevel(ua_3d, z_3d, PLAN_VIEW_LEVEL)) * 1.94384  # m/s -> kt
    v_plan_np = xs_to_np(interplevel(va_3d, z_3d, PLAN_VIEW_LEVEL)) * 1.94384  # m/s -> kt

    extent_trim = [_gb.bottom_left.lon + 0.1, _gb.top_right.lon - 0.1,
                   _gb.bottom_left.lat + 0.1, _gb.top_right.lat - 0.1]

    nc.close()
    return dict(lats=to_np(lats), lons=to_np(lons), ter=to_np(ter), w_plan=w_plan_np,
                u_plan=u_plan_np, v_plan=v_plan_np, extent_trim=extent_trim)


def average_data_over_period(run, t_strs):
    """Averages the plan-view fields over every available timestep in t_strs.
    Static fields (lats/lons/ter/extent_trim) come from the first timestep."""
    sums   = None
    static = None
    n      = 0

    for t_str in t_strs:
        try:
            d = load_data(run, t_str)
        except FileNotFoundError as e:
            print(f'    skipping {t_str}: {e}')
            continue

        if static is None:
            static = dict(lats=d['lats'], lons=d['lons'], ter=d['ter'],
                          extent_trim=d['extent_trim'])
            sums = {key: np.zeros_like(d[key]) for key in ('w_plan', 'u_plan', 'v_plan')}

        for key in sums:
            sums[key] += d[key]
        n += 1

    if n == 0:
        raise FileNotFoundError(f'No timesteps found for run {run} in period')

    return dict(**static, **{key: arr / n for key, arr in sums.items()}, n_times=n)


def set_map_ticks(ax, extent, col):
    """0.25 deg lat/lon ticks; y labels on the left column only."""
    _lon_ticks = np.arange(np.ceil(extent[0] * 4) / 4, extent[1], 0.25)
    _lat_ticks = np.arange(np.ceil(extent[2] * 4) / 4, extent[3], 0.25)
    ax.set_xticks(_lon_ticks, crs=PROJ)
    ax.set_yticks(_lat_ticks, crs=PROJ)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.tick_params(labelsize=13)
    ax.set_xlabel('Longitude (°)', fontsize=13)
    if col == 0:
        ax.set_ylabel('Latitude (°)', fontsize=13)
    else:
        ax.tick_params(labelleft=False)


def terrain_hillshade(d):
    """Hillshade (0-1) of the raw terrain, masked where terrain is at or
    below HILLSHADE_MIN. LightSource assumes row 0 is the TOP (north) of the
    image, but WRF rows run south -> north, so dy is negated to keep the sun
    in the NW."""
    lats, lons, ter = d['lats'], d['lons'], d['ter']
    dy = -np.nanmean(np.diff(lats, axis=0)) * 111.0e3
    dx = np.nanmean(np.diff(lons, axis=1)) * 111.0e3 * np.cos(np.radians(np.nanmean(lats)))
    shade = HILLSHADE_LIGHT.hillshade(ter, vert_exag=1.0, dx=dx, dy=dy)
    return np.ma.masked_where(ter <= HILLSHADE_MIN, shade)


def plot_plan_view(ax, d, col, extent):
    """Plan-view map of w at PLAN_VIEW_LEVEL with wind barbs, terrain, and
    the active cross-section line."""
    ax.set_extent(extent, crs=PROJ)

    cf = ax.contourf(d['lons'], d['lats'], d['w_plan'], levels=W_LEVS,
                     cmap=W_CMAP, extend='both', transform=PROJ, zorder=1)

    # Hillshade above HILLSHADE_MIN: above the w fill, below terrain contours
    ax.pcolormesh(d['lons'], d['lats'], terrain_hillshade(d), cmap='gray', vmin=0, vmax=1,
                  alpha=HILLSHADE_ALPHA, shading='nearest', transform=PROJ, zorder=1.5,
                  rasterized=True)

    ax.contour(d['lons'], d['lats'], gaussian_filter(d['ter'], sigma=1), levels=TER_LEVS,
               transform=PROJ, zorder=2, **TER_STYLE)

    ax.add_feature(cfeature.STATES, linewidth=0.8, edgecolor='black', zorder=3, facecolor='none')

    skip = BARB_SKIP
    ax.barbs(d['lons'][::skip, ::skip], d['lats'][::skip, ::skip],
             d['u_plan'][::skip, ::skip], d['v_plan'][::skip, ::skip],
             length=5, linewidth=0.6, transform=PROJ, zorder=4)

    # Cross-section line: black with a white halo (square = start,
    # diamond = bend, circle = end)
    cs   = CROSS_SECTIONS[CS_NAME]
    pts  = cs_points(cs)
    halo = [pe.withStroke(linewidth=4.0, foreground='white')]
    ax.plot([p[1] for p in pts], [p[0] for p in pts],
            '-', color=CS_COLOR, lw=2.5, transform=PROJ, zorder=7, path_effects=halo)
    ax.plot(cs['lon0'], cs['lat0'], marker='s', color=CS_COLOR, ms=8,
            mec='white', mew=1.3, transform=PROJ, zorder=8)
    for _lat, _lon in pts[1:-1]:  # bend point(s)
        ax.plot(_lon, _lat, marker='D', color=CS_COLOR, ms=7,
                mec='white', mew=1.3, transform=PROJ, zorder=8)
    ax.plot(cs['lon1'], cs['lat1'], marker='o', color=CS_COLOR, ms=8,
            mec='white', mew=1.3, transform=PROJ, zorder=8)

    set_map_ticks(ax, extent, col)
    return cf


def make_figure(data_by_run):
    n_cols = len(RUNS)
    ext    = data_by_run[run1]['extent_trim']

    # The maps keep their true (equal-degree) aspect, so size the figure from
    # the extent
    aspect = (ext[3] - ext[2]) / (ext[1] - ext[0])
    left, right, bottom, top = 0.07, 0.90, 0.05, 0.97
    wspace  = 0.04
    fig_w   = 8 * n_cols
    panel_w = fig_w * (right - left) / (n_cols + wspace * (n_cols - 1))
    fig_h   = panel_w * aspect / (top - bottom)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs  = fig.add_gridspec(1, n_cols, left=left, right=right, bottom=bottom, top=top,
                           wspace=wspace)

    ax0  = fig.add_subplot(gs[0, 0], projection=PROJ)
    axes = [ax0] + [fig.add_subplot(gs[0, col], projection=PROJ, sharex=ax0, sharey=ax0)
                    for col in range(1, n_cols)]
    cf_ref = None
    for col, run in enumerate(RUNS):
        ax = axes[col]
        cf = plot_plan_view(ax, data_by_run[run], col, ext)
        if cf_ref is None:
            cf_ref = cf
        run_label = 'CNTRL' if run == run1 else 'NOUP'
        ax.text(0.02, 0.98, f'({chr(ord("a") + col)}) {run_label}',
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                va='top', ha='left', bbox=LABEL_PROPS, zorder=130)

    # ── Colorbar ───────────────────────────────────────────────────────────────
    fig.canvas.draw()
    pos = axes[-1].get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.012, pos.y1 - pos.y0])
    cb = fig.colorbar(cf_ref, cax=cax, extend='both')
    cb.set_ticks(np.arange(-7, 7.1, 1))
    cb.set_label(f'{int(PLAN_VIEW_LEVEL)}-m ' + 'Vertical velocity (m s$^{-1}$)', fontsize=13)
    cb.ax.tick_params(labelsize=11)

    # ── Save ────────────────────────────────────────────────────────────────
    out_path = os.path.join(fig_dir, 'Fig_12.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(f'Saved: {out_path}')


print(f'Period 2: {T0} to {T1}  (freq {TIME_FREQ})')
_t_strs = sample_times(T0, T1, TIME_FREQ)
_data_by_run = {}
for _run in RUNS:
    print(f'  averaging {len(_t_strs)} timesteps for run {_run}...')
    _data_by_run[_run] = average_data_over_period(_run, _t_strs)
    print(f'    used {_data_by_run[_run]["n_times"]} of {len(_t_strs)} timesteps')
make_figure(_data_by_run)
