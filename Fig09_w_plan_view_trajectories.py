"""
Figure 9: Period 1 vertical velocity and Lone Peak back-trajectories
====================================================================
Two rows, CNTRL (left) | NOUP (right), all panels on BOX_EXTENT:

Row 1: time-mean vertical velocity (w, contourf) at 3000 m MSL, with
  time-mean 3000 m wind barbs (kt), hillshaded terrain above 3000 m,
  terrain contours and state borders, averaged 0600-0700 UTC 23 Jan 2017
  (every 2 min). Also draws the High trajectory-defined cross section
  (TRAJ_XS_KEYS; Low is built but not drawn) and the Lone Peak release site.
  The lines are built from the CNTRL back-trajectories released at
  TRAJ_TIME from the column above Lone Peak:
    Low:   heading from the lowest-release-height trajectory's domain
           entry point to the release site
    High:  same, for the highest-release-height trajectory
  Each line is colored like its trajectory (release-height plasma
  colormap). Both start XS_UPSTREAM_KM upstream of the site (capped at the
  shorter entry-to-site distance) and extend XS_EXTEND_KM past it (the same
  lines are used in Figure 10).

Row 2: time-mean cloud + ice water path (contourf, kg m-2) with snow (white),
  graupel (bright red) and rain (lime) water path contours, the same terrain
  contours as row 1, each run's back-trajectories colored by release height
  (the N_XS_TRAJ lowest and highest are thicker with a black outline; stars
  every 15 min) and the release site (no cross-section lines). These fields
  are averaged over the AVG_MIN minutes preceding the release time, every
  WRF_DT minutes. A horizontal release-height colorbar sits below row 2,
  and the snow / graupel / rain water path legend is in the lower-right
  corner of panel (d).

The back-trajectories are not computed here. They were precomputed with
LAGRANTO (Sprenger and Wernli 2015) from the CNTRL and NOUP d03 output
and are read from the LAGRANTO output files
traj.txy.20170123_0700_lone_peak (one file per run)
by traj_io.py.

Output: Fig/Fig_09.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LightSource
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FormatStrFormatter
from netCDF4 import Dataset
from scipy.ndimage import gaussian_filter
from wrf import getvar, to_np, latlon_coords, interplevel
import pandas as pd

from traj_io import load_trajectories

DOMAIN          = 'd03'
W_LEVS          = np.arange(-7, 7.1, 0.5)  # m/s vertical velocity levels
PLAN_VIEW_LEVEL = 3000.0                   # m MSL height for the plan-view w/wind map
BARB_SKIP       = 15                       # thin the wind barbs to every Nth grid point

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

# ── Period 1 averaging window (row 1) ─────────────────────────────────────────
PERIOD_T0   = '2017-01-23_06:00:00'
PERIOD_T1   = '2017-01-23_07:00:00'
PERIOD_FREQ = '2min'

# Trajectory release site: column above Lone Peak
SITE = dict(name='Lone Peak', lat=40.526, lon=-111.755,
            heights=list(range(3300, 4501, 100)))
TRAJ_TYPE      = 'lone_peak'   # trajectory file suffix
TRAJ_HEIGHTS   = None          # release heights (m MSL) to use; None = all
XS_UPSTREAM_KM = 80.0          # traj XS start this far upstream of the site (capped at entry point)
XS_EXTEND_KM   = 30.0          # traj XS extend this far past the site
N_XS_TRAJ      = 3             # row 2: n lowest / n highest trajectories highlighted

# Trajectory-defined cross-section lines drawn on row 1, colored by the
# trajectory's release height (HEIGHT_CMAP). Only High is drawn; the Low line
# (violet, lower-level trajectories) is omitted. Add 'low' to restore it.
TRAJ_XS_KEYS = ['high']

# ── Row 2 (trajectory plan view)
G = 9.81   # m s-2

# Plan-view water paths (kg m-2). Cloud + ice path below 0.01 is gainsboro.
CWP_LEVS = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
CWP_CMAP = plt.get_cmap('YlGnBu').copy()
CWP_CMAP.set_under('gainsboro')
SWP_LEVS = np.array([0.1, 0.5, 1.0])   # snow / graupel / rain path contours
GWP_LEVS = SWP_LEVS
RWP_LEVS = SWP_LEVS
HYDRO_SIGMA = 1   # gaussian_filter sigma (grid points) for the path contours
TER_LEVS  = np.arange(1000, 3501, 500)               # m terrain contours (both rows)
TER_STYLE = dict(colors='black', linewidths=1.7)
# Water path contours: white snow and bright red graupel, each with a black
# halo so they read against both the pale and dark parts of the YlGnBu fill
# and stand apart from the black terrain contours.
HYDRO_STYLE = {
    'snow':    dict(color='white',   linestyle='solid'),
    'graupel': dict(color='#FF1A1A', linestyle='solid'),    # bright red
    'rain':    dict(color='#7FFF00', linestyle='solid'),    # lime (clear of the purple trajectories)
}
HYDRO_LW   = 3.0                                             # contour line width
HYDRO_HALO = [pe.withStroke(linewidth=HYDRO_LW + 2.0, foreground='black')]

BOX_EXTENT = [-112.75, -111.35, 39.8, 40.9]  # map extent (all panels): lon0, lon1, lat0, lat1

TRAJ_MARK_EVERY_MIN = 15   # marker every N minutes along each trajectory
TRAJ_MARKER = dict(marker='*', markersize=11, markeredgecolor='white', markeredgewidth=0.5)

# Publication panel-label style (white box, bold, upper-left)
LABEL_PROPS = dict(boxstyle='round', facecolor='white', alpha=0.8)

# ── Settings ───────────────────────────────────────────────────────────────────
run1, run2 = 'CNTRL', 'NOUP'     # left, right column
TRAJ_TIME  = '20170123_0700'     # trajectory release time (Period 1)
AVG_MIN    = 60                  # row 2: average over this many minutes preceding (and
                                 # including) the release time
WRF_DT     = 2                   # row 2: wrfout output interval (min) sampled in that window

SITE_LAT, SITE_LON = SITE['lat'], SITE['lon']
RELEASE_HEIGHTS = SITE['heights']

# Discrete release-height colors: plasma 0.15-0.85 — starts past its
# near-black navy (which vanished on dark fills/outlines) and stops
# before its pale-yellow end
HEIGHT_CMAP = ListedColormap(
    plt.get_cmap('plasma')(np.linspace(0.15, 0.85, len(RELEASE_HEIGHTS))))
HEIGHT_NORM = BoundaryNorm(
    np.arange(RELEASE_HEIGHTS[0] - 50, RELEASE_HEIGHTS[-1] + 51, 100),
    HEIGHT_CMAP.N)

RUNS = [run1, run2]

print(f'Plan view (w + wind barbs at {PLAN_VIEW_LEVEL:.0f} m MSL), time-mean per period: '
      f'{run1} vs {run2}, {DOMAIN}')

# ── Paths ──────────────────────────────────────────────────────────────────────
# Directories containing the wrfout files for each simulation
WRF_DIRS = {
    'CNTRL': 'PATH/TO/DATA/CNTRL/',
    'NOUP':  'PATH/TO/DATA/NOUP/',
}

def run_dir_for(run):
    return WRF_DIRS[run]

# LAGRANTO back-trajectory files released at TRAJ_TIME from TRAJ_TYPE
def traj_file_for(run):
    return f'PATH/TO/DATA/{run}/LAGRANTO/traj.txy.{TRAJ_TIME}_{TRAJ_TYPE}'

# Figures are written to Fig/ next to this script
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(fig_dir, exist_ok=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def along_line_unit_vector(cs):
    """East/north unit vector (in map space) pointing from start to end."""
    lat_mean = 0.5 * (cs['lat0'] + cs['lat1'])
    dx_east  = (cs['lon1'] - cs['lon0']) * 111.0 * np.cos(np.radians(lat_mean))
    dy_north = (cs['lat1'] - cs['lat0']) * 111.0
    norm     = np.hypot(dx_east, dy_north)
    return dx_east / norm, dy_north / norm


def release_height(traj):
    return int(round(traj['z'][0]))


def entry_point(traj):
    """(lat, lon) where the back-trajectory enters the domain, i.e. its last
    finite point."""
    valid = np.isfinite(traj['XLONG']) & np.isfinite(traj['XLAT'])
    idx   = np.where(valid)[0][-1]
    return traj['XLAT'][idx], traj['XLONG'][idx]


def build_traj_cross_sections(cntrl_trajs):
    """Low and High cross-section endpoints (same construction as Figure 10):
    each on the heading from its CNTRL trajectory's domain entry point to the
    release site, starting XS_UPSTREAM_KM upstream (capped at the shorter
    entry-to-site distance) and extended XS_EXTEND_KM past the site."""
    chosen = {'low':  min(cntrl_trajs, key=release_height),
              'high': max(cntrl_trajs, key=release_height)}
    coslat = np.cos(np.radians(SITE_LAT))

    headings = {}
    for cs_key, traj in chosen.items():
        lat_e, lon_e = entry_point(traj)
        headings[cs_key] = along_line_unit_vector(dict(lat0=lat_e, lon0=lon_e,
                                                       lat1=SITE_LAT, lon1=SITE_LON))
    max_upstream_km = min(np.hypot((SITE_LON - entry_point(t)[1]) * 111.0 * coslat,
                                   (SITE_LAT - entry_point(t)[0]) * 111.0)
                          for t in chosen.values())
    upstream_km = min(XS_UPSTREAM_KM, max_upstream_km)
    if upstream_km < XS_UPSTREAM_KM:
        print(f'  XS_UPSTREAM_KM {XS_UPSTREAM_KM:g} capped to {upstream_km:.1f} km '
              f'(shorter entry-to-site distance)')

    # Release heights highlighted on row 2: the n lowest / n highest CNTRL
    # release heights (the same heights are used for NOUP)
    cntrl_heights = sorted({release_height(t) for t in cntrl_trajs})
    xs_heights = {'low':  cntrl_heights[:N_XS_TRAJ],
                  'high': cntrl_heights[-N_XS_TRAJ:]}

    traj_xs = {}
    for cs_key, traj in chosen.items():
        e_x, e_y = headings[cs_key]
        traj_xs[cs_key] = dict(lat0=SITE_LAT - upstream_km * e_y / 111.0,
                               lon0=SITE_LON - upstream_km * e_x / (111.0 * coslat),
                               lat1=SITE_LAT + XS_EXTEND_KM * e_y / 111.0,
                               lon1=SITE_LON + XS_EXTEND_KM * e_x / (111.0 * coslat),
                               z0=release_height(traj),
                               color=HEIGHT_CMAP(HEIGHT_NORM(release_height(traj))),
                               xs_heights=xs_heights[cs_key])
        c = traj_xs[cs_key]
        print(f'  {cs_key} traj XS: CNTRL trajectory released at {c["z0"]} m MSL, '
              f'({c["lat0"]:.4f}, {c["lon0"]:.4f}) -> ({c["lat1"]:.4f}, {c["lon1"]:.4f})')
    return traj_xs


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

    z_3d  = getvar(nc, 'z',   timeidx=0)
    wa_3d = getvar(nc, 'wa',  timeidx=0)
    ua_3d = getvar(nc, 'ua',  timeidx=0)
    va_3d = getvar(nc, 'va',  timeidx=0)
    ter   = getvar(nc, 'ter', timeidx=0)

    lats, lons = latlon_coords(ter)

    w_plan_np = xs_to_np(interplevel(wa_3d, z_3d, PLAN_VIEW_LEVEL))
    u_plan_np = xs_to_np(interplevel(ua_3d, z_3d, PLAN_VIEW_LEVEL)) * 1.94384  # m/s -> kt
    v_plan_np = xs_to_np(interplevel(va_3d, z_3d, PLAN_VIEW_LEVEL)) * 1.94384  # m/s -> kt

    nc.close()
    return dict(lats=to_np(lats), lons=to_np(lons), ter=to_np(ter), w_plan=w_plan_np,
                u_plan=u_plan_np, v_plan=v_plan_np)


def average_data_over_period(run, t_strs):
    """Averages the plan-view fields over every available timestep in t_strs.
    Static fields (lats/lons/ter) come from the first timestep."""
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
            static = dict(lats=d['lats'], lons=d['lons'], ter=d['ter'])
            sums = {key: np.zeros_like(d[key]) for key in ('w_plan', 'u_plan', 'v_plan')}

        for key in sums:
            sums[key] += d[key]
        n += 1

    if n == 0:
        raise FileNotFoundError(f'No timesteps found for run {run} in period')

    return dict(**static, **{key: arr / n for key, arr in sums.items()}, n_times=n)


def ref_to_wrf_time(ref):
    """'20170123_0700' -> '2017-01-23_07:00:00' (wrfout filename time)."""
    return f'{ref[0:4]}-{ref[4:6]}-{ref[6:8]}_{ref[9:11]}:{ref[11:13]}:00'


def avg_window_times(ref):
    """wrfout filename times from AVG_MIN minutes before the release
    time through the release time (inclusive), every WRF_DT minutes."""
    ts1 = pd.Timestamp(ref_to_wrf_time(ref).replace('_', ' '))
    ts0 = ts1 - pd.Timedelta(minutes=AVG_MIN)
    return [ts.strftime('%Y-%m-%d_%H:%M:%S')
            for ts in pd.date_range(ts0, ts1, freq=f'{WRF_DT}min')]


def time_marks(traj):
    """Boolean mask of the points every TRAJ_MARK_EVERY_MIN minutes before
    release. LAGRANTO 'time' is hh.mm (e.g. -1.30 = -1 h 30 min), not
    decimal hours, so convert to minutes first."""
    t = np.abs(traj['time'])
    minutes = np.round(np.floor(t) * 60 + (t - np.floor(t)) * 100).astype(int)
    return (minutes % TRAJ_MARK_EVERY_MIN == 0) & np.isfinite(traj['XLONG'])


def load_paths(run, t_str):
    """Column water paths (kg m-2) for one run/timestep:
    W = sum_k q_k * dm_k with dm_k = (C1H * mu_d + C2H) * |DNW| / g (hybrid
    coordinate). wrf-python has no water-path diagnostic."""
    fpath = run_dir_for(run) + f'wrfout_{DOMAIN}_{t_str}'
    if not os.path.exists(fpath):
        raise FileNotFoundError(f'File not found: {fpath}')
    nc = Dataset(fpath)
    ter = getvar(nc, 'ter', timeidx=0)
    lats, lons = latlon_coords(ter)

    mu_d     = np.array(nc.variables['MU'][0], dtype=float) + np.array(nc.variables['MUB'][0], dtype=float)
    dnw      = np.abs(np.array(nc.variables['DNW'][0], dtype=float))
    c1h      = np.array(nc.variables['C1H'][0], dtype=float)
    c2h      = np.array(nc.variables['C2H'][0], dtype=float)
    layer_dm = (dnw[:, np.newaxis, np.newaxis]
                * (c1h[:, np.newaxis, np.newaxis] * mu_d[np.newaxis, :, :]
                   + c2h[:, np.newaxis, np.newaxis]) / G)

    def _path(*names):
        q = sum(np.array(nc.variables[name][0], dtype=float) for name in names)
        return np.sum(q * layer_dm, axis=0)

    paths = dict(cwp=_path('QCLOUD', 'QICE'), swp=_path('QSNOW'),
                 gwp=_path('QGRAUP'), rwp=_path('QRAIN'))
    nc.close()
    return dict(lats=to_np(lats), lons=to_np(lons), ter=to_np(ter), paths=paths)


def average_paths(run, t_strs):
    """Averages the water paths over every available timestep in t_strs."""
    mean = None
    n    = 0
    for t_str in t_strs:
        try:
            d = load_paths(run, t_str)
        except FileNotFoundError as e:
            print(f'    skipping {t_str}: {e}')
            continue
        if mean is None:
            mean = d
        else:
            for key in mean['paths']:
                mean['paths'][key] += d['paths'][key]
        n += 1

    if n == 0:
        raise FileNotFoundError(f'No timesteps found for run {run} in {t_strs[0]} - {t_strs[-1]}')
    for key in mean['paths']:
        mean['paths'][key] /= n
    mean['n_times'] = n
    return mean


def set_map_ticks(ax, extent, col, show_xlabel):
    """0.25 deg lat/lon ticks; y labels on the left column only."""
    _lon_ticks = np.arange(np.ceil(extent[0] * 4) / 4, extent[1], 0.25)
    _lat_ticks = np.arange(np.ceil(extent[2] * 4) / 4, extent[3], 0.25)
    ax.set_xticks(_lon_ticks, crs=PROJ)
    ax.set_yticks(_lat_ticks, crs=PROJ)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.tick_params(labelsize=13)
    if show_xlabel:
        ax.set_xlabel('Longitude (°)', fontsize=13)
    else:
        ax.tick_params(labelbottom=False)
    if col == 0:
        ax.set_ylabel('Latitude (°)', fontsize=13)
    else:
        ax.tick_params(labelleft=False)


def terrain_hillshade(d):
    """Hillshade (0-1) of the raw terrain, masked where terrain is at or
    below HILLSHADE_MIN. Grid spacing (m) is taken from the lat/lon grid.
    LightSource assumes row 0 is the TOP (north) of the image, but WRF rows
    run south -> north, so dy is negated to keep the sun in the NW."""
    lats, lons, ter = d['lats'], d['lons'], d['ter']
    dy = -np.nanmean(np.diff(lats, axis=0)) * 111.0e3
    dx = np.nanmean(np.diff(lons, axis=1)) * 111.0e3 * np.cos(np.radians(np.nanmean(lats)))
    shade = HILLSHADE_LIGHT.hillshade(ter, vert_exag=1.0, dx=dx, dy=dy)
    return np.ma.masked_where(ter <= HILLSHADE_MIN, shade)


def plot_plan_view(ax, d, traj_xs, col, extent, show_xlabel=True):
    """Plan-view map of w at PLAN_VIEW_LEVEL with wind barbs, terrain, and
    (optionally) the trajectory cross-section lines."""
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

    if traj_xs is not None:
        # Trajectory cross sections in TRAJ_XS_KEYS in their trajectories'
        # release-height colors (square = start, circle = end) with a white
        # halo, and the release site (star)
        halo = [pe.withStroke(linewidth=4.0, foreground='white')]
        for cs_key in TRAJ_XS_KEYS:
            c, color = traj_xs[cs_key], traj_xs[cs_key]['color']
            ax.plot([c['lon0'], c['lon1']], [c['lat0'], c['lat1']],
                    '-', color=color, lw=2.5, transform=PROJ, zorder=7, path_effects=halo)
            ax.plot(c['lon0'], c['lat0'], marker='s', color=color, ms=8,
                    mec='white', mew=1.3, transform=PROJ, zorder=8)
            ax.plot(c['lon1'], c['lat1'], marker='o', color=color, ms=8,
                    mec='white', mew=1.3, transform=PROJ, zorder=8)
        ax.plot(SITE_LON, SITE_LAT, marker='*', color='black', ms=16,
                mec='white', mew=0.8, transform=PROJ, zorder=9)

    set_map_ticks(ax, extent, col, show_xlabel)

    return cf


def plot_traj_plan_view(ax, d, traj_xs, trajs, col):
    """Row 2: plan view —
    time-mean cloud + ice water path (fill), snow/graupel/rain water paths
    (contours), the run's trajectories colored by release height (the
    highlighted Low/High ones thicker with a black outline) and the release
    site. No cross-section lines (those are on row 1)."""
    ax.set_extent(BOX_EXTENT, crs=PROJ)

    p  = d['paths']
    cf = ax.contourf(d['lons'], d['lats'], p['cwp'], levels=CWP_LEVS,
                     cmap=CWP_CMAP, extend='both', transform=PROJ, zorder=1)

    # Terrain contours identical to row 1
    ax.contour(d['lons'], d['lats'], gaussian_filter(d['ter'], sigma=1), levels=TER_LEVS,
               transform=PROJ, zorder=2, **TER_STYLE)

    ax.add_feature(cfeature.STATES, linewidth=0.8, edgecolor='black', zorder=3, facecolor='none')

    for species, levs, key in (
        ('snow',    SWP_LEVS, 'swp'),
        ('graupel', GWP_LEVS, 'gwp'),
        ('rain',    RWP_LEVS, 'rwp'),
    ):
        style = HYDRO_STYLE[species]
        cs_h = ax.contour(d['lons'], d['lats'], gaussian_filter(p[key], sigma=HYDRO_SIGMA), levels=levs,
                   colors=style['color'], linestyles=style['linestyle'], linewidths=HYDRO_LW,
                   transform=PROJ, zorder=4)
        # matplotlib >= 3.8 ContourSets take path effects directly; older ones
        # (e.g. cartopy's GeoContourSet on matplotlib < 3.8) only through
        # their per-level line collections
        if hasattr(cs_h, 'set_path_effects'):
            cs_h.set_path_effects(HYDRO_HALO)
        else:
            for coll in cs_h.collections:
                coll.set_path_effects(HYDRO_HALO)

    # Trajectories colored by release height; the n lowest and n highest
    # (Low/High XS heights) are thicker with a black outline
    highlight = set(traj_xs['low']['xs_heights']) | set(traj_xs['high']['xs_heights'])
    outline = [pe.withStroke(linewidth=4.5, foreground='black')]
    for traj in trajs:
        h     = release_height(traj)
        color = HEIGHT_CMAP(HEIGHT_NORM(h))
        mark  = time_marks(traj)
        ax.plot(traj['XLONG'][mark], traj['XLAT'][mark], linestyle='none',
                color=color, transform=PROJ, zorder=4.7, **TRAJ_MARKER)
        if h in highlight:
            ax.plot(traj['XLONG'], traj['XLAT'], color=color, lw=2.8,
                    transform=PROJ, zorder=4.6, path_effects=outline)
        else:
            ax.plot(traj['XLONG'], traj['XLAT'], color=color, lw=1.4,
                    transform=PROJ, zorder=4.5)

    ax.plot(SITE_LON, SITE_LAT, marker='*', color='black', ms=16,
            mec='white', mew=0.8, transform=PROJ, zorder=7)

    set_map_ticks(ax, BOX_EXTENT, col, show_xlabel=True)
    return cf


def make_figure(data_by_run):
    n_cols = len(RUNS)
    traj_xs = TRAJ_XS

    # All four panels share axes on the zoom box (BOX_EXTENT), so x tick
    # labels are on the bottom row only.
    ext1   = BOX_EXTENT
    n_rows = 2
    # The maps keep their true (equal-degree) aspect, so size the figure from
    # the extent so hspace sets the actual row gap.
    aspects = [(ext1[3] - ext1[2]) / (ext1[1] - ext1[0])] * n_rows
    left, right, bottom, top = 0.07, 0.90, 0.05, 0.97
    wspace = 0.04
    hspace = 0.04
    fig_w   = 8 * n_cols
    panel_w = fig_w * (right - left) / (n_cols + wspace * (n_cols - 1))
    heights = [panel_w * a for a in aspects]
    fig_h   = (sum(heights) + hspace * np.mean(heights) * (len(heights) - 1)) / (top - bottom)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs  = fig.add_gridspec(len(aspects), n_cols, height_ratios=aspects,
                           left=left, right=right, bottom=bottom, top=top,
                           wspace=wspace, hspace=hspace)

    ax0  = fig.add_subplot(gs[0, 0], projection=PROJ)
    axes = [ax0] + [fig.add_subplot(gs[0, col], projection=PROJ, sharex=ax0, sharey=ax0)
                    for col in range(1, n_cols)]
    cf_ref = None
    for col, run in enumerate(RUNS):
        ax = axes[col]
        cf = plot_plan_view(ax, data_by_run[run], traj_xs, col, ext1,
                            show_xlabel=False)
        if cf_ref is None:
            cf_ref = cf
        run_label = 'CNTRL' if run == run1 else 'NOUP'
        ax.text(0.02, 0.98, f'({chr(ord("a") + col)}) {run_label}',
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                va='top', ha='left', bbox=LABEL_PROPS, zorder=130)

    # ── Row 2: trajectory plan views ───────────────────────────────────────────
    axes2 = [fig.add_subplot(gs[1, col], projection=PROJ, sharex=ax0, sharey=ax0)
             for col in range(n_cols)]
    cf_cwp_ref = None
    for col, run in enumerate(RUNS):
        ax = axes2[col]
        cf = plot_traj_plan_view(ax, PATHS_BY_RUN[run], traj_xs, TRAJS_BY_RUN[run], col)
        if cf_cwp_ref is None:
            cf_cwp_ref = cf
        run_label = 'CNTRL' if run == run1 else 'NOUP'
        ax.text(0.02, 0.98, f'({chr(ord("a") + n_cols + col)}) {run_label}',
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                va='top', ha='left', bbox=LABEL_PROPS, zorder=130)

    # ── Colorbars ──────────────────────────────────────────────────────────────
    fig.canvas.draw()
    pos = axes[-1].get_position()
    pos2_left = axes2[0].get_position()
    pos2      = axes2[-1].get_position()

    # Cloud + ice water path colorbar for row 2 (right edge)
    cax_cwp = fig.add_axes([pos2.x1 + 0.015, pos2.y0, 0.012, pos2.y1 - pos2.y0])
    cb_cwp = fig.colorbar(cf_cwp_ref, cax=cax_cwp, extend='both')
    cb_cwp.set_label('Cloud water + ice path (kg m$^{-2}$)', fontsize=13)
    cb_cwp.ax.tick_params(labelsize=11)

    # Trajectory release-height colorbar below row 2 (offsets in inches,
    # converted to figure fraction, just clearing the tick and axis labels)
    cax_h = fig.add_axes([pos2_left.x0, pos2.y0 - 0.72 / fig_h,
                          pos2.x1 - pos2_left.x0, 0.12 / fig_h])
    sm = plt.cm.ScalarMappable(cmap=HEIGHT_CMAP, norm=HEIGHT_NORM)
    cb_h = fig.colorbar(sm, cax=cax_h, ticks=RELEASE_HEIGHTS, orientation='horizontal')
    cb_h.set_label(f'Trajectory release height (m MSL)', fontsize=13)
    cb_h.ax.tick_params(labelsize=11)

    # Snow / graupel / rain water path contour key: standard framed
    # legend in the lower-right corner of the last row-2 panel
    legend_handles = [
        Line2D([0], [0], color=HYDRO_STYLE[species]['color'],
               linestyle=HYDRO_STYLE[species]['linestyle'], lw=HYDRO_LW,
               path_effects=HYDRO_HALO,
               label=f'{species.capitalize()} path')
        for species in ('snow', 'graupel', 'rain')
    ]
    leg = axes2[-1].legend(handles=legend_handles, loc='lower right', ncol=1,
                           frameon=True, framealpha=0.9, edgecolor='black',
                           fancybox=False, fontsize=11)
    leg.set_zorder(130)

    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.012, pos.y1 - pos.y0])
    cb = fig.colorbar(cf_ref, cax=cax, extend='both')
    cb.set_ticks(np.arange(-7, 7.1, 1))
    cb.set_label(f'{int(PLAN_VIEW_LEVEL)}-m ' + 'Vertical velocity (m s$^{-1}$)', fontsize=13)
    cb.ax.tick_params(labelsize=11)

    # ── Save ────────────────────────────────────────────────────────────────
    out_path = os.path.join(fig_dir, 'Fig_09.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(f'Saved: {out_path}')


# ── Trajectories, cross-section lines and row-2 water paths ────────────────────
print(f'Trajectory cross sections: CNTRL {SITE["name"]} back-trajectories released {TRAJ_TIME}')
_, _cntrl_trajs = load_trajectories(traj_file_for(run1), TRAJ_HEIGHTS)
if not _cntrl_trajs:
    raise RuntimeError(f'No CNTRL trajectories at {TRAJ_TIME}; cannot build the cross sections.')
TRAJ_XS = build_traj_cross_sections(_cntrl_trajs)

# Row 2: both runs' trajectories + water paths averaged over the
# AVG_MIN minutes preceding the release time
TRAJS_BY_RUN = {run1: _cntrl_trajs}
_, _noup_trajs = load_trajectories(traj_file_for(run2), TRAJ_HEIGHTS)
TRAJS_BY_RUN[run2] = _noup_trajs
_w_strs = avg_window_times(TRAJ_TIME)
PATHS_BY_RUN = {}
for _run in RUNS:
    print(f'  row 2: averaging water paths for run {_run} '
          f'({_w_strs[0]} - {_w_strs[-1]}, {len(_w_strs)} timesteps)...')
    PATHS_BY_RUN[_run] = average_paths(_run, _w_strs)
    print(f'    used {PATHS_BY_RUN[_run]["n_times"]} of {len(_w_strs)} timesteps')

# ── Row 1: Period 1 time-mean vertical velocity and winds ─────────────────────
print(f'Period 1: {PERIOD_T0} to {PERIOD_T1}  (freq {PERIOD_FREQ})')
_t_strs = sample_times(PERIOD_T0, PERIOD_T1, PERIOD_FREQ)
_data_by_run = {}
for _run in RUNS:
    print(f'  averaging {len(_t_strs)} timesteps for run {_run}...')
    _data_by_run[_run] = average_data_over_period(_run, _t_strs)
    print(f'    used {_data_by_run[_run]["n_times"]} of {len(_t_strs)} timesteps')
make_figure(_data_by_run)
