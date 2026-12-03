"""
Figure 10: Cross sections along the Lone Peak trajectory (Period 1)
==================================================================
Cross sections along the High trajectory-defined line drawn in Figure 9,
CNTRL (left) | NOUP (right). The WRF fields are time-averaged over the
AVG_MIN (60) minutes preceding the 0700 UTC 23 Jan 2017 trajectory release
time, i.e. every wrfout file from 0600 through 0700 UTC inclusive, every
WRF_DT (2) minutes. They are NOT instantaneous.

The cross section is defined from the CNTRL back-trajectories released from
the column above Lone Peak (3300-4500 m MSL every 100 m). It follows the
heading from the point where the highest-released trajectory enters the WRF
domain (the last finite point of the back-trajectory) to the release point,
starting XS_UPSTREAM_KM (80 km) upstream of the release point (capped at the
entry-to-release distance) and extending XS_EXTEND_KM (30 km) past it. The
release point is marked by a dashed vertical line.

Top: horizontal release-height colorbar for the trajectories.
Row 1: vertical velocity (w, contourf) + terrain fill, with theta-e (black)
       line contours.
Row 2: in-plane (along-cross-section) wind speed (contourf) + RH (dark
       green) line contours + terrain fill, with hatching where RH with
       respect to ice exceeds 100%. Negative in-plane values (flow away from
       the end point) are colored white.
Row 3: snow deposition/sublimation rate (contourf, diverging) + snow
       collection of cloud water / accretion rate (blue dashed contour) +
       water vapor mixing ratio (black contour, every 0.5 g/kg, labeled at
       integers) + terrain fill.
Row 4: cloud water + ice mixing ratio (contourf) + individual hydrometeor
       mixing ratio contours - snow (white), graupel (bright red), rain
       (lime), each with a black halo, as in Figure 9 - + terrain fill.
Every panel also shows that run's N_XS_TRAJ (3) highest release-height
trajectories (height vs. distance projected onto the line).

The back-trajectories are not computed here. They were precomputed with
LAGRANTO (Sprenger and Wernli 2015) from the CNTRL and NOUP d03 output
and are read from the LAGRANTO output files
traj.txy.20170123_0700_lone_peak (one file per run)
by traj_io.py.

Output: Fig/Fig_10.png
"""

import os
import string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from netCDF4 import Dataset
from wrf import getvar, to_np, vertcross, interpline, CoordPair
import xarray as xr

import matplotlib.colors as mcolors

from traj_io import load_trajectories

# Trajectory release site: column above Lone Peak
SITE = dict(name='Lone Peak', lat=40.526, lon=-111.755,
            heights=list(range(3300, 4501, 100)))
TRAJ_TYPE = 'lone_peak'   # trajectory file suffix

DOMAIN      = 'd03'
W_LEVS      = np.arange(-7, 7.1, 0.5)    # m/s vertical velocity levels
THETAE_LEVS = np.arange(280, 341, 1)     # K equivalent potential temperature contour levels
RH_LEVS     = np.arange(50, 101, 10)     # % relative humidity contour levels
WSPD_LEVS   = np.arange(0, 36.01, 2)     # m/s wind speed levels
XS_LEVELS   = np.arange(250, 6001, 250)  # m MSL interpolation levels for cross section

# Snow deposition/sublimation rate fill (1e-4 g kg-1 s-1) — diverging, centered on 0
DEP_LEVS = np.arange(-7, 7.1, 1)
DEP_NORM = TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7)

# Snow collection of cloud water (accretion) rate contour (1e-4 g kg-1 s-1)
COLL_LEVS = np.array([2, 4, 8])

# Cloud water mixing ratio fill (g/kg)
# Lowest level is 0.01 (not 0) so trace amounts are not filled; values below
# 0.01 are colored gainsboro.
QCLOUD_LEVS = np.concatenate(([0.01], np.arange(0.1, 1.51, 0.1)))
QCLOUD_CMAP = plt.get_cmap('YlGnBu').copy()
QCLOUD_CMAP.set_under('gainsboro')

# Water vapor mixing ratio contours (g/kg) — black, every 0.5 g/kg, on the
# microphysics row; labeled at integer values only
QVAPOR_LEVS = np.arange(1, 20.01, 0.5)

# Individual hydrometeor mixing ratio contours (g/kg)
QSNOW_LEVS  = np.array([0.1, 0.3, 0.7, 1.0, 2.0, 3.0, 4.0])
QGRAUP_LEVS = QSNOW_LEVS
QRAIN_LEVS  = QSNOW_LEVS

# Hydrometeor contour style, as in Figure 9: white snow,
# bright red graupel and lime rain, each with a black halo so they read
# against both the pale and dark parts of the YlGnBu fill.
HYDRO_STYLE = {
    'snow':    dict(color='white',   linestyle='solid'),
    'graupel': dict(color='#FF1A1A', linestyle='solid'),    # bright red
    'rain':    dict(color='#7FFF00', linestyle='solid'),    # lime (clear of the purple trajectories)
}
HYDRO_LW   = 3.0                                             # contour line width
HYDRO_HALO = [pe.withStroke(linewidth=HYDRO_LW + 2.0, foreground='black')]

# Custom seismic colormap with -0.5 to 0.5 m/s set to white — used for the
# w cross section
_base   = plt.get_cmap('seismic')
_n      = len(W_LEVS) - 1
_colors = [_base(i / (_n - 1)) for i in range(_n)]
_white_mask = (W_LEVS[:-1] >= -0.5) & (W_LEVS[1:] <= 0.5)
for _i in np.nonzero(_white_mask)[0]:
    _colors[_i] = (1.0, 1.0, 1.0, 1.0)
W_CMAP = ListedColormap(_colors)

WSPD_CMAP = plt.get_cmap('turbo').copy()
# The cross section's in-plane wind speed can be negative (flow away from the
# end point); values below the lowest level (0) are colored white.
WSPD_CMAP.set_under('white')

# Cross section plotted: the one built from the highest-released trajectory
CS_KEYS   = ['high']

# Figure columns per cross section (one figure each): (cross section, run index)
PANELS_FOR = {cs_key: [(cs_key, 0), (cs_key, 1)] for cs_key in CS_KEYS}

PANEL_LETTERS = list(string.ascii_lowercase[:8])    # 4 rows x 2 columns

# Publication panel-label style (white box, bold, upper-left)
LABEL_PROPS = dict(boxstyle='round', facecolor='white', alpha=0.8)

# Time markers along each trajectory, as in Figure 9
TRAJ_MARK_EVERY_MIN = 15   # marker every N minutes along each trajectory
TRAJ_MARKER = dict(marker='*', markersize=11, markeredgecolor='white', markeredgewidth=0.5)

# Trajectory heights and cross-section geometry
TRAJ_HEIGHTS   = None    # release heights (m MSL) to use; None = all
XS_EXTEND_KM   = 30.0    # extend each cross section this far (km) past the release point
XS_UPSTREAM_KM = 80.0    # start each cross section this far (km) upstream of the release point,
                         # capped at the domain entry point

N_XS_TRAJ = 3   # n highest release-height trajectories drawn on the cross section

# ── Settings ───────────────────────────────────────────────────────────────────
TRAJ_TIME = '20170123_0700'   # trajectory release time (Period 1)
AVG_MIN   = 60                # average the WRF fields over this many minutes preceding
                              # (and including) the release time
WRF_DT    = 2                 # wrfout output interval (min) sampled within the averaging window

SITE_LAT, SITE_LON = SITE['lat'], SITE['lon']
RELEASE_HEIGHTS = SITE['heights']

# Discrete release-height colors: plasma, truncated before its near-black
# start and its pale-yellow end
HEIGHT_CMAP = mcolors.ListedColormap(
    plt.get_cmap('plasma')(np.linspace(0.15, 0.85, len(RELEASE_HEIGHTS))))
HEIGHT_NORM = mcolors.BoundaryNorm(
    np.arange(RELEASE_HEIGHTS[0] - 50, RELEASE_HEIGHTS[-1] + 51, 100),
    HEIGHT_CMAP.N)

run1, run2 = 'CNTRL', 'NOUP'
RUNS = [run1, run2]
RUN_LABELS = ['CNTRL', 'NOUP']

print(f'Cross section plan view (combined) + {SITE["name"]} trajectories, '
      f'{AVG_MIN}-min mean preceding release time: '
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
def xs_to_np(field_xr):
    arr = to_np(field_xr)
    if isinstance(arr, np.ma.MaskedArray):
        arr = arr.filled(np.nan)
    return arr.astype(float)


def haversine_km(lat0, lon0, lat1, lon1):
    R    = 6371.0
    phi1 = np.radians(lat0)
    phi2 = np.radians(lat1)
    dphi = np.radians(lat1 - lat0)
    dlam = np.radians(lon1 - lon0)
    a    = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def along_line_unit_vector(cs):
    """East/north unit vector (in map space) pointing from start to end of
    the cross section, used to project ua/va onto the cross-section plane."""
    lat_mean = 0.5 * (cs['lat0'] + cs['lat1'])
    dx_east  = (cs['lon1'] - cs['lon0']) * 111.0 * np.cos(np.radians(lat_mean))
    dy_north = (cs['lat1'] - cs['lat0']) * 111.0
    norm     = np.hypot(dx_east, dy_north)
    return dx_east / norm, dy_north / norm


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


# ── Trajectory helpers ─────────────────────────────────────────────────────────
def release_height(traj):
    return int(round(traj['z'][0]))


def time_marks(traj):
    """Boolean mask of the points every TRAJ_MARK_EVERY_MIN minutes before
    release. LAGRANTO 'time' is hh.mm (e.g. -1.30 = -1 h 30 min), not
    decimal hours, so convert to minutes before picking the whole-minute
    points."""
    t = np.abs(traj['time'])
    minutes = np.round(np.floor(t) * 60 + (t - np.floor(t)) * 100).astype(int)
    return (minutes % TRAJ_MARK_EVERY_MIN == 0) & np.isfinite(traj['XLONG'])


def entry_point(traj):
    """(lat, lon) where the back-trajectory enters the domain, i.e. its last
    finite point."""
    valid = np.isfinite(traj['XLONG']) & np.isfinite(traj['XLAT'])
    idx   = np.where(valid)[0][-1]
    return traj['XLAT'][idx], traj['XLONG'][idx]


def build_cross_sections(cntrl_trajs):
    """High cross section, on the heading from the highest-released CNTRL
    trajectory's domain entry point to the release site, extended
    XS_EXTEND_KM past the site. It starts XS_UPSTREAM_KM upstream of the
    site, capped at the entry-to-site distance so it does not start
    outside the domain."""
    chosen = {'high': max(cntrl_trajs, key=release_height)}
    coslat = np.cos(np.radians(SITE_LAT))

    headings = {}
    for cs_key, traj in chosen.items():
        lat_e, lon_e = entry_point(traj)
        headings[cs_key] = along_line_unit_vector(dict(lat0=lat_e, lon0=lon_e,
                                                       lat1=SITE_LAT, lon1=SITE_LON))
    # Flat-earth distance (km) from each entry point to the site, consistent
    # with the flat-earth offsets used to place the endpoints below
    max_upstream_km = min(np.hypot((SITE_LON - entry_point(t)[1]) * 111.0 * coslat,
                                   (SITE_LAT - entry_point(t)[0]) * 111.0)
                          for t in chosen.values())
    # Start XS_UPSTREAM_KM before the site, capped so neither section
    # starts upstream of its trajectory's domain entry point
    upstream_km = min(XS_UPSTREAM_KM, max_upstream_km)
    if upstream_km < XS_UPSTREAM_KM:
        print(f'  XS_UPSTREAM_KM {XS_UPSTREAM_KM:g} capped to {upstream_km:.1f} km '
              f'(shorter entry-to-site distance)')

    # Release heights overlaid on the section: the n highest CNTRL release
    # heights (the same heights are used for NOUP)
    cntrl_heights = sorted({release_height(t) for t in cntrl_trajs})
    xs_heights = {'high': cntrl_heights[-N_XS_TRAJ:]}

    cross_sections = {}
    for cs_key, traj in chosen.items():
        e_x, e_y = headings[cs_key]
        lat0 = SITE_LAT - upstream_km * e_y / 111.0
        lon0 = SITE_LON - upstream_km * e_x / (111.0 * coslat)
        lat1 = SITE_LAT + XS_EXTEND_KM * e_y / 111.0
        lon1 = SITE_LON + XS_EXTEND_KM * e_x / (111.0 * coslat)
        cs = dict(lat0=lat0, lon0=lon0, lat1=lat1, lon1=lon1,
                  z0=release_height(traj), xs_heights=xs_heights[cs_key],
                  site_km=haversine_km(lat0, lon0, SITE_LAT, SITE_LON))
        cs['start'] = CoordPair(lat=lat0, lon=lon0)
        cs['end']   = CoordPair(lat=lat1, lon=lon1)
        cross_sections[cs_key] = cs
        print(f'  {cs_key} XS: CNTRL trajectory released at {cs["z0"]} m MSL, '
              f'({lat0:.4f}, {lon0:.4f}) -> {SITE["name"]} -> ({lat1:.4f}, {lon1:.4f}), '
              f'{haversine_km(lat0, lon0, lat1, lon1):.1f} km')
    return cross_sections


def project_traj_onto_cs(traj, cs, dist_km):
    """Distance along the cross section (km) and height (km MSL) of a
    trajectory, projected onto the cross-section line. Points projecting
    outside the section are dropped (NaN)."""
    lat_mean = 0.5 * (cs['lat0'] + cs['lat1'])
    coslat   = np.cos(np.radians(lat_mean))
    x_east   = (traj['XLONG'] - cs['lon0']) * 111.0 * coslat
    y_north  = (traj['XLAT']  - cs['lat0']) * 111.0
    e_x, e_y = along_line_unit_vector(cs)
    line_len = np.hypot((cs['lon1'] - cs['lon0']) * 111.0 * coslat,
                        (cs['lat1'] - cs['lat0']) * 111.0)
    # Rescale the flat-earth projection to the haversine section length used
    # for the cross-section distance axis
    s = (x_east * e_x + y_north * e_y) * dist_km / line_len
    s = np.where((s >= 0) & (s <= dist_km), s, np.nan)
    return s, traj['z'] / 1000.0


# ── WRF loading ────────────────────────────────────────────────────────────────
def load_data(run, t_str, cross_sections):
    """Loads every cross section in `cross_sections`, opening the wrfout
    file only once per run/timestep."""
    fpath = run_dir_for(run) + f'wrfout_{DOMAIN}_{t_str}'
    if not os.path.exists(fpath):
        raise FileNotFoundError(f'File not found: {fpath}')
    nc = Dataset(fpath)

    z_3d    = getvar(nc, 'z',      timeidx=0)
    wa_3d   = getvar(nc, 'wa',     timeidx=0)
    ua_3d   = getvar(nc, 'ua',     timeidx=0)
    va_3d   = getvar(nc, 'va',     timeidx=0)
    eth_3d  = getvar(nc, 'eth',    timeidx=0)
    rh_3d   = getvar(nc, 'rh',     timeidx=0)
    tc_3d   = getvar(nc, 'tc',     timeidx=0)
    ter     = getvar(nc, 'ter',    timeidx=0)

    # Microphysics process rates (kg/kg/s -> 1e-4 g kg-1 s-1). Variable names
    # in the wrfout files contain literal spaces, not underscores.
    dep_np  = np.array(nc.variables['SN DEP V'][0],  dtype=float) * 1e7
    coll_np = np.array(nc.variables['SN COLL C'][0], dtype=float) * 1e7

    # Hydrometeor mixing ratios (kg/kg -> g/kg). Cloud ice (QICE) is combined
    # with cloud water (QCLOUD) so they are contoured together as one field.
    qcloud_np = np.array(nc.variables['QCLOUD'][0], dtype=float) * 1000.0
    qice_np   = np.array(nc.variables['QICE'][0],   dtype=float) * 1000.0
    qcloud_np = qcloud_np + qice_np
    qvapor_np = np.array(nc.variables['QVAPOR'][0], dtype=float) * 1000.0
    qrain_np  = np.array(nc.variables['QRAIN'][0],  dtype=float) * 1000.0
    qsnow_np  = np.array(nc.variables['QSNOW'][0],  dtype=float) * 1000.0
    qgraup_np = np.array(nc.variables['QGRAUP'][0], dtype=float) * 1000.0

    _dims, _coords = z_3d.dims, z_3d.coords

    def _to_da(arr, desc, units):
        return xr.DataArray(arr, dims=_dims, coords=_coords,
                             attrs={'units': units, 'description': desc})

    dep_3d    = _to_da(dep_np,    'Snow deposition/sublimation rate',              '1e-4 g kg-1 s-1')
    coll_3d   = _to_da(coll_np,   'Snow collection of cloud water (accretion) rate', '1e-4 g kg-1 s-1')
    qcloud_3d = _to_da(qcloud_np, 'Cloud water + cloud ice mixing ratio',          'g kg-1')
    qsnow_3d  = _to_da(qsnow_np,  'Snow mixing ratio',                             'g kg-1')
    qgraup_3d = _to_da(qgraup_np, 'Graupel mixing ratio',                          'g kg-1')
    qrain_3d  = _to_da(qrain_np,  'Rain mixing ratio',                             'g kg-1')
    qvapor_3d = _to_da(qvapor_np, 'Water vapor mixing ratio',                      'g kg-1')

    xs_by_cs = {}
    for cs_key, cs in cross_sections.items():
        _xs_kw = dict(wrfin=nc, start_point=cs['start'], end_point=cs['end'],
                      latlon=True, levels=XS_LEVELS)
        xw    = xs_to_np(vertcross(wa_3d,   z_3d, **_xs_kw))
        xeth  = xs_to_np(vertcross(eth_3d,  z_3d, **_xs_kw))
        xrh   = xs_to_np(vertcross(rh_3d,   z_3d, **_xs_kw))
        xtc   = xs_to_np(vertcross(tc_3d,   z_3d, **_xs_kw))
        xu    = xs_to_np(vertcross(ua_3d,   z_3d, **_xs_kw))
        xv    = xs_to_np(vertcross(va_3d,   z_3d, **_xs_kw))

        e_x, e_y = along_line_unit_vector(cs)
        x_wspd   = xu * e_x + xv * e_y  # in-plane (along cross section) wind speed

        # RH with respect to ice, from RH (water) scaled by the ratio of
        # saturation vapor pressure over water to over ice (Magnus formulas)
        es_water = 6.112 * np.exp(17.62 * xtc / (243.12 + xtc))
        es_ice   = 6.112 * np.exp(22.46 * xtc / (272.62 + xtc))
        xrhi     = xrh * es_water / es_ice

        xdep    = xs_to_np(vertcross(dep_3d,    z_3d, **_xs_kw))
        xcoll   = xs_to_np(vertcross(coll_3d,   z_3d, **_xs_kw))
        xqcloud = xs_to_np(vertcross(qcloud_3d, z_3d, **_xs_kw))
        xqsnow  = xs_to_np(vertcross(qsnow_3d,  z_3d, **_xs_kw))
        xqgraup = xs_to_np(vertcross(qgraup_3d, z_3d, **_xs_kw))
        xqrain  = xs_to_np(vertcross(qrain_3d,  z_3d, **_xs_kw))
        xqvapor = xs_to_np(vertcross(qvapor_3d, z_3d, **_xs_kw))

        # Terrain profile along the cross-section line (m), same horizontal
        # sampling as vertcross
        ter_line = xs_to_np(interpline(ter, wrfin=nc, start_point=cs['start'],
                                       end_point=cs['end'], latlon=True))

        xs_by_cs[cs_key] = dict(
            ter_line=ter_line,
            cs_d=dict(xw=xw, xeth=xeth, xrh=xrh, xrhi=xrhi, x_wspd=x_wspd,
                      xdep=xdep, xcoll=xcoll, xqcloud=xqcloud,
                      xqsnow=xqsnow, xqgraup=xqgraup, xqrain=xqrain,
                      xqvapor=xqvapor))

    nc.close()
    return dict(xs=xs_by_cs)


def average_data(run, t_strs, cross_sections):
    """Loads every timestep in t_strs for one run and averages every
    cross-section field across time. The static terrain profile (ter_line)
    is identical at every timestep, so it is taken from the first
    successfully loaded timestep."""
    mean = None
    n    = 0
    for t_str in t_strs:
        try:
            d = load_data(run, t_str, cross_sections)
        except FileNotFoundError as e:
            print(f'    skipping {t_str}: {e}')
            continue

        if mean is None:
            mean = d
        else:
            for cs_key in mean['xs']:
                for field in mean['xs'][cs_key]['cs_d']:
                    mean['xs'][cs_key]['cs_d'][field] += d['xs'][cs_key]['cs_d'][field]
        n += 1

    if n == 0:
        raise FileNotFoundError(f'No timesteps found for run {run} in {t_strs[0]} - {t_strs[-1]}')

    for cs_key in mean['xs']:
        for field in mean['xs'][cs_key]['cs_d']:
            mean['xs'][cs_key]['cs_d'][field] /= n
    mean['n_times'] = n
    return mean


# ── Plotting ───────────────────────────────────────────────────────────────────
def make_figure(ref, cs_key, cross_sections, data_by_run, trajs_by_run):
    """One figure for a single cross section (cs_key), CNTRL | NOUP."""
    PANELS   = PANELS_FOR[cs_key]
    n_panels = len(PANELS)
    fig = plt.figure(figsize=(8 * n_panels, 15))
    gs  = gridspec.GridSpec(4, n_panels, left=0.07, right=0.90, top=0.92, bottom=0.045,
                             hspace=0.14, wspace=0.04)

    ax_w   = [fig.add_subplot(gs[0, gc]) for gc in range(n_panels)]
    ax_spd = [fig.add_subplot(gs[1, gc], sharex=ax_w[gc], sharey=ax_w[gc]) for gc in range(n_panels)]
    ax_mp  = [fig.add_subplot(gs[2, gc], sharex=ax_w[gc], sharey=ax_w[gc]) for gc in range(n_panels)]
    ax_qr  = [fig.add_subplot(gs[3, gc], sharex=ax_w[gc], sharey=ax_w[gc]) for gc in range(n_panels)]

    cf_w_ref   = None
    cf_spd_ref = None
    cf_dep_ref = None
    cf_qc_ref  = None

    for col, (cs_key, run_idx) in enumerate(PANELS):
        run       = RUNS[run_idx]
        run_label = RUN_LABELS[run_idx]
        cs        = cross_sections[cs_key]
        d         = data_by_run[run]
        xs        = d['xs'][cs_key]
        cs_d      = xs['cs_d']
        trajs     = trajs_by_run[run]
        # Only the leftmost column carries y-axis labels
        show_y    = col == 0

        dist_km = haversine_km(cs['lat0'], cs['lon0'], cs['lat1'], cs['lon1'])
        n_xs    = cs_d['xw'].shape[1]
        xs_dist = np.linspace(0, dist_km, n_xs)
        xs_z_km = XS_LEVELS / 1000.0
        XX, ZZ  = np.meshgrid(xs_dist, xs_z_km)
        ter_vals  = xs['ter_line']
        dist_axis = np.linspace(0, dist_km, len(ter_vals))

        # This run's trajectories at the cross section's release heights,
        # projected onto the section line: (s, z, color, time-mark mask)
        xs_trajs = [(*project_traj_onto_cs(t, cs, dist_km),
                     HEIGHT_CMAP(HEIGHT_NORM(release_height(t))), time_marks(t))
                    for t in trajs if release_height(t) in cs['xs_heights']]

        # Start (square) / end (circle) markers in the cross section's
        # release-height color (as on the Figure 9 plan view)
        # with a black edge, on the bottom axis (1 km MSL)
        cs_color    = HEIGHT_CMAP(HEIGHT_NORM(cs['z0']))
        XS_MARKER_Z = 1.0   # km MSL

        def _draw_terrain_and_markers(ax, zorder_fill=6, zorder_line=7, zorder_marker=10):
            ax.fill_between(dist_axis, ter_vals / 1000.0, 0, color='saddlebrown', zorder=zorder_fill)
            ax.plot(dist_axis, ter_vals / 1000.0, 'k-', lw=1.8, zorder=zorder_line)
            ax.plot(0,       XS_MARKER_Z, marker='s', color=cs_color, ms=8, mec='black', mew=1.3,
                    zorder=zorder_marker, clip_on=False)
            ax.plot(dist_km, XS_MARKER_Z, marker='o', color=cs_color, ms=8, mec='black', mew=1.3,
                    zorder=zorder_marker, clip_on=False)
            # Trajectory release point
            ax.axvline(cs['site_km'], color='black', linestyle='--', lw=1.5, zorder=11)

        def _draw_traj(ax, outline='white'):
            # outline='black' on the wind-speed row, where the orange
            # trajectories otherwise merge into the turbo fill
            for traj_s, traj_z, traj_color, mark in xs_trajs:
                ax.plot(traj_s, traj_z, color=traj_color, lw=2.8, zorder=12,
                        path_effects=[pe.withStroke(linewidth=4.5, foreground=outline)])
                ax.plot(traj_s[mark], traj_z[mark], linestyle='none', color=traj_color,
                        zorder=12.5, **TRAJ_MARKER)

        def _finish_xs_axes(ax, letter, is_bottom=False, label=run_label):
            ax.set_xlim(0, dist_km)
            ax.set_ylim(1, 6)
            ax.tick_params(labelsize=13)
            if show_y:
                ax.set_ylabel('Height (km MSL)', fontsize=13)
            else:
                ax.tick_params(labelleft=False)
            if is_bottom:
                ax.set_xlabel('Distance along cross section (km)', fontsize=13)
            else:
                ax.tick_params(labelbottom=False)
            ax.text(0.02, 0.98, f'({letter}) {label}',
                    transform=ax.transAxes, fontsize=11, fontweight='bold',
                    va='top', ha='left', bbox=LABEL_PROPS, zorder=130)

        # ── Cross section: w + theta-e (row 1) ──────────────────────────────
        axw = ax_w[col]
        axw.set_facecolor('gainsboro')

        cf_w = axw.contourf(XX, ZZ, cs_d['xw'], levels=W_LEVS, cmap=W_CMAP, extend='both')
        if cf_w_ref is None:
            cf_w_ref = cf_w

        eth_ct = axw.contour(XX, ZZ, cs_d['xeth'], levels=THETAE_LEVS,
                              colors='black', linewidths=1.6, zorder=9)
        eth_clbls = axw.clabel(eth_ct, levels=THETAE_LEVS[::2], fmt='%d', fontsize=11, inline=True)
        for txt in eth_clbls:
            txt.set_fontweight('bold')

        _draw_terrain_and_markers(axw)
        _draw_traj(axw)
        # The top row's label also names the cross section (formerly on the
        # removed plan-view row)
        _finish_xs_axes(axw, PANEL_LETTERS[col],
                        label=f'{run_label}')

        # ── Cross section: in-plane wind speed + RH/RHi (row 2) ─────────────
        axspd = ax_spd[col]
        axspd.set_facecolor('gainsboro')

        cf_spd = axspd.contourf(XX, ZZ, cs_d['x_wspd'], levels=WSPD_LEVS,
                                 cmap=WSPD_CMAP, extend='both')
        if cf_spd_ref is None:
            cf_spd_ref = cf_spd

        rh_ct = axspd.contour(XX, ZZ, cs_d['xrh'], levels=RH_LEVS,
                               colors='darkgreen', linewidths=1.8, zorder=8)
        rh_clbls = axspd.clabel(rh_ct, levels=RH_LEVS, fmt='%d', fontsize=11, inline=True)
        for txt in rh_clbls:
            txt.set_fontweight('bold')

        # Hatch where RH with respect to ice exceeds 100% (ice-supersaturated)
        axspd.contourf(XX, ZZ, cs_d['xrhi'], levels=[100, np.inf],
                        colors='none', hatches=['///'], zorder=9)

        _draw_terrain_and_markers(axspd)
        _draw_traj(axspd, outline='black')
        _finish_xs_axes(axspd, PANEL_LETTERS[n_panels + col])

        # ── Cross section: microphysics (row 3) ──────────────────────────────
        axmp = ax_mp[col]
        axmp.set_facecolor('gainsboro')

        cf_dep = axmp.contourf(XX, ZZ, cs_d['xdep'], levels=DEP_LEVS,
                                cmap='BrBG', norm=DEP_NORM, extend='both')
        if cf_dep_ref is None:
            cf_dep_ref = cf_dep

        # Accretion: strong blue, dashed — clear of the BrBG fill's brown/teal,
        # the black vapor contours, the plasma (violet-orange) trajectories,
        # and graupel's red in the row below
        axmp.contour(XX, ZZ, cs_d['xcoll'], levels=COLL_LEVS,
                     colors='#0047FF', linestyles='dashed', linewidths=2.2, zorder=8)

        # Water vapor mixing ratio — black contours every 0.5 g/kg, labeled
        # at integer values only
        qv_ct = axmp.contour(XX, ZZ, cs_d['xqvapor'], levels=QVAPOR_LEVS,
                              colors='black', linewidths=1.6, zorder=8)
        qv_label_levs = QVAPOR_LEVS[QVAPOR_LEVS == np.round(QVAPOR_LEVS)]
        qv_clbls = axmp.clabel(qv_ct, levels=qv_label_levs, fmt='%d', fontsize=11, inline=True)
        for txt in qv_clbls:
            txt.set_fontweight('bold')
            txt.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1))

        _draw_terrain_and_markers(axmp)
        _draw_traj(axmp)
        _finish_xs_axes(axmp, PANEL_LETTERS[2 * n_panels + col])

        # ── Cross section: hydrometeor mixing ratios (row 4) ────────────────
        axqr = ax_qr[col]
        axqr.set_facecolor('gainsboro')

        cf_qc = axqr.contourf(XX, ZZ, cs_d['xqcloud'], levels=QCLOUD_LEVS,
                               cmap=QCLOUD_CMAP, extend='both')
        if cf_qc_ref is None:
            cf_qc_ref = cf_qc

        for species, levs, field in (
            ('snow',    QSNOW_LEVS,  cs_d['xqsnow']),
            ('graupel', QGRAUP_LEVS, cs_d['xqgraup']),
            ('rain',    QRAIN_LEVS,  cs_d['xqrain']),
        ):
            style = HYDRO_STYLE[species]
            ct = axqr.contour(XX, ZZ, field, levels=levs, colors=style['color'],
                               linestyles=style['linestyle'], linewidths=HYDRO_LW, zorder=5)
            # matplotlib >= 3.8 ContourSets take path effects directly; older
            # ones only through their per-level line collections
            if hasattr(ct, 'set_path_effects'):
                ct.set_path_effects(HYDRO_HALO)
            else:
                for coll in ct.collections:
                    coll.set_path_effects(HYDRO_HALO)
            # Snow labels in black (white text would vanish on the white label box)
            clbls = axqr.clabel(ct, fmt='%g', fontsize=11, inline=True,
                                colors='black' if species == 'snow' else None)
            for txt in clbls:
                txt.set_fontweight('bold')
                txt.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1))

        _draw_terrain_and_markers(axqr)
        _draw_traj(axqr)
        _finish_xs_axes(axqr, PANEL_LETTERS[3 * n_panels + col], is_bottom=True)

    # ── Colorbars ───────────────────────────────────────────────────────────────
    fig.canvas.draw()
    pos_w_left = ax_w[0].get_position()
    pos_w   = ax_w[-1].get_position()
    pos_spd = ax_spd[-1].get_position()
    pos_mp  = ax_mp[-1].get_position()
    pos_qr  = ax_qr[-1].get_position()

    # Trajectory release-height colorbar across the top of the w row
    cax_h = fig.add_axes([pos_w_left.x0, pos_w.y1 + 0.012,
                          pos_w.x1 - pos_w_left.x0, 0.008])
    sm = plt.cm.ScalarMappable(cmap=HEIGHT_CMAP, norm=HEIGHT_NORM)
    cb_h = fig.colorbar(sm, cax=cax_h, ticks=RELEASE_HEIGHTS, orientation='horizontal')
    cb_h.ax.xaxis.set_ticks_position('top')
    cb_h.ax.xaxis.set_label_position('top')
    cb_h.set_label(f'Trajectory release height (m MSL)', fontsize=13)
    cb_h.ax.tick_params(labelsize=11)

    # ── Legend for hydrometeor contour species — upper center of the last panel
    legend_handles = [
        Line2D([0], [0], color=HYDRO_STYLE[species]['color'],
               linestyle=HYDRO_STYLE[species]['linestyle'], lw=HYDRO_LW,
               path_effects=HYDRO_HALO, label={'snow': r'$q_s$', 'graupel': r'$q_g$', 'rain': r'$q_r$'}[species])
        for species in ('snow', 'graupel', 'rain')
    ]
    leg_qr = ax_qr[-1].legend(handles=legend_handles, loc='upper center', ncol=3, fontsize=13,
                              framealpha=0.9, edgecolor='black', fancybox=False)
    leg_qr.set_zorder(140)

    # ── Legend for the accretion contour — upper center of the last microphysics panel
    accr_handle = [Line2D([0], [0], color='#0047FF', linestyle='dashed', lw=2.2,
                          label='Accretion')]
    leg_mp = ax_mp[-1].legend(handles=accr_handle, loc='upper center', fontsize=13,
                              framealpha=0.9, edgecolor='black', fancybox=False)
    leg_mp.set_zorder(140)

    # w colorbar for the w cross-section row
    cax_w = fig.add_axes([pos_w.x1 + 0.015, pos_w.y0, 0.012, pos_w.y1 - pos_w.y0])
    cb_w = fig.colorbar(cf_w_ref, cax=cax_w, extend='both')
    cb_w.set_ticks(np.arange(-7, 7.1, 1))
    cb_w.set_label('Vertical velocity (m s$^{-1}$)', fontsize=13)
    cb_w.ax.tick_params(labelsize=11)

    # Wind speed colorbar for the in-plane wind speed row
    cax_spd = fig.add_axes([pos_spd.x1 + 0.015, pos_spd.y0, 0.012, pos_spd.y1 - pos_spd.y0])
    cb_spd = fig.colorbar(cf_spd_ref, cax=cax_spd, extend='both')
    cb_spd.set_ticks(np.arange(0, 36.01, 4))
    cb_spd.set_label('Wind speed (m s$^{-1}$)', fontsize=13)
    cb_spd.ax.tick_params(labelsize=11)

    # Deposition/sublimation colorbar for the microphysics row
    cax_mp = fig.add_axes([pos_mp.x1 + 0.015, pos_mp.y0, 0.012, pos_mp.y1 - pos_mp.y0])
    cb_mp = fig.colorbar(cf_dep_ref, cax=cax_mp, extend='both')
    cb_mp.set_label('Snow deposition/sublimation\n($\\times$10$^{-4}$ g kg$^{-1}$ s$^{-1}$)', fontsize=13)
    cb_mp.ax.tick_params(labelsize=11)

    # Cloud water mixing ratio colorbar for the mixing ratio row
    cax_qr = fig.add_axes([pos_qr.x1 + 0.015, pos_qr.y0, 0.012, pos_qr.y1 - pos_qr.y0])
    cb_qr = fig.colorbar(cf_qc_ref, cax=cax_qr, extend='both')
    cb_qr.set_label(r'$q_c$ (g kg$^{-1}$)', fontsize=13)
    cb_qr.ax.tick_params(labelsize=11)

    # ── Save ────────────────────────────────────────────────────────────────
    out_path = os.path.join(fig_dir, 'Fig_10.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(f'Saved: {out_path}')


# ── Main ───────────────────────────────────────────────────────────────────────
_t_strs = avg_window_times(TRAJ_TIME)
print(f'\nRelease time {TRAJ_TIME} (WRF fields averaged {_t_strs[0]} - {_t_strs[-1]}, '
      f'{len(_t_strs)} timesteps)')
_trajs_by_run = {}
for _run in RUNS:
    _, _trajs_by_run[_run] = load_trajectories(traj_file_for(_run), TRAJ_HEIGHTS)
if not _trajs_by_run[run1]:
    raise RuntimeError(f'No CNTRL trajectories at {TRAJ_TIME}; cannot build the cross section.')

_cross_sections = build_cross_sections(_trajs_by_run[run1])

_data_by_run = {}
for _run in RUNS:
    print(f'  averaging wrfout for run {_run}...')
    _data_by_run[_run] = average_data(_run, _t_strs, _cross_sections)
    print(f'    used {_data_by_run[_run]["n_times"]} of {len(_t_strs)} timesteps')
for _cs_key in CS_KEYS:
    make_figure(TRAJ_TIME, _cs_key, _cross_sections, _data_by_run, _trajs_by_run)
