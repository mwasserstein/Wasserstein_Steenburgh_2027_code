"""
Figure 13: Period 2 cross section (bent W -> NE)
================================================
Cross section along the bent line drawn in Figure 12, CNTRL (left) | NOUP
(right): (40.42656, -112.8) -> bend (40.42656, -111.91841) ->
(40.65547, -111.45). Every field is averaged over ALL times within Period 2
(T0-T1, 2100 UTC 23 Jan - 0400 UTC 24 Jan 2017, every TIME_FREQ).

Each leg of the bent section is a separate straight vertcross, and the legs
are joined along a distance-along-path x-axis. The in-plane wind is
projected onto each leg's own direction, and a dashed vertical line marks
the bend in every panel.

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
Row 4: cloud water + ice mixing ratio (contourf) + snow (white), graupel
       (bright red) and rain (lime) mixing ratio contours, each with a black
       halo + terrain fill.

Output: Fig/Fig_13.png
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

# Hydrometeor contour style, as in Figure 10: white snow, bright
# red graupel and lime rain, each with a black halo so they read against both
# the pale and dark parts of the YlGnBu fill.
HYDRO_STYLE = {
    'snow':    dict(color='white',   linestyle='solid'),
    'graupel': dict(color='#FF1A1A', linestyle='solid'),    # bright red
    'rain':    dict(color='#7FFF00', linestyle='solid'),    # lime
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

PANEL_LETTERS = list(string.ascii_lowercase[:8])    # 4 rows x 2 columns

# Publication panel-label style (white box, bold, upper-left)
LABEL_PROPS = dict(boxstyle='round', facecolor='white', alpha=0.8)

# ── Period 2 configuration ─────────────────────────────────────────────────────
T0        = '2017-01-23_21:00:00'
T1        = '2017-01-24_04:00:00'
TIME_FREQ = '2min'

# Period 2 cross section (same line as Figure 12): two straight legs,
# (lat0, lon0) -> bend (latb, lonb) -> (lat1, lon1).
CROSS_SECTIONS = {
    'bent_W_to_NE':       dict(lat0=40.42656, lon0=-112.8, latb=40.42656, lonb=-111.91841,
                               lat1=40.65547, lon1=-111.45),
}
CS_COLOR    = 'black'   # start/bend/end markers and bend line
XS_MARKER_Z = 1.0       # km MSL; start/end markers sit on the bottom axis


def cs_points(cs):
    """(lat, lon) vertices of a cross section: start, optional bend, end."""
    pts = [(cs['lat0'], cs['lon0'])]
    if 'latb' in cs:
        pts.append((cs['latb'], cs['lonb']))
    pts.append((cs['lat1'], cs['lon1']))
    return pts


# ── Settings ───────────────────────────────────────────────────────────────────
CS_NAME = 'bent_W_to_NE'   # cross section to plot

run1, run2 = 'CNTRL', 'NOUP'
RUNS = [run1, run2]
RUN_LABELS = ['CNTRL', 'NOUP']

print(f'Cross section (combined), period 2 time-mean ({CS_NAME}): '
      f'{run1} vs {run2}, {DOMAIN}')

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


def haversine_km(lat0, lon0, lat1, lon1):
    R    = 6371.0
    phi1 = np.radians(lat0)
    phi2 = np.radians(lat1)
    dphi = np.radians(lat1 - lat0)
    dlam = np.radians(lon1 - lon0)
    a    = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def along_line_unit_vector(lat0, lon0, lat1, lon1):
    """East/north unit vector (in map space) pointing from start to end of
    one straight leg, used to project ua/va onto the cross-section plane."""
    lat_mean = 0.5 * (lat0 + lat1)
    dx_east  = (lon1 - lon0) * 111.0 * np.cos(np.radians(lat_mean))
    dy_north = (lat1 - lat0) * 111.0
    norm     = np.hypot(dx_east, dy_north)
    return dx_east / norm, dy_north / norm


def join_legs(parts):
    """Concatenate per-leg arrays along the last (horizontal) axis, dropping
    each later leg's first column since it duplicates the previous leg's
    last point (the bend)."""
    return np.concatenate([parts[0]] + [p[..., 1:] for p in parts[1:]], axis=-1)


def leg_distances(n_per_leg, km_per_leg):
    """Distance along path (km) for joined legs, matching join_legs."""
    parts, offset = [], 0.0
    for n, km in zip(n_per_leg, km_per_leg):
        parts.append(offset + np.linspace(0, km, n))
        offset += km
    return join_legs(parts)


def sample_times(t_start, t_end, freq):
    ts0 = pd.Timestamp(t_start.replace('_', ' '))
    ts1 = pd.Timestamp(t_end.replace('_', ' '))
    return [ts.strftime('%Y-%m-%d_%H:%M:%S')
            for ts in pd.date_range(ts0, ts1, freq=freq)]


# ── WRF loading ────────────────────────────────────────────────────────────────
def load_data(run, t_str):
    """Cross-section fields along CS_NAME for one run/timestep, opening the
    wrfout file only once."""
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

    # One straight leg per pair of consecutive vertices (one leg unless the
    # section has a bend); every field is cross-sectioned per leg and joined.
    pts  = cs_points(CROSS_SECTIONS[CS_NAME])
    legs = list(zip(pts[:-1], pts[1:]))

    def _kw(a, b):
        return dict(wrfin=nc, start_point=CoordPair(lat=a[0], lon=a[1]),
                    end_point=CoordPair(lat=b[0], lon=b[1]), latlon=True, levels=XS_LEVELS)

    def _xs(field_3d):
        return join_legs([xs_to_np(vertcross(field_3d, z_3d, **_kw(a, b))) for a, b in legs])

    xw   = _xs(wa_3d)
    xeth = _xs(eth_3d)
    xrh  = _xs(rh_3d)
    xtc  = _xs(tc_3d)

    # In-plane (along cross section) wind speed, projected onto each leg's
    # own direction before joining
    wspd_parts, n_per_leg, km_per_leg = [], [], []
    for a, b in legs:
        xu = xs_to_np(vertcross(ua_3d, z_3d, **_kw(a, b)))
        xv = xs_to_np(vertcross(va_3d, z_3d, **_kw(a, b)))
        e_x, e_y = along_line_unit_vector(a[0], a[1], b[0], b[1])
        wspd_parts.append(xu * e_x + xv * e_y)
        n_per_leg.append(xu.shape[-1])
        km_per_leg.append(haversine_km(a[0], a[1], b[0], b[1]))
    x_wspd  = join_legs(wspd_parts)
    xs_dist = leg_distances(n_per_leg, km_per_leg)
    bend_km = list(np.cumsum(km_per_leg)[:-1])

    # RH with respect to ice, from RH (water) scaled by the ratio of
    # saturation vapor pressure over water to over ice (Magnus formulas)
    es_water = 6.112 * np.exp(17.62 * xtc / (243.12 + xtc))
    es_ice   = 6.112 * np.exp(22.46 * xtc / (272.62 + xtc))
    xrhi     = xrh * es_water / es_ice

    # Terrain profile along the path (m), same horizontal sampling as
    # vertcross, joined leg by leg
    ter_parts = [xs_to_np(interpline(ter, wrfin=nc,
                                     start_point=CoordPair(lat=a[0], lon=a[1]),
                                     end_point=CoordPair(lat=b[0], lon=b[1]), latlon=True))
                 for a, b in legs]
    ter_line = join_legs(ter_parts)
    ter_dist = leg_distances([len(p) for p in ter_parts], km_per_leg)

    cs_d = dict(xw=xw, xeth=xeth, xrh=xrh, xrhi=xrhi, x_wspd=x_wspd,
                xdep=_xs(dep_3d), xcoll=_xs(coll_3d), xqcloud=_xs(qcloud_3d),
                xqsnow=_xs(qsnow_3d), xqgraup=_xs(qgraup_3d), xqrain=_xs(qrain_3d),
                xqvapor=_xs(qvapor_3d))

    nc.close()
    return dict(ter_line=ter_line, ter_dist=ter_dist, xs_dist=xs_dist,
                bend_km=bend_km, cs_d=cs_d)


def average_data_over_period(run, t_strs):
    """Loads every timestep in t_strs for one run and averages every
    cross-section field across time. The static geometry/terrain fields are
    identical at every timestep, so they are taken from the first
    successfully loaded timestep."""
    mean = None
    n    = 0
    for t_str in t_strs:
        try:
            d = load_data(run, t_str)
        except FileNotFoundError as e:
            print(f'    skipping {t_str}: {e}')
            continue

        if mean is None:
            mean = d
        else:
            for field in mean['cs_d']:
                mean['cs_d'][field] += d['cs_d'][field]
        n += 1

    if n == 0:
        raise FileNotFoundError(f'No timesteps found for run {run} in {t_strs[0]} - {t_strs[-1]}')

    for field in mean['cs_d']:
        mean['cs_d'][field] /= n
    mean['n_times'] = n
    return mean


# ── Plotting ───────────────────────────────────────────────────────────────────
def make_figure(data_by_run):
    """One figure for CS_NAME, CNTRL | NOUP."""
    n_cols = len(RUNS)
    fig = plt.figure(figsize=(8 * n_cols, 15))
    gs  = gridspec.GridSpec(4, n_cols, left=0.07, right=0.90, top=0.92, bottom=0.045,
                             hspace=0.14, wspace=0.04)

    ax_w   = [fig.add_subplot(gs[0, c]) for c in range(n_cols)]
    ax_spd = [fig.add_subplot(gs[1, c], sharex=ax_w[c], sharey=ax_w[c]) for c in range(n_cols)]
    ax_mp  = [fig.add_subplot(gs[2, c], sharex=ax_w[c], sharey=ax_w[c]) for c in range(n_cols)]
    ax_qr  = [fig.add_subplot(gs[3, c], sharex=ax_w[c], sharey=ax_w[c]) for c in range(n_cols)]

    cf_w_ref   = None
    cf_spd_ref = None
    cf_dep_ref = None
    cf_qc_ref  = None

    for col, run in enumerate(RUNS):
        run_label = RUN_LABELS[col]
        d         = data_by_run[run]
        cs_d      = d['cs_d']
        # Only the leftmost column carries y-axis labels
        show_y    = col == 0

        # Distance along the (possibly bent) path, built leg by leg in load_data
        xs_dist   = d['xs_dist']
        dist_km   = xs_dist[-1]
        xs_z_km   = XS_LEVELS / 1000.0
        XX, ZZ    = np.meshgrid(xs_dist, xs_z_km)
        ter_vals  = d['ter_line']
        dist_axis = d['ter_dist']

        def _draw_terrain_and_markers(ax, zorder_fill=6, zorder_line=7, zorder_marker=10):
            ax.fill_between(dist_axis, ter_vals / 1000.0, 0, color='saddlebrown', zorder=zorder_fill)
            ax.plot(dist_axis, ter_vals / 1000.0, 'k-', lw=1.8, zorder=zorder_line)
            # Start (square) / end (circle) markers on the bottom axis, as on
            # the plan-view line in Figure 12
            ax.plot(0,       XS_MARKER_Z, marker='s', color=CS_COLOR, ms=8, mec='white', mew=1.3,
                    zorder=zorder_marker, clip_on=False)
            ax.plot(dist_km, XS_MARKER_Z, marker='o', color=CS_COLOR, ms=8, mec='white', mew=1.3,
                    zorder=zorder_marker, clip_on=False)
            # Dashed vertical line + diamond at each bend of a two-part section
            for _bk in d['bend_km']:
                ax.axvline(_bk, color=CS_COLOR, linestyle='--', lw=1.5, zorder=11)
                ax.plot(_bk, XS_MARKER_Z, marker='D', color=CS_COLOR, ms=7, mec='white', mew=1.3,
                        zorder=zorder_marker, clip_on=False)

        def _finish_xs_axes(ax, letter, is_bottom=False):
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
            ax.text(0.02, 0.98, f'({letter}) {run_label}',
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
        _finish_xs_axes(axw, PANEL_LETTERS[col])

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
        _finish_xs_axes(axspd, PANEL_LETTERS[n_cols + col])

        # ── Cross section: microphysics (row 3) ──────────────────────────────
        axmp = ax_mp[col]
        axmp.set_facecolor('gainsboro')

        cf_dep = axmp.contourf(XX, ZZ, cs_d['xdep'], levels=DEP_LEVS,
                                cmap='BrBG', norm=DEP_NORM, extend='both')
        if cf_dep_ref is None:
            cf_dep_ref = cf_dep

        # Accretion: strong blue, dashed — clear of the BrBG fill's brown/teal,
        # the black vapor contours, and graupel's red in the row below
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
        _finish_xs_axes(axmp, PANEL_LETTERS[2 * n_cols + col])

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
        _finish_xs_axes(axqr, PANEL_LETTERS[3 * n_cols + col], is_bottom=True)

    # ── Colorbars ───────────────────────────────────────────────────────────────
    fig.canvas.draw()
    pos_w   = ax_w[-1].get_position()
    pos_spd = ax_spd[-1].get_position()
    pos_mp  = ax_mp[-1].get_position()
    pos_qr  = ax_qr[-1].get_position()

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
    out_path = os.path.join(fig_dir, 'Fig_13.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(f'Saved: {out_path}')


print(f'Period 2: {T0} to {T1}  ({CS_NAME}, freq {TIME_FREQ})')
_t_strs = sample_times(T0, T1, TIME_FREQ)
_data_by_run = {}
for _run in RUNS:
    print(f'  averaging {len(_t_strs)} timesteps for run {_run}...')
    _data_by_run[_run] = average_data_over_period(_run, _t_strs)
    print(f'    used {_data_by_run[_run]["n_times"]} of {len(_t_strs)} timesteps')
make_figure(_data_by_run)
