"""
Figure 11: Period 1 snow growth and hydrometeor profiles (Wasatch box)
=====================================================================
Wasatch-box mean vertical profiles, 0300-0900 UTC 23 Jan 2017 (Period 1),
every 4 min, for CNTRL (top row) and NOUP (bottom row):

  Left column  - snow growth and melt tendencies (1e-4 g kg-1 s-1), with
                 accretion and deposition/sublimation shown as points every
                 0.5 km, and temperature/dewpoint (inset, top axis)
  Right column - hydrometeor mixing ratios: snow, rain, graupel, and cloud
                 water + ice (g kg-1), with a height AGL axis on the right

Tendency variables (Thompson microphysics):
  Growth - SN DEP V + SN COLL C + SN COLL I + SN COLL R - SN MULT I
  Melt   - SN MELT R  (negated -> snow loss)

Every field is first interpolated column-by-column to fixed 250-m MSL
levels (np.interp), then averaged over the box, so each point on a profile
is the quantity at that exact MSL height rather than a blend of the heights
a single model level spans over complex terrain. Levels below a column's
terrain are excluded. The shaded band marks heights between the mean and
maximum terrain elevation in the box.

Also prints the Wasatch-box melt profile, hydrometeor mixing ratio profiles,
and a comparison of the profile-maximum mixing ratios in CNTRL and NOUP.

Output: Fig/Fig_11.png
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.lines
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
from netCDF4 import Dataset
import wrf
from wrf import ALL_TIMES

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Publication-quality global style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.linewidth':   1.2,
    'axes.edgecolor':   '#333333',
    'xtick.direction':  'out',
    'ytick.direction':  'out',
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.major.width':1.0,
    'ytick.major.width':1.0,
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
})

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
run1_number = 'CNTRL'             # top row
run2_number = 'NOUP'              # bottom row
domain     = 3
metric_lbl = 'Mean'               # profile statistic (box mean)
start_time = pd.to_datetime('201701230300', format='%Y%m%d%H%M').to_pydatetime()
end_time   = pd.to_datetime('201701230900', format='%Y%m%d%H%M').to_pydatetime()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Directories containing the wrfout files for each simulation
WRF_DIRS = {
    'CNTRL': 'PATH/TO/DATA/CNTRL/',
    'NOUP':  'PATH/TO/DATA/NOUP/',
}

# Figures are written to Fig/ next to this script
Fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(Fig_dir, exist_ok=True)

start_time_WRF   = start_time.strftime('%Y-%m-%d_%H:%M:%S')
end_time_WRF     = end_time.strftime('%Y-%m-%d_%H:%M:%S')

# ---------------------------------------------------------------------------
# Regional box  (west_east_start, west_east_end, sn_start, sn_end)
# ---------------------------------------------------------------------------
Wasatch_box = (380, 460, 280, 370)   # same box as Figures 2 and 8

interval_freq = 4                       # minutes between the files used
files_skip    = int(interval_freq / 2)  # d03 output is every 2 minutes

# ---------------------------------------------------------------------------
# Fixed interpolation levels
# ---------------------------------------------------------------------------
# Every field is interpolated to these exact MSL heights before averaging,
# so the y-axis height is physically meaningful for every grid cell.
# Levels below a cell's terrain elevation → NaN (excluded from the mean).
FIXED_LEVELS = np.arange(500, 8001, 250).astype(float)   # 500, 750, …, 8000 m MSL
# box_profile() interpolates against FIXED_LEVELS (meters, to match ht_msl_r1/r2).
# Everything downstream that gets plotted uses the km version instead, so all
# height axes read in km rather than m.
FIXED_LEVELS_KM = FIXED_LEVELS / 1000.0

# ---------------------------------------------------------------------------
# Raw individual tendency variables needed from WRF output
# ---------------------------------------------------------------------------
GROWTH_VARS = ['SN DEP V', 'SN COLL C', 'SN COLL I', 'SN COLL R', 'SN MULT I']
MELT_VARS   = ['SN MELT R']
RAW_VARS    = GROWTH_VARS + MELT_VARS

# Hydrometeor mixing ratio variables (kg kg-1, loaded directly from WRF output)
HYDRO_VARS = ['QSNOW', 'QRAIN', 'QGRAUP', 'QCLOUD', 'QICE']

# ---------------------------------------------------------------------------
# Helper: subset data files to analysis window
# ---------------------------------------------------------------------------

def subset_files(data_files, t_start_str, t_end_str):
    idx_s = next(i for i, f in enumerate(data_files) if t_start_str in f)
    idx_e = next(i for i, f in enumerate(data_files) if t_end_str   in f)
    return data_files[idx_s:idx_e + 1:files_skip]


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_run_data(run_name):
    """Load snow growth tendency fields, hydrometeor mixing ratios, and height MSL."""
    wrf_p     = WRF_DIRS[run_name]
    all_files = sorted(glob.glob(wrf_p + f'*wrfout_d0{domain}*'))
    files     = subset_files(all_files, start_time_WRF, end_time_WRF)

    wrflist = [Dataset(f) for f in files]

    # Height above sea level (MSL)
    ht_msl = wrf.g_geoht.get_height(wrflist, msl=True, timeidx=ALL_TIMES)

    # Load each raw tendency variable then sum into grouped fields
    raw = {}
    for var_name in RAW_VARS:
        raw[var_name] = wrf.getvar(wrflist, var_name, timeidx=ALL_TIMES)

    fields = {
        # SN MULT I (Hallett-Mossop secondary ice production) consumes snow mass,
        # so it is negated to represent it as a snow loss process.
        'Growth': (sum(raw[v] for v in GROWTH_VARS if v != 'SN MULT I')
                   - raw['SN MULT I']),
        # Melt is negated so it appears as a negative (snow loss) quantity.
        'Melt':   -raw['SN MELT R'],
    }

    # Load hydrometeor mixing ratios (kg kg-1) directly from WRF output
    hydro = {}
    for var_name in HYDRO_VARS:
        hydro[var_name] = wrf.getvar(wrflist, var_name, timeidx=ALL_TIMES)

    # Temperature and dewpoint in Celsius
    temp_c = wrf.getvar(wrflist, 'tc', timeidx=ALL_TIMES)
    dewp_c = wrf.getvar(wrflist, 'td', timeidx=ALL_TIMES)

    return fields, raw, hydro, temp_c, dewp_c, ht_msl, files


print('Loading WRF data...')
fields_r1, raw_r1, hydro_r1, temp_r1, dewp_r1, ht_msl_r1, data_files_r1 = load_run_data(run1_number)
fields_r2, raw_r2, hydro_r2, temp_r2, dewp_r2, ht_msl_r2, data_files_r2 = load_run_data(run2_number)

# Terrain height for each run — used to offset the right-side AGL axis
def _load_terrain_height(data_files):
    with Dataset(data_files[0]) as _ds:
        return _ds.variables['HGT'][0]

_hgt_r1 = _load_terrain_height(data_files_r1)
_hgt_r2 = _load_terrain_height(data_files_r2)

# Mean surface elevation (m MSL) of the Wasatch box — used to offset the
# right-side AGL axis on each row.
def _mean_sfc_elev(hgt, box):
    we_s, we_e, sn_s, sn_e = box
    return float(np.nanmean(hgt[sn_s:sn_e, we_s:we_e]))

z_sfc_r1 = _mean_sfc_elev(_hgt_r1, Wasatch_box)
z_sfc_r2 = _mean_sfc_elev(_hgt_r2, Wasatch_box)
# km versions — everything plotted below uses km, so heights read in km.
z_sfc_r1_km = z_sfc_r1 / 1000.0
z_sfc_r2_km = z_sfc_r2 / 1000.0

# Maximum terrain elevation in the box — above this height, every column in
# the box is above ground (no partial/masked contributions).
def _max_sfc_elev(hgt, box):
    we_s, we_e, sn_s, sn_e = box
    return float(np.nanmax(hgt[sn_s:sn_e, we_s:we_e]))

z_max_r1_km = _max_sfc_elev(_hgt_r1, Wasatch_box) / 1000.0
z_max_r2_km = _max_sfc_elev(_hgt_r2, Wasatch_box) / 1000.0


# ---------------------------------------------------------------------------
# Core profile function — interpolate to fixed levels, then reduce
# ---------------------------------------------------------------------------

def box_profile(field, ht, box):
    """Interpolate field to FIXED_LEVELS within box, then average.

    For each (time, y, x) column, np.interp linearly interpolates the
    vertical profile of `field` onto FIXED_LEVELS using the corresponding
    MSL height column.  Levels below the local terrain height are set to NaN
    and excluded from the mean, so the y-axis height is exact for every
    contributing column.

    Returns a 1-D numpy array of length len(FIXED_LEVELS).
    """
    we_s, we_e, sn_s, sn_e = box
    f = np.array(field.isel(south_north=slice(sn_s, sn_e),
                            west_east=slice(we_s, we_e)))   # (T, Z, Y, X)
    h = np.array(ht.isel(south_north=slice(sn_s, sn_e),
                          west_east=slice(we_s, we_e)))     # (T, Z, Y, X)

    nT, nZ, nY, nX = f.shape
    nL = len(FIXED_LEVELS)

    # Flatten time and spatial dims → (N, Z)  where N = T * Y * X
    f_cols = f.transpose(0, 2, 3, 1).reshape(-1, nZ)
    h_cols = h.transpose(0, 2, 3, 1).reshape(-1, nZ)

    # Interpolate each column; left=nan masks levels below terrain
    out = np.full((len(f_cols), nL), np.nan)
    for i, (fc, hc) in enumerate(zip(f_cols, h_cols)):
        out[i] = np.interp(FIXED_LEVELS, hc, fc, left=np.nan, right=np.nan)

    return np.nanmean(out, axis=0)         # (nL,)


print('Interpolating profiles to fixed levels...')

def compute_run_profiles(fields, hydro, temp, dewp, ht_msl):
    """Compute Wasatch-box profiles (Growth/Melt, hydrometeors, temperature, dewpoint) for one run."""
    means = {}   # means[key] = profile array, length FIXED_LEVELS
    for var_name in fields:
        means[var_name] = box_profile(fields[var_name], ht_msl, Wasatch_box)

    hydro_means = {}
    for var_name in HYDRO_VARS:
        hydro_means[var_name] = box_profile(hydro[var_name], ht_msl, Wasatch_box)
    # QICE and QCLOUD combined into a single variable for plotting
    hydro_means['QICE_QCLOUD'] = hydro_means['QICE'] + hydro_means['QCLOUD']

    temp_prof = box_profile(temp, ht_msl, Wasatch_box)
    dewp_prof = box_profile(dewp, ht_msl, Wasatch_box)

    return means, hydro_means, temp_prof, dewp_prof

means_r1, hydro_means_r1, temp_prof_r1, dewp_prof_r1 = compute_run_profiles(fields_r1, hydro_r1, temp_r1, dewp_r1, ht_msl_r1)
means_r2, hydro_means_r2, temp_prof_r2, dewp_prof_r2 = compute_run_profiles(fields_r2, hydro_r2, temp_r2, dewp_r2, ht_msl_r2)

# Scale factors
SCALE       = 1e7    # tendency:      kg kg-1 s-1  → 1e-4 g kg-1 s-1
HYDRO_SCALE = 1e3    # mixing ratio:  kg kg-1      → g kg-1

# Print melt profiles for both runs
print(f'\n--- Melt Profile (Run {run1_number}) ---')
print(f'{"Height (m)":>12}  {"Melt (1e-4 g kg-1 s-1)":>24}')
for z, v in zip(FIXED_LEVELS, means_r1['Melt']):
    print(f'{z:12.1f}  {v * SCALE:24.6f}')
print(f'\n--- Melt Profile (Run {run2_number}) ---')
print(f'{"Height (m)":>12}  {"Melt (1e-4 g kg-1 s-1)":>24}')
for z, v in zip(FIXED_LEVELS, means_r2['Melt']):
    print(f'{z:12.1f}  {v * SCALE:24.6f}')
print()

# ---------------------------------------------------------------------------
# Print hydrometeor mixing ratio tables (g kg-1) as a function of height
# ---------------------------------------------------------------------------
MIXING_RATIO_VARS = ['QSNOW', 'QRAIN', 'QGRAUP', 'QICE', 'QCLOUD']

RED, BLUE, RESET = '\033[91m', '\033[94m', '\033[0m'   # ANSI terminal colors

def print_mixing_ratio_table(run_number, hydro_means):
    """Print mixing ratios vs height; each column's max in red, min in blue."""
    cols = {v: hydro_means[v] * HYDRO_SCALE for v in MIXING_RATIO_VARS}
    # Row index of each column's max/min (NaN-safe; None if column is all NaN)
    i_max = {v: (np.nanargmax(a) if np.any(np.isfinite(a)) else None) for v, a in cols.items()}
    i_min = {v: (np.nanargmin(a) if np.any(np.isfinite(a)) else None) for v, a in cols.items()}

    # Format manually: ANSI codes would throw off pandas' column alignment
    w = 12
    print(f'\n--- Mixing Ratio Profile, g kg-1 (Run {run_number}) ---')
    print(f'{"Height (m)":>12}' + ''.join(f'{v:>{w}}' for v in MIXING_RATIO_VARS))
    for i, z in enumerate(FIXED_LEVELS):
        row = f'{z:12.1f}'
        for v in MIXING_RATIO_VARS:
            cell = f'{cols[v][i]:{w}.6f}'
            if i == i_max[v]:
                cell = f'{RED}{cell}{RESET}'
            elif i == i_min[v]:
                cell = f'{BLUE}{cell}{RESET}'
            row += cell
        print(row)

print_mixing_ratio_table(run1_number, hydro_means_r1)
print_mixing_ratio_table(run2_number, hydro_means_r2)
print()

# ---------------------------------------------------------------------------
# Compare profile-maximum mixing ratios between runs (run1 = CNTRL, run2 = NOUP)
#   NOUP→CNTRL: CNTRL − NOUP, percent relative to NOUP
#   CNTRL→NOUP: NOUP − CNTRL, percent relative to CNTRL
# ---------------------------------------------------------------------------
def _pct(diff, base):
    return diff / base * 100 if base != 0 else np.nan

print(f'\n--- Max Mixing Ratio Comparison, g kg-1 '
      f'(CNTRL = Run {run1_number}, NOUP = Run {run2_number}) ---')
print(f'{"Species":>8}{"CNTRL max":>12}{"z (m)":>9}{"NOUP max":>12}{"z (m)":>9}'
      f'{"NOUP→CNTRL":>13}{"%":>9}{"CNTRL→NOUP":>13}{"%":>9}')
for v in MIXING_RATIO_VARS:
    a_c = hydro_means_r1[v] * HYDRO_SCALE
    a_n = hydro_means_r2[v] * HYDRO_SCALE
    if not (np.any(np.isfinite(a_c)) and np.any(np.isfinite(a_n))):
        print(f'{v:>8}  (all NaN)')
        continue
    ic, i_n = np.nanargmax(a_c), np.nanargmax(a_n)
    mc, mn = a_c[ic], a_n[i_n]
    d_n2c, d_c2n = mc - mn, mn - mc
    print(f'{v:>8}{mc:12.6f}{FIXED_LEVELS[ic]:9.0f}{mn:12.6f}{FIXED_LEVELS[i_n]:9.0f}'
          f'{d_n2c:13.6f}{_pct(d_n2c, mn):8.1f}%{d_c2n:13.6f}{_pct(d_c2n, mc):8.1f}%')
print()

# ---------------------------------------------------------------------------
# Colors — Wong colorblind-safe palette throughout
# ---------------------------------------------------------------------------

# One color per grouped tendency variable
VAR_COLORS = {
    'Growth': '#009E73',   # bluish green
    'Melt':   '#D55E00',   # vermillion
}

# Hydrometeor mixing ratio colors (also from Wong palette)
HYDRO_COLORS = {
    'QSNOW':      '#0072B2',   # blue
    'QRAIN':      '#E69F00',   # orange/amber
    'QGRAUP':     '#CC79A7',   # reddish purple
    'QCLOUD':     '#56B4E9',   # sky blue
    'QICE':       '#009E73',   # bluish green
    'QICE_QCLOUD':'#56B4E9',   # sky blue — combined ice + cloud
}
HYDRO_LABELS = {
    'QSNOW':      r'$q_{s}$',
    'QRAIN':      r'$q_{r}$',
    'QGRAUP':     r'$q_{g}$',
    'QCLOUD':     r'$q_{c}$',
    'QICE':       r'$q_{i}$',
    'QICE_QCLOUD':r'$q_{c}$',
}
# QICE and QCLOUD are combined into one variable (QICE_QCLOUD) for plotting;
# their individual entries are dropped from the plotted set.
HYDRO_PLOT_ORDER = [v for v in HYDRO_VARS if v not in ('QICE', 'QCLOUD')] + ['QICE_QCLOUD']

# Individual tendency variables to show as scatter points
# label → (raw_var_name, color, marker, neg_color)
# neg_color: if not None, points where the value is negative are drawn in this
#            color instead (e.g. sublimation switches from growth green to reddish
#            purple when it represents a snow-loss process).
SCATTER_CFG = {
    # Same color as the Growth line — these are growth sub-components.
    # Accretion is always a gain, so no neg_color needed.
    'Accretion':               ('SN COLL C', VAR_COLORS['Growth'], 's', None),
    # Deposition (positive) = bluish green; sublimation (negative) = reddish purple
    # (Wong palette), distinct from melt vermillion since it is a different loss process.
    'Sublimation/Deposition':  ('SN DEP V',  VAR_COLORS['Growth'], '^', '#CC79A7'),
}

for label, (raw_var, color, marker, _neg) in SCATTER_CFG.items():
    means_r1[label] = box_profile(raw_r1[raw_var], ht_msl_r1, Wasatch_box)
    means_r2[label] = box_profile(raw_r2[raw_var], ht_msl_r2, Wasatch_box)


def _scatter_500m(ax, data, z, color, marker, label=None, neg_color=None):
    """Plot scatter points at every 0.5 km in the height array.

    If neg_color is provided, points where data < 0 are drawn in neg_color
    and positive points in color, so the sign is visually distinct.
    """
    targets = np.arange(0.5, 8.01, 0.5)
    idx = np.array([np.argmin(np.abs(z - t)) for t in targets])
    vals = data[idx] * SCALE
    if neg_color is None:
        ax.scatter(vals, z[idx], color=color, marker=marker,
                   s=45, zorder=5, label=label, edgecolors='black', linewidths=0.5)
    else:
        pos = vals >= 0
        neg = ~pos
        if pos.any():
            ax.scatter(vals[pos], z[idx][pos], color=color, marker=marker,
                       s=80, zorder=5, label=label, edgecolors='black', linewidths=0.5)
        if neg.any():
            # label=None so negative points don't create a duplicate legend entry
            ax.scatter(vals[neg], z[idx][neg], color=neg_color, marker=marker,
                       s=80, zorder=5, label=None, edgecolors='black', linewidths=0.5)

# ---------------------------------------------------------------------------
# Plot — 2×2 grid (Wasatch Range only)
#   Col 1: Growth & Melt       Col 2: Hydrometeors
#   Row 1: Run 1                Row 2: Run 2
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 12), facecolor='white', sharex='col')
ax_r1_gro, ax_r1_hyd = axes[0]
ax_r2_gro, ax_r2_hyd = axes[1]

# (row label, means dict, hydro_means dict, temp profile, dewp profile, z_sfc, z_max)
RUN_CFG = [
    ('CNTRL', means_r1, hydro_means_r1, temp_prof_r1, dewp_prof_r1, z_sfc_r1_km, z_max_r1_km),
    ('NOUP',  means_r2, hydro_means_r2, temp_prof_r2, dewp_prof_r2, z_sfc_r2_km, z_max_r2_km),
]


def _style_ax(ax, ymin, xlabel=True):
    """Style a tendency panel (col 1). ymin is the lower y limit in km MSL."""
    ax.axvline(0, color='black', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.5, color='gray', zorder=0)
    ax.set_ylim(ymin, 8.0)
    ax.set_xlim(-2.5, 4.25)
    ax.set_xticks(np.arange(-2, 4.1, 1))
    ax.tick_params(axis='both', labelsize=10, length=5, width=1.0)
    if xlabel:
        ax.set_xlabel(f'{metric_lbl} Tendency ($\\times$10$^{{-4}}$ g kg$^{{-1}}$ s$^{{-1}}$)',
                      fontsize=11, labelpad=6)


def _style_ax_hydro(ax, ymin, xlabel=True):
    """Style a hydrometeor mixing ratio panel (col 2). ymin is the lower y limit in km MSL."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.5, color='gray', zorder=0)
    ax.set_ylim(ymin, 8.0)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.tick_params(axis='both', labelsize=10, length=5, width=1.0)
    if xlabel:
        ax.set_xlabel(f'{metric_lbl} Mixing Ratio (g kg$^{{-1}}$)',
                      fontsize=11, labelpad=6)

def _add_agl_axis(ax, z_sfc):
    """Add a right-side y-axis showing height AGL on the rightmost panel of a row.

    z_sfc is the mean terrain elevation (km MSL) for that row's region.
    The AGL limits are derived by shifting the MSL limits by z_sfc.
    """
    ax2 = ax.twinx()
    ymin, ymax = ax.get_ylim()
    ax2.set_ylim(ymin - z_sfc, ymax - z_sfc)
    ax2.set_ylabel('Height (km AGL)', fontsize=11, labelpad=6)
    ax2.tick_params(axis='y', labelsize=10, length=5, width=1.0, direction='out')
    ax2.spines['top'].set_visible(False)
    return ax2


TEMP_COLOR = '#D62728'   # red — temperature axis
DEWP_COLOR = '#2CA02C'   # green — dewpoint axis
SURFACE_COLOR = 'black'   # terrain reference line
PARTIAL_TERRAIN_COLOR = 'bisque'   # shading between mean and max terrain in the box


def _add_temp_axis(ax, temp_prof, dewp_prof, z):
    """Plot temperature and dewpoint in the left 25% of the panel using an inset axes.

    The inset has a transparent background so underlying tendency lines remain
    visible.  Its x-axis (temperature/dewpoint, °C) appears at the top of the
    inset only.
    """
    ymin, ymax = ax.get_ylim()
    # Inset covers the left 25% of the panel, full height
    ax_t = ax.inset_axes([0, 0, 0.25, 1.0])
    ax_t.plot(temp_prof, z, color=TEMP_COLOR, linewidth=1.8,
              linestyle='--', alpha=0.85, label='Temperature')
    ax_t.plot(dewp_prof, z, color=DEWP_COLOR, linewidth=1.8,
              linestyle='--', alpha=0.85, label='Dewpoint')
    ax_t.axvline(0, color=TEMP_COLOR, linewidth=0.8, linestyle=':', alpha=0.5)
    ax_t.set_ylim(ymin, ymax)
    ax_t.patch.set_visible(False)   # transparent background
    ax_t.yaxis.set_visible(False)
    # Move x-axis to top
    ax_t.xaxis.set_label_position('top')
    ax_t.xaxis.tick_top()
    # Build a two-color axis label so "Temperature" matches the temperature
    # line color and "Dewpoint" matches the dewpoint line color.
    label_parts = [
        TextArea('Temperature', textprops=dict(color=TEMP_COLOR, fontsize=10)),
        TextArea(' / ', textprops=dict(color='#333333', fontsize=10)),
        TextArea('Dewpoint', textprops=dict(color=DEWP_COLOR, fontsize=10)),
        TextArea(' (°C)', textprops=dict(color='#333333', fontsize=10)),
    ]
    label_box = HPacker(children=label_parts, align='center', pad=0, sep=0)
    # Anchor at the top edge of the inset (axes fraction) and offset by a
    # small, fixed point distance — mirrors how a normal xlabel(labelpad=...)
    # is placed, so it doesn't blow up the figure's tight-layout bbox the way
    # a large axes-fraction offset does.
    ab = AnnotationBbox(label_box, (0.5, 1.0), xycoords='axes fraction',
                        xybox=(0, 20), boxcoords='offset points',
                        box_alignment=(0.5, 0), frameon=False, annotation_clip=False)
    ax_t.add_artist(ab)
    ax_t.tick_params(axis='x', colors='#333333', labelsize=9,
                     direction='out', length=4, width=1.0)
    ax_t.spines['top'].set_edgecolor('#333333')
    for spine in ('bottom', 'left', 'right'):
        ax_t.spines[spine].set_visible(False)
    return ax_t


# ── Left column: Growth & Melt ────────────────────────────────────────────
for ax, (run_title, means, hydro_means, temp_prof, dewp_prof, z_sfc, z_max), letter in zip(
        [ax_r1_gro, ax_r2_gro], RUN_CFG, ['(a)', '(c)']):
    for var_name in ('Growth', 'Melt'):
        ax.plot(means[var_name] * SCALE, FIXED_LEVELS_KM,
                color=VAR_COLORS[var_name], linewidth=2.8)
    for label, (_, color, marker, neg_color) in SCATTER_CFG.items():
        _scatter_500m(ax, means[label], FIXED_LEVELS_KM,
                      color, marker, neg_color=neg_color)
    _style_ax(ax, ymin=z_sfc, xlabel=(ax is ax_r2_gro))
    _add_temp_axis(ax, temp_prof, dewp_prof, FIXED_LEVELS_KM)
    # Above z_max, every column in the box is above ground — shade the
    # partial-terrain band between the mean and max box elevations.
    ax.axhspan(z_sfc, z_max, facecolor=PARTIAL_TERRAIN_COLOR, alpha=1, zorder=0.5)
    ax.axhline(z_max, color=SURFACE_COLOR, linewidth=2.6, zorder=4)
    ax.set_title(f'{letter} {run_title}', fontsize=12, y=1.01)

# Legend on all growth/melt panels.
# For entries with a neg_color (Sublimation/Deposition), add two legend items:
# one for the positive (deposition, growth color) and one for the negative
# (sublimation, loss color).
gro_handles = [
    matplotlib.lines.Line2D([], [], color=VAR_COLORS[v], linewidth=2.8, label=v)
    for v in ('Growth', 'Melt')
]
for label, (_, color, marker, neg_color) in SCATTER_CFG.items():
    if neg_color is None:
        gro_handles.append(
            matplotlib.lines.Line2D([], [], color=color, marker=marker,
                                    linestyle='None', markersize=7, label=label))
    else:
        gro_handles.append(
            matplotlib.lines.Line2D([], [], color=color, marker=marker,
                                    linestyle='None', markersize=7, label='Deposition'))
        gro_handles.append(
            matplotlib.lines.Line2D([], [], color=neg_color, marker=marker,
                                    linestyle='None', markersize=7, label='Sublimation'))
for ax in (ax_r1_gro, ax_r2_gro):
    ax.legend(handles=gro_handles, loc='upper right', fontsize=9, frameon=True)

# ── Right column: Hydrometeor mixing ratios ───────────────────────────────
for ax, (run_title, means, hydro_means, temp_prof, dewp_prof, z_sfc, z_max), letter in zip(
        [ax_r1_hyd, ax_r2_hyd], RUN_CFG, ['(b)', '(d)']):
    for var_name in HYDRO_PLOT_ORDER:
        ax.plot(hydro_means[var_name] * HYDRO_SCALE, FIXED_LEVELS_KM,
                color=HYDRO_COLORS[var_name], linewidth=2.8,
                linestyle='-', label=HYDRO_LABELS[var_name])
    _style_ax_hydro(ax, ymin=z_sfc, xlabel=(ax is ax_r2_hyd))
    ax.axhspan(z_sfc, z_max, facecolor=PARTIAL_TERRAIN_COLOR, alpha=1, zorder=0.5)
    ax.axhline(z_max, color=SURFACE_COLOR, linewidth=2.6, zorder=4)
    ax.set_title(f'{letter} {run_title}', fontsize=12, y=1.01)

# Legend on all hydrometeor panels
hyd_handles = [
    matplotlib.lines.Line2D([], [], color=HYDRO_COLORS[v], linewidth=2.8,
                            linestyle='-', label=HYDRO_LABELS[v])
    for v in HYDRO_PLOT_ORDER
]
for ax in (ax_r1_hyd, ax_r2_hyd):
    ax.legend(handles=hyd_handles, loc='upper right', fontsize=9, frameon=True)

# Y-axis labels on left column only (MSL, left side)
ax_r1_gro.set_ylabel('Height (km MSL)', fontsize=12, labelpad=6)
ax_r2_gro.set_ylabel('Height (km MSL)', fontsize=12, labelpad=6)

# AGL axis on the right side of each row's rightmost panel
_add_agl_axis(ax_r1_hyd, z_sfc_r1_km)
_add_agl_axis(ax_r2_hyd, z_sfc_r2_km)

# tight_layout() misjudges the spacing here: the temperature/dewpoint inset
# annotation (annotation_clip=False) only sits on the left column, and
# tight_layout's auto-estimate from that asymmetry blows out hspace/wspace.
# Fixed margins avoid that.
fig.subplots_adjust(hspace=0.12, wspace=0.08, top=0.93, bottom=0.06, left=0.07, right=0.93)

save_path = os.path.join(Fig_dir, 'Fig_11.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f'Done. Figure saved to {save_path}')
