"""
Figure 7: WRF (CNTRL) precipitation validation
==============================================
  (a) / (b)  WRF d03 accumulated precipitation for the pre-trough
             (Period 1) and post-trough (Period 2) periods, with terrain
             contours, the Wasatch analysis box (dashed), and observed
             station totals from the Synoptic Data API (numbers in boxes
             colored on the same colormap; Alta Collins, CLN, outlined thick)
  (c)        Simulated vs observed accumulated precipitation at Alta
             Collins (CLN; lines, right axis) and hourly precipitation
             (bars, left axis), with both periods shaded
Period 1: 23 Jan 2017 03 UTC - 23 Jan 2017 09 UTC
Period 2: 23 Jan 2017 21 UTC - 24 Jan 2017 04 UTC

Station data come from the Synoptic Data API
(https://docs.synopticdata.com/services/); set the SYNOPTIC_TOKEN
environment variable to your API token. Only stations marked USE in
data/SWIVT_precip_QC_summary.csv are plotted on the maps, thinned so no two
are closer than THIN_KM (the wetter station of a close pair is kept; CLN is
always kept).

Output: Fig/Fig_07.png
"""

import os
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import numpy as np
from netCDF4 import Dataset
import wrf
import glob
import pandas as pd
from datetime import datetime

import urllib.request as req
import json

###########################
##### WRF setup       #####
###########################
# Directory containing the CNTRL simulation's wrfout files
WRF_path = 'PATH/TO/DATA/CNTRL/'
domain   = 3

# Minimum spacing (km) between plotted stations
THIN_KM = 3.0

############################
## Synoptic API            ##
############################
API_ROOT  = "https://api.synopticdata.com/v2/"
API_TOKEN = os.environ.get('SYNOPTIC_TOKEN', '')
if not API_TOKEN:
    raise RuntimeError('Set the SYNOPTIC_TOKEN environment variable to your Synoptic API token')

############################
## Hardcoded time periods  ##
############################
# (YYYYMMDDHHmm strings used directly in the API request)
PERIODS = [
    {'time_start': '201701230300', 'time_end': '201701230900'},
    {'time_start': '201701232100', 'time_end': '201701240400'},
]

############################
## Figure output           ##
############################
# Figures are written to Fig/ next to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
fig_dir    = os.path.join(script_dir, 'Fig')
os.makedirs(fig_dir, exist_ok=True)

############################
## Per-station QC summary  ##
############################
# Manual station QC calls
qc_csv_path = os.path.join(script_dir, 'data', 'SWIVT_precip_QC_summary.csv')
qc_df   = pd.read_csv(qc_csv_path)
use_ids = set(qc_df.loc[qc_df['USE'] == 1, 'STID'])
print(f'Loaded QC summary from {qc_csv_path}: {len(use_ids)} USE stations')

############################
## Helper functions        ##
############################
def _fname_to_dt(filepath, dom):
    fname = os.path.basename(filepath)
    time_part = fname.split('wrfout_d0{}_'.format(dom))[1]
    return datetime.strptime(time_part[:19], '%Y-%m-%d_%H:%M:%S')

def nearest_file_idx(file_dts, target_dt):
    return min(range(len(file_dts)), key=lambda i: abs((file_dts[i] - target_dt).total_seconds()))

def get_wrf_precip(data_files, file_dts, time_start_str, time_end_str):
    """Return (rain_total, terr): WRF RAINNC+RAINC accumulated over the given window."""
    start_dt = datetime.strptime(time_start_str, '%Y%m%d%H%M')
    end_dt   = datetime.strptime(time_end_str,   '%Y%m%d%H%M')

    start_idx = nearest_file_idx(file_dts, start_dt)
    end_idx   = nearest_file_idx(file_dts, end_dt)

    print(f'  Requested start: {start_dt}  -> matched file [{start_idx}]: {file_dts[start_idx]}')
    print(f'  Requested end:   {end_dt}  -> matched file [{end_idx}]: {file_dts[end_idx]}')

    end_ds   = Dataset(data_files[end_idx])
    rain_end  = wrf.getvar(end_ds, "RAINNC", timeidx=0)
    rainc_end = wrf.getvar(end_ds, "RAINC",  timeidx=0)
    terr      = wrf.getvar(end_ds, "ter",    timeidx=0)

    print(f'  RAINNC+RAINC max at end file: {float((rain_end + rainc_end).max()):.2f} mm')

    if start_idx > 0:
        start_ds    = Dataset(data_files[start_idx])
        rain_start  = wrf.getvar(start_ds, "RAINNC", timeidx=0)
        rainc_start = wrf.getvar(start_ds, "RAINC",  timeidx=0)
        print(f'  RAINNC+RAINC max at start file: {float((rain_start + rainc_start).max()):.2f} mm')
        rain_total  = (rain_end + rainc_end) - (rain_start + rainc_start)
    else:
        print(f'  start_idx==0: using full accumulation from model init')
        rain_total = rain_end + rainc_end

    print(f'  rain_total max: {float(rain_total.max()):.2f} mm')

    return rain_total, terr

def get_synoptic_precip(bbox_string, time_start_str, time_end_str):
    """Return (stn_precip_accums, stn_lats, stn_lons) sorted by amount ascending."""
    api_url = os.path.join(API_ROOT, "stations/precip")
    api_url += ("?bbox={}&start={}&end={}&pmode=totals"
                "&qc=on&qc_remove_data=on&qc_flags=on&qc_checks=synopticlabs"
                "&token={}").format(bbox_string, time_start_str, time_end_str, API_TOKEN)

    response     = req.urlopen(api_url)
    use_data     = json.loads(response.read())

    stn_precip_accums, stn_lats, stn_lons, stn_names, stn_ids, stn_nets = [], [], [], [], [], []
    for stn_data in use_data['STATION']:
        total = stn_data['OBSERVATIONS']['precipitation'][0]['total']
        if total is None:
            continue
        stn_precip_accums.append(total)
        stn_lats.append(float(stn_data['LATITUDE']))
        stn_lons.append(float(stn_data['LONGITUDE']))
        stn_names.append(stn_data.get('NAME', ''))
        stn_ids.append(stn_data.get('STID', ''))
        stn_nets.append(NETWORK_LOOKUP.get(str(stn_data.get('MNET_ID', '')), ''))

    stn_precip_accums = np.array(stn_precip_accums)
    stn_lats          = np.array(stn_lats)
    stn_lons          = np.array(stn_lons)
    stn_names         = np.array(stn_names)
    stn_ids           = np.array(stn_ids)
    stn_nets          = np.array(stn_nets)

    arg_sort          = np.argsort(stn_precip_accums)
    return (stn_precip_accums[arg_sort], stn_lats[arg_sort], stn_lons[arg_sort],
            stn_names[arg_sort], stn_ids[arg_sort], stn_nets[arg_sort])

def get_network_lookup():
    """Return dict of MNET_ID (str) -> short network name."""
    url = f'{API_ROOT}networks?token={API_TOKEN}'
    data = json.loads(req.urlopen(url).read())
    return {str(net['ID']): net.get('SHORTNAME', net.get('LONGNAME', ''))
            for net in data.get('MNET', [])}

NETWORK_LOOKUP = get_network_lookup()

###########################
## Load WRF file list     ##
###########################
data_files = sorted(glob.glob(WRF_path + '*wrfout_d0{}*'.format(domain)))
file_dts   = [_fname_to_dt(f, domain) for f in data_files]
print(f'Found {len(data_files)} WRF files for domain {domain}')
print(f'  First file time: {file_dts[0]}')
print(f'  Last  file time: {file_dts[-1]}')

# Map extent [lon_min, lon_max, lat_min, lat_max] (same box as Figure 3 radar panels)
WIDE_EXTENT = [-112.890, -111.400, 40.250, 41.000]
# Synoptic API bbox: lon_min, lat_min, lon_max, lat_max
bbox_string = '{},{},{},{}'.format(WIDE_EXTENT[0], WIDE_EXTENT[2], WIDE_EXTENT[1], WIDE_EXTENT[3])

# Wasatch analysis box (d03 grid indices; same as Figure 2)
Wasatch_box  = dict(we_s=380, we_e=460, sn_s=280, sn_e=370)

###########################
## Colormap / levels      ##
###########################
# Identical to the radar panels in Figure 3
levels = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30]
ticks = levels[::]
cmap  = matplotlib.colormaps.get_cmap('Spectral_r').copy()
cmap.set_under('white')  # accumulations below the lowest level render white
norm  = matplotlib.colors.BoundaryNorm(levels, cmap.N, extend='max')

###########################
## Gather data per period ##
###########################
period_data = []
for period in PERIODS:
    ts = period['time_start']
    te = period['time_end']

    rain_total, terr = get_wrf_precip(data_files, file_dts, ts, te)
    stn_precips, stn_lats, stn_lons, stn_names, stn_ids, stn_nets = get_synoptic_precip(bbox_string, ts, te)

    print(f'\n  Observations for {ts} – {te}:')
    print(f'  {"Station":<40} {"ID":<12} {"Network":<12} {"Precip (mm)":>12}')
    print(f'  {"-"*40} {"-"*12} {"-"*12} {"-"*12}')
    for name, sid, net, val in zip(stn_names, stn_ids, stn_nets, stn_precips):
        print(f'  {name:<40} {sid:<12} {net:<12} {val:>12.1f}')
    print()

    period_data.append({
        'rain_total':    rain_total,
        'terr':          terr,
        'stn_precips':   stn_precips,
        'stn_lats':      stn_lats,
        'stn_lons':      stn_lons,
        'stn_names':     stn_names,
        'stn_ids':       stn_ids,
        'stn_nets':      stn_nets,
    })

###########################
## Time series extraction ##
###########################
# CLN - https://mesowest.utah.edu/cgi-bin/droman/meso_base_dyn.cgi?stn=CLn
TARGET_LAT = 40.5763
TARGET_LON = -111.6383

# Find nearest WRF grid point to target location
ds0   = Dataset(data_files[0])
xlat0 = wrf.getvar(ds0, 'XLAT',  timeidx=0).values
xlon0 = wrf.getvar(ds0, 'XLONG', timeidx=0).values
dist  = np.sqrt((xlat0 - TARGET_LAT)**2 + (xlon0 - TARGET_LON)**2)
i_pt, j_pt = np.unravel_index(np.argmin(dist), dist.shape)
print(f'Time series point: [{i_pt},{j_pt}]  lat={xlat0[i_pt,j_pt]:.4f}  lon={xlon0[i_pt,j_pt]:.4f}')

ts_precip = []
ts_times  = []
for f, dt in zip(data_files, file_dts):
    if dt.minute % 30 != 0:
        continue
    ds     = Dataset(f)
    rainnc = wrf.getvar(ds, 'RAINNC', timeidx=0).values[i_pt, j_pt]
    rainc  = wrf.getvar(ds, 'RAINC',  timeidx=0).values[i_pt, j_pt]
    ts_precip.append(rainnc + rainc)
    ts_times.append(dt)
ts_precip = np.array(ts_precip)

###########################
## CLN observed precip    ##
###########################
run_start_str = file_dts[0].strftime('%Y%m%d%H%M')
run_end_str   = file_dts[-1].strftime('%Y%m%d%H%M')

cln_api_url  = os.path.join(API_ROOT, "stations/timeseries")
cln_api_url += ("?stid=CLN&start={}&end={}"
                "&qc=on&qc_remove_data=on&qc_flags=on&qc_checks=synopticlabs"
                "&token={}").format(run_start_str, run_end_str, API_TOKEN)

cln_raw  = json.loads(req.urlopen(cln_api_url).read())
cln_obs  = cln_raw['STATION'][0]['OBSERVATIONS']

df_precip_CLN = pd.DataFrame({
    'Time':                cln_obs['date_time'],
    'Precip_accum_one_hr': cln_obs['precip_accum_one_hour_set_1'],
})
cln_pa_raw    = df_precip_CLN['Precip_accum_one_hr'].values.astype(float)
cln_pa_raw[0] = 0  # first value carries prior-hour accum; reset to 0
cln_pa_raw    = np.nan_to_num(cln_pa_raw)  # QC-removed obs come back as None/NaN; treat as 0
cln_accum     = np.cumsum(cln_pa_raw)
# Strip timezone so comparisons with naive WRF datetimes work
cln_times     = pd.to_datetime(df_precip_CLN['Time'].values).tz_localize(None).to_pydatetime()

# Drop any obs outside the WRF run window - a stray out-of-range timestamp here
# blows up the Line2D data extent, which savefig(bbox_inches='tight') measures
# even though set_xlim() below only restricts the visible view.
_in_range   = (cln_times >= ts_times[0]) & (cln_times <= ts_times[-1])
cln_times   = np.array(cln_times)[_in_range]
cln_accum   = cln_accum[_in_range]

# Period shading bounds as datetimes
period_bounds = [
    (datetime.strptime('201701230300', '%Y%m%d%H%M'),
     datetime.strptime('201701230900', '%Y%m%d%H%M')),
    (datetime.strptime('201701232100', '%Y%m%d%H%M'),
     datetime.strptime('201701240400', '%Y%m%d%H%M')),
]

###########################
## Figure                 ##
###########################
matplotlib.rcParams.update({'font.size': 16, 'axes.titlesize': 16,
                            'axes.labelsize': 16, 'xtick.labelsize': 15,
                            'ytick.labelsize': 15, 'legend.fontsize': 15})

wrf_color = '#1565C0'   # deep blue
obs_color = '#B71C1C'   # deep red

# Hourly totals at CLN for each hour ending on the hour (bars in panel c).
# WRF: differences of the top-of-hour accumulations. Obs: the cumulative
# series interpolated to the same top-of-hour times and differenced.
_on_hour   = np.array([t.minute == 0 for t in ts_times])
hr_num     = mdates.date2num(np.array(ts_times)[_on_hour])
wrf_hourly = np.diff(np.asarray(ts_precip)[_on_hour])
obs_hourly = np.diff(np.interp(hr_num, mdates.date2num(cln_times), cln_accum))
hr_mid_num = hr_num[1:] - 0.5 / 24   # bar centered on its hour

# Helper: accumulation during a period from a cumulative array
def _period_total(times_arr, accum_arr, t0, t1):
    times_arr = list(times_arr)
    i0 = min(range(len(times_arr)), key=lambda i: abs((times_arr[i] - t0).total_seconds()))
    i1 = min(range(len(times_arr)), key=lambda i: abs((times_arr[i] - t1).total_seconds()))
    return accum_arr[i1] - accum_arr[i0]

def filter_stations(pd_data, keep_ids):
    """Return a copy of pd_data with stn_* arrays subset to keep_ids."""
    mask = np.isin(pd_data['stn_ids'], list(keep_ids))
    out  = dict(pd_data)
    for key in ('stn_precips', 'stn_lats', 'stn_lons', 'stn_names', 'stn_ids', 'stn_nets'):
        out[key] = pd_data[key][mask]
    return out

def crop_stations(pd_data, extent):
    """Return a copy of pd_data with stn_* arrays subset to stations inside
    extent [lon_min, lon_max, lat_min, lat_max] (the obs are fetched over the
    wider bbox, and ax.text markers are not clipped to the map axes)."""
    lon_min, lon_max, lat_min, lat_max = extent
    mask = ((pd_data['stn_lons'] >= lon_min) & (pd_data['stn_lons'] <= lon_max) &
            (pd_data['stn_lats'] >= lat_min) & (pd_data['stn_lats'] <= lat_max))
    out  = dict(pd_data)
    for key in ('stn_precips', 'stn_lats', 'stn_lons', 'stn_names', 'stn_ids', 'stn_nets'):
        out[key] = pd_data[key][mask]
    return out

def thin_stations(period_data, keep_ids, extent, min_km):
    """Greedy thinning of the keep_ids stations inside extent so no two kept
    stations are within min_km of each other. Stations are visited in order of
    decreasing mean total over the periods they report in (CLN always first),
    so the wetter station of a close pair is the one kept. The same set is
    used for every period. Returns the set of kept STIDs."""
    lat_of, lon_of, totals = {}, {}, {}
    for pd_data in period_data:
        pd_data = crop_stations(pd_data, extent)
        for val, lat, lon, sid in zip(pd_data['stn_precips'], pd_data['stn_lats'],
                                      pd_data['stn_lons'], pd_data['stn_ids']):
            if sid not in keep_ids:
                continue
            lat_of[sid], lon_of[sid] = lat, lon
            totals.setdefault(sid, []).append(val)

    order = sorted(totals, key=lambda sid: np.mean(totals[sid]), reverse=True)
    # Always keep Collins (CLN), the time series reference station
    if 'CLN' in order:
        order.remove('CLN')
        order.insert(0, 'CLN')
    kept = []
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

def draw_precip_map(ax, pd_data, extent, letter, period_label, show_obs,
                    show_wasatch_box=True, outline_extent=None):
    """Draw WRF precip (+ terrain) on ax over extent; plot station obs only if
    show_obs, the Wasatch box only if show_wasatch_box, and a rectangle around
    outline_extent [lon_min, lon_max, lat_min, lat_max] if given.
    Returns the contourf handle for the colorbar."""
    rain_total = pd_data['rain_total']
    terr       = pd_data['terr']

    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor('gainsboro')
    ax.add_feature(cfeature.STATES.with_scale('50m'),    linewidth=0.25, zorder=100)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'),   linewidth=0.25, zorder=100)

    ax.contour(terr.XLONG.values, terr.XLAT.values, terr.values,
               colors='k', levels=np.arange(0, 3500, 500),
               transform=ccrs.PlateCarree(), zorder=2, linewidths=0.75)

    # Mountain range box outlines
    box_xlon = terr.XLONG.values
    box_xlat = terr.XLAT.values
    for linestyle, box in ([('--', Wasatch_box)] if show_wasatch_box else []):
        we_s, we_e = box['we_s'], box['we_e']
        sn_s, sn_e = box['sn_s'], box['sn_e']
        for (lons, lats) in [
            (box_xlon[sn_s, we_s:we_e + 1], box_xlat[sn_s, we_s:we_e + 1]),
            (box_xlon[sn_e, we_s:we_e + 1], box_xlat[sn_e, we_s:we_e + 1]),
            (box_xlon[sn_s:sn_e + 1, we_s], box_xlat[sn_s:sn_e + 1, we_s]),
            (box_xlon[sn_s:sn_e + 1, we_e], box_xlat[sn_s:sn_e + 1, we_e]),
        ]:
            ax.plot(lons, lats, color='k', linestyle=linestyle, linewidth=1.5,
                    transform=ccrs.PlateCarree(), zorder=101)

    # Optional outline of another map area
    if outline_extent is not None:
        lon_min, lon_max, lat_min, lat_max = outline_extent
        ax.plot([lon_min, lon_max, lon_max, lon_min, lon_min],
                [lat_min, lat_min, lat_max, lat_max, lat_min],
                color='k', linestyle='-', linewidth=2,
                transform=ccrs.PlateCarree(), zorder=101)

    im = ax.contourf(
        rain_total.XLONG.values, rain_total.XLAT.values, rain_total.values,
        cmap=cmap, levels=levels, norm=norm,
        transform=ccrs.PlateCarree(), zorder=1, extend='max'
    )

    if show_obs:
        pd_data     = crop_stations(pd_data, extent)
        stn_precips = pd_data['stn_precips']
        stn_lats    = pd_data['stn_lats']
        stn_lons    = pd_data['stn_lons']
        stn_ids     = pd_data['stn_ids']
        for i, val in enumerate(stn_precips):
            facecolor = 'white' if val < min(levels) else cmap(norm(val))
            # Collins (CLN) gets a thicker outline and is drawn on top
            is_cln = stn_ids[i] == 'CLN'
            ax.text(
                stn_lons[i], stn_lats[i],
                s=round(val, 1),
                size=11,
                transform=ccrs.PlateCarree(),
                zorder=102 if is_cln else 100,
                ha='center', va='center',
                bbox=dict(boxstyle='round', ec='k', fc=facecolor,
                          lw=3.0 if is_cln else 1.0)
            )

    ax.text(0.02, 0.97, f'{letter} {period_label}',
            transform=ax.transAxes,
            fontsize=14, fontweight='bold',
            va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            zorder=130)
    return im

def make_figure(keep_ids):
    """Build and save the two-row figure (wide maps with obs, CLN time series),
    restricting the station markers to keep_ids."""
    filtered_period_data = [filter_stations(pdd, keep_ids) for pdd in period_data]

    # Map row height follows the extent's lat/lon aspect so the maps fill
    # the column width
    wide_aspect = (WIDE_EXTENT[3] - WIDE_EXTENT[2]) / (WIDE_EXTENT[1] - WIDE_EXTENT[0])

    # Third (narrow) column holds the colorbar beside the map row; the
    # time series spans only the two map columns so it lines up with the maps.
    # Figure height is derived from the map column width so the map row is
    # exactly as tall as its (aspect-locked) map - otherwise the leftover
    # height shows up as blank space between rows and the colorbar overshoots.
    FIG_W        = 25      # in
    TS_HEIGHT    = 3.7     # in, time series panel
    ROW_GAP      = 0.45    # in, vertical gap between rows
    WSPACE       = 0.05
    WIDTH_RATIOS = [1, 1, 0.03]
    LEFT, RIGHT, BOTTOM, TOP = 0.05, 0.95, 0.04, 0.98

    grid_w = FIG_W * (RIGHT - LEFT)
    cell_w = grid_w / (len(WIDTH_RATIOS) + WSPACE * (len(WIDTH_RATIOS) - 1))
    col_w  = cell_w * len(WIDTH_RATIOS) * WIDTH_RATIOS[0] / sum(WIDTH_RATIOS)
    row_h  = [col_w * wide_aspect, TS_HEIGHT]
    hspace = ROW_GAP / np.mean(row_h)
    fig_h  = (sum(row_h) + ROW_GAP * (len(row_h) - 1)) / (TOP - BOTTOM)

    fig = plt.figure(figsize=(FIG_W, fig_h), facecolor='white')
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                            height_ratios=row_h,
                            width_ratios=WIDTH_RATIOS,
                            hspace=hspace, wspace=WSPACE,
                            left=LEFT, right=RIGHT, bottom=BOTTOM, top=TOP)

    ax1   = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax2   = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    cax   = fig.add_subplot(gs[0, 2])
    ax_ts = fig.add_subplot(gs[1, 0:2])

    ###########################
    ## Map panels             ##
    ###########################
    period_names = ['Pre-trough period', 'Post-trough period']

    # Row 1 - wide extent, WRF + obs
    for ax, pd_data, letter, period_label in zip([ax1, ax2], filtered_period_data,
                                                 ['(a)', '(b)'], period_names):
        im = draw_precip_map(ax, pd_data, WIDE_EXTENT, letter, period_label, show_obs=True,
                             show_wasatch_box=True)

    # Colorbar to the right of the map row
    cb = fig.colorbar(im, cax=cax, orientation='vertical',
                      ticks=ticks, drawedges=True)
    cb.set_label('Accumulated Precipitation (mm)', fontsize=16)
    cb.ax.tick_params(labelsize=15)

    ###########################
    ## Time series panel      ##
    ###########################
    ax_ts.plot(ts_times,  ts_precip, color=wrf_color, linewidth=2.5, label='Collins Simulated')
    ax_ts.plot(cln_times, cln_accum, color=obs_color, linewidth=2.5, label='Collins Observed')

    # Hourly bars go on a twin axis drawn underneath ax_ts; the period shading
    # goes on that bottom axis at zorder 0 so it sits behind everything
    ax_hr = ax_ts.twinx()

    period_colors    = ['#FFA500', '#9B59B6']
    for (t0, t1), color, label in zip(period_bounds, period_colors, period_names):
        ax_hr.axvspan(t0, t1, alpha=0.15, color=color, zorder=0)
        ax_ts.axvline(t0, color=color, linewidth=1.5, linestyle='-', zorder=5)
        ax_ts.axvline(t1, color=color, linewidth=1.5, linestyle='-', zorder=5)

        wrf_tot = _period_total(ts_times,  ts_precip, t0, t1)
        obs_tot = _period_total(cln_times, cln_accum, t0, t1)

        mid = t0 + (t1 - t0) / 2
        ax_ts.text(mid, 1.01, label,
                   transform=ax_ts.get_xaxis_transform(),
                   ha='center', va='bottom',
                   fontsize=15, fontweight='bold', color='black')
        ax_ts.text(mid, 0.96,
                   f'WRF: {wrf_tot:.1f} mm\nObs: {obs_tot:.1f} mm',
                   transform=ax_ts.get_xaxis_transform(),
                   ha='center', va='top',
                   fontsize=14, color='black',
                   bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.6))

    bar_w = 0.4 / 24   # days; two bars share each hour
    ax_hr.bar(hr_mid_num - bar_w / 2, wrf_hourly, width=bar_w,
              color='#8fb3e0', edgecolor='black', linewidth=0.6)
    ax_hr.bar(hr_mid_num + bar_w / 2, obs_hourly, width=bar_w,
              color='#e09a9a', edgecolor='black', linewidth=0.6)
    # Headroom so the bars stay below the period totals at the top
    hr_max = np.nanmax(np.concatenate([wrf_hourly, obs_hourly]))
    ax_hr.set_ylim(0, 1.8 * hr_max if hr_max > 0 else 1)
    ax_hr.set_ylabel('Hourly Precipitation (mm)')
    # Draw the twin (bars) behind the accumulation lines
    ax_ts.set_zorder(ax_hr.get_zorder() + 1)
    ax_ts.patch.set_visible(False)
    # Hourly (bars) on the left axis, accumulated (lines) on the right
    ax_hr.yaxis.tick_left()
    ax_hr.yaxis.set_label_position('left')
    ax_ts.yaxis.tick_right()
    ax_ts.yaxis.set_label_position('right')

    ax_ts.legend(loc='upper center')
    ax_ts.set_ylabel('Accumulated Precipitation (mm)')
    ax_ts.set_xlabel('Time (UTC)')
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%H%M\n%b %-d'))
    ax_ts.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    # Hourly minor ticks (same size as major) so each bar pair sits between two ticks
    ax_ts.xaxis.set_minor_locator(mdates.HourLocator())
    major_tick = ax_ts.xaxis.get_major_ticks()[0].tick1line
    ax_ts.tick_params(axis='x', which='minor',
                      length=major_tick.get_markersize(),
                      width=major_tick.get_markeredgewidth())
    ax_ts.set_ylim(0,80)
    # Vertical grid lines every hour (major + minor ticks), horizontal on major
    ax_ts.grid(True, which='both', axis='x', linestyle='--', linewidth=0.5, alpha=0.7)
    ax_ts.grid(True, which='major', axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
    ax_ts.set_xlim(ts_times[0], ts_times[-1])
    ax_ts.text(0.01, 0.97, '(c)',
               transform=ax_ts.transAxes,
               fontsize=14, fontweight='bold',
               va='top', ha='left',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), zorder=130)

    save_path = os.path.join(fig_dir, 'Fig_07.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure saved to {save_path}')
    return save_path

# USE stations on the maps, thinned to at least THIN_KM apart
keep_ids = thin_stations(period_data, use_ids, WIDE_EXTENT, THIN_KM)
n_stations = [len(filter_stations(crop_stations(pdd, WIDE_EXTENT), keep_ids)['stn_ids'])
              for pdd in period_data]
print(f'\nStations plotted per period: {n_stations}')
make_figure(keep_ids)
