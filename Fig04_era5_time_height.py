"""
Figure 4: ERA5 time-height section at Salt Lake City
====================================================
(a) Integrated vapor transport (IVT, including the surface layer) and
(b) time-height section of relative humidity (shaded), equivalent potential
temperature (black contours), freezing level (blue line), and wind barbs at
the ERA5 grid point nearest KSLC, 23 Jan 2017 0000 UTC - 24 Jan 2017 0400 UTC.

Output: Fig/Fig_04.png
"""

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import glob
import os, sys
import datetime

import metpy.calc as mpcalc
from metpy.units import units

######## Time period and location ########
start_time = datetime.datetime(2017, 1, 23, 0)
end_time   = datetime.datetime(2017, 1, 24, 4)

# KSLC ASOS (Salt Lake City International Airport); the nearest ERA5 grid point is used
station_lat, station_lon = 40.77069, -111.96503

######## Paths ########
# ERA5 pressure-level (iso) and surface (sfc) files, in YYYYMM/ subdirectories
base_path_iso = 'PATH/TO/DATA/era5/iso/'
base_path_sfc = 'PATH/TO/DATA/era5/sfc/'

# Figures are written to Fig/ next to this script
Fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(Fig_dir, exist_ok=True)

######## Load ERA5 data ########
# Collect files for each calendar day in the time range (handles multi-day periods)
date_range = pd.date_range(start_time.date(), end_time.date(), freq='D')

iso_files = []
sfc_files = []
u10_files  = []
v10_files  = []
d2m_files  = []
t2m_files  = []
for date in date_range:
    date_str = date.strftime('%Y%m%d')
    YYYY = date.year
    mm   = date.month
    iso_path = base_path_iso + '{}{:02}/'.format(YYYY, mm)
    sfc_path = base_path_sfc + '{}{:02}/'.format(YYYY, mm)
    iso_files.extend(sorted(glob.glob(iso_path + '*{}*23.WE.nc'.format(date_str))))
    sfc_files.extend(sorted(glob.glob(sfc_path + '*_sp*{}*23.WE.nc'.format(date_str))))
    u10_files.extend(sorted(glob.glob(sfc_path + '*_10u*{}*23.WE.nc'.format(date_str))))
    v10_files.extend(sorted(glob.glob(sfc_path + '*_10v*{}*23.WE.nc'.format(date_str))))
    d2m_files.extend(sorted(glob.glob(sfc_path + '*_2d*{}*23.WE.nc'.format(date_str))))
    t2m_files.extend(sorted(glob.glob(sfc_path + '*_2t*{}*23.WE.nc'.format(date_str))))

if not iso_files:
    sys.exit('No ERA5 iso files found for the requested period.')
if not sfc_files:
    sys.exit('No ERA5 surface pressure files found for the requested period.')
if not (u10_files and v10_files and d2m_files):
    sys.exit('No ERA5 10m wind / 2m dewpoint files found for the requested period (needed for surface IVT).')
if not t2m_files:
    sys.exit('No ERA5 2m temperature files found for the requested period (needed for the freezing level).')

try:
    iso_data = xr.open_mfdataset(iso_files, combine='by_coords', drop_variables=['expver', 'number'])
except Exception:
    iso_data = xr.open_mfdataset(iso_files, combine='by_coords')

def _open_sfc(files):
    """Open surface files; rename valid_time -> time for consistent selection."""
    try:
        ds = xr.open_mfdataset(files, combine='by_coords', drop_variables=['expver', 'number'])
    except Exception:
        ds = xr.open_mfdataset(files, combine='by_coords')
    if 'valid_time' in ds.dims:
        ds = ds.rename({'valid_time': 'time'})
    return ds

sfc_data = _open_sfc(sfc_files)
u10_data = _open_sfc(u10_files)
v10_data = _open_sfc(v10_files)
d2m_data = _open_sfc(d2m_files)
t2m_data = _open_sfc(t2m_files)

# Select time window and nearest grid point to station
iso_data = iso_data.sel(time=slice(start_time, end_time))
iso_data = iso_data.sel(latitude=station_lat, longitude=station_lon, method='nearest')
sfc_data = sfc_data.sel(time=slice(start_time, end_time))
sfc_data = sfc_data.sel(latitude=station_lat, longitude=station_lon, method='nearest')
u10_data = u10_data.sel(time=slice(start_time, end_time))
u10_data = u10_data.sel(latitude=station_lat, longitude=station_lon, method='nearest')
v10_data = v10_data.sel(time=slice(start_time, end_time))
v10_data = v10_data.sel(latitude=station_lat, longitude=station_lon, method='nearest')
d2m_data = d2m_data.sel(time=slice(start_time, end_time))
d2m_data = d2m_data.sel(latitude=station_lat, longitude=station_lon, method='nearest')
t2m_data = t2m_data.sel(time=slice(start_time, end_time))
t2m_data = t2m_data.sel(latitude=station_lat, longitude=station_lon, method='nearest')

######## Extract variables ########
tc_plot   = iso_data.t.values - 273.15          # temperature  (deg C),  shape (time, level)
rh_plot   = iso_data.r.values                   # rel humidity (%)
ua_plot   = iso_data.u.values                   # u wind       (m/s)
va_plot   = iso_data.v.values                   # v wind       (m/s)
q_plot    = iso_data.q.values                   # spec humidity (kg/kg)

# Surface (10 m wind / 2 m dewpoint) variables for the surface contribution to IVT
u10_plot  = u10_data.u10.values                 # 10 m u wind  (m/s)
v10_plot  = v10_data.v10.values                 # 10 m v wind  (m/s)
td2_plot  = d2m_data.d2m.values - 273.15        # 2 m dewpoint (deg C)
t2_plot   = t2m_data.t2m.values - 273.15        # 2 m temperature (deg C)

numtimes  = tc_plot.shape[0]
numlevels = tc_plot.shape[1]

# Pressure array tiled to match (time, level) shape
p_plot = np.tile(iso_data.level.values, (numtimes, 1)).astype(float)

# Dewpoint and equivalent potential temperature via MetPy
td_plot   = mpcalc.dewpoint_from_specific_humidity(
                pressure            = p_plot * units.hPa,
                temperature         = tc_plot * units.degC,
                specific_humidity   = q_plot * units('kg/kg'))

thte_plot = mpcalc.equivalent_potential_temperature(
                p_plot * units.hPa,
                tc_plot * units.degC,
                td_plot).magnitude   # strip units for contour

# Mask pressure levels below the surface using ERA5 surface pressure.
# sp is in Pa; convert to hPa. Shape: (numtimes,)
sp_hpa = sfc_data['sp'].values / 100.0

# below_surface[t, k] is True when level k is below the surface at time t
below_surface = p_plot > sp_hpa[:, np.newaxis]

for arr in [tc_plot, rh_plot, ua_plot, va_plot, thte_plot]:
    arr[below_surface] = np.nan

# Set pbot to the deepest pressure level with valid (non-masked) data anywhere in the period,
# so the axis doesn't extend into an all-NaN level with nothing for contourf to fill.
valid_level = ~np.all(below_surface, axis=0)
pbot        = float(np.nanmax(p_plot[0, valid_level]))

######## Freezing level ########
# Highest 0°C crossing in each column (top of the highest above-freezing layer), found by
# scanning down from the top of the column and interpolating in ln(p). Computed from the
# above-ground pressure levels plus the 2 m temperature at the surface pressure, and plotted
# as a line rather than a 0°C contour so a surface-based cold layer under a warm layer
# can't produce a second crossing that gets joined across times.
def freezing_level(p_col, tc_col):
    '''Pressure (hPa) of the highest 0°C crossing in a column ordered surface → top;
    NaN if the column has no crossing.'''
    # Step down from the top of the column, comparing each level k with the level just
    # below it (k-1). Stop at the first pair that is below freezing at k and at/above
    # freezing at k-1: that is the top of the highest above-freezing layer. Crossings in
    # the other direction (cold below, warm above, e.g. a surface cold pool under a warm
    # layer) never satisfy the test, so they are skipped.
    for k in range(len(tc_col) - 1, 0, -1):
        if tc_col[k] < 0.0 <= tc_col[k - 1]:
            # Fraction of the way from level k-1 up to level k where T reaches 0°C,
            # assuming T varies linearly between the two levels
            # (e.g. 0.4°C at k-1 and -0.6°C at k -> 0.4 / 1.0 = 0.4 of the way up)
            frac = tc_col[k - 1] / (tc_col[k - 1] - tc_col[k])
            # Apply that fraction in ln(p) rather than p: height is roughly proportional
            # to ln(p) (hypsometric equation), so T is close to linear in ln(p). Take the
            # log of both pressures, step frac of the way between them, then exp back to hPa.
            return float(np.exp(np.log(p_col[k - 1]) + frac * (np.log(p_col[k]) - np.log(p_col[k - 1]))))
    # No crossing found: whole column (including the surface) is below freezing
    return np.nan

t_all  = iso_data.t.values - 273.15          # unmasked temperature (deg C)
# ERA5 stores levels top → bottom (200 ... 1000 hPa); sort them into surface → top order
order  = np.argsort(p_plot[0])[::-1]          # surface → top (p decreasing)
fzl_p  = np.full(numtimes, np.nan)
for t in range(numtimes):
    # Keep only the levels above the ground at this time (drops e.g. 1000-850 hPa at SLC)
    above   = order[~below_surface[t, order]]
    # Put the surface (sp, 2 m T) at the bottom of the column, then find the freezing level
    fzl_p[t] = freezing_level(np.concatenate([[sp_hpa[t]],  p_plot[t, above]]),
                              np.concatenate([[t2_plot[t]], t_all[t, above]]))
print('Freezing level (hPa):', np.round(fzl_p))

######## Integrated Vapor Transport (IVT), including the surface layer ########
# Same method as Figure 3 (Fig03_era5_synoptic_overview.py):
#   1) Free-tropospheric integral over the full level range, zero-filling
#      below-ground levels, via trapezoidal integration.
#   2) A separate surface-layer wedge from the true surface (10 m wind / 2 m
#      dewpoint specific humidity) down to the lowest above-ground level.
#   3) Total IVT = sqrt((uivt+sfcl_uivt)^2 + (vivt+sfcl_vivt)^2)
#      (column and surface-layer vector components summed before taking the
#      magnitude, as in Figures 3 and 5).
g = 9.80665  # m s⁻² (same as Figures 3 and 5)

# u*q, v*q using the unmasked winds, zero-filled below the surface
uxq = iso_data.u.values * q_plot
vxq = iso_data.v.values * q_plot
uxq[below_surface] = 0.0
vxq[below_surface] = 0.0

uivt = -np.trapz(uxq, p_plot * 100.0, axis=1) / g
vivt = -np.trapz(vxq, p_plot * 100.0, axis=1) / g

# Surface specific humidity from 2 m dewpoint and surface pressure
q_sfc = mpcalc.specific_humidity_from_dewpoint(
            sp_hpa * units.hPa, td2_plot * units.degC).to('kg/kg').magnitude
sfcuxq = u10_plot * q_sfc
sfcvxq = v10_plot * q_sfc

# Lowest (deepest) above-ground level and its u*q/v*q at each time
valid_mask   = ~below_surface
lowestp_idx  = np.array([np.flatnonzero(valid_mask[t, :])[-1] for t in range(numtimes)])
lowestp      = p_plot[np.arange(numtimes), lowestp_idx]
lowestp_uxq  = uxq[np.arange(numtimes), lowestp_idx]
lowestp_vxq  = vxq[np.arange(numtimes), lowestp_idx]

depth_pa  = (sp_hpa - lowestp) * 100.0
sfcl_uivt = 0.5 * (sfcuxq + lowestp_uxq) * depth_pa / g
sfcl_vivt = 0.5 * (sfcvxq + lowestp_vxq) * depth_pa / g

ivt = np.hypot(uivt + sfcl_uivt, vivt + sfcl_vivt)

# Time index array for x-axis (shape: numtimes × numlevels)
timeindex = np.tile(np.arange(numtimes, dtype=float)[:, np.newaxis], (1, numlevels))

# x-tick labels (time strings, reversed because x-axis is inverted)
times = pd.to_datetime(iso_data.time.values).strftime('%H%M\n%-d %b')

######## Plot settings ########
rh_fill_colors = ['#543005','#8c510a','#bf812d','#dfc27d','#f6e8c3',
                  '#f5f5f5','#c7eae5','#80cdc1','#35978f','#01665e','#003c30']
fsize    = 10
sampint  = 1   # sampling interval along time axis
hbarbint = 1   # horizontal barb interval
vbarbint = 1   # vertical barb interval (pressure-level axis)
tickstep = 4   # x-tick interval in hours

######## Figure ########
# Two panels sharing the time axis: a long, skinny IVT line plot on top and the
# time-height section below. A narrow third column holds the RH colorbar next to
# the bottom panel only, so both panels keep identical widths.
fig = plt.figure(figsize=(9, 7.5), facecolor='white', edgecolor='k')
gs  = fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[40, 1],
                       hspace=0.08, wspace=0.03)
ax_ivt = fig.add_subplot(gs[0, 0])
ax     = fig.add_subplot(gs[1, 0], sharex=ax_ivt)
cax    = fig.add_subplot(gs[1, 1])

ax.invert_xaxis()   # shared, so applies to ax_ivt too

######## Top panel: IVT (surface-inclusive) ########
ax_ivt.plot(timeindex[:, 0], ivt, color='k', linewidth=2, zorder=100)
ax_ivt.set_ylabel('IVT\n(kg m$^{-1}$ s$^{-1}$)', fontsize=fsize)
ax_ivt.tick_params(axis='both', labelsize=fsize)
ax_ivt.tick_params(axis='x', labelbottom=False)
ax_ivt.set_ylim(0, 250)
ax_ivt.grid(True, linestyle=':', linewidth=0.5, color='gray')

######## Bottom panel: time-height section ########
# RH colorfit
plot_rh = ax.contourf(timeindex[::sampint, :], p_plot[::sampint, :], rh_plot[::sampint, :],
                      np.arange(0, 101, 10), colors=rh_fill_colors, alpha=0.5,
                      extend='max', antialiased=True)

# Equivalent potential temperature contours
thetaecont = ax.contour(timeindex[::sampint, :], p_plot[::sampint, :], thte_plot[::sampint, :],
                        np.arange(200, 500, 2), colors='k', linewidths=1)
labels_thte = ax.clabel(thetaecont, fmt='%.0f', inline=True, fontsize=fsize)

# Freezing level (highest 0°C crossing in each column)
ax.plot(timeindex[:, 0], fzl_p, color='b', linewidth=2, zorder=105)

# Wind barbs (convert m/s → knots for standard barb convention)
ua_kts = ua_plot * 1.94384
va_kts = va_plot * 1.94384
ax.barbs(timeindex[::hbarbint, ::vbarbint], p_plot[::hbarbint, ::vbarbint],
         ua_kts[::hbarbint, ::vbarbint], va_kts[::hbarbint, ::vbarbint],
         length=5, linewidth=0.25)

# Period 1 and Period 2 boundaries, drawn on both panels only where they fall
# inside the plotted time window
period_bounds = [
    (datetime.datetime(2017, 1, 23, 3),  datetime.datetime(2017, 1, 23, 9)),
    (datetime.datetime(2017, 1, 23, 21), datetime.datetime(2017, 1, 24, 4)),
]
period_colors = ['#FFA500', '#9B59B6']
period_labels = ['Pre-trough period', 'Post-trough period']

time0 = pd.to_datetime(iso_data.time.values[0])
xmax  = timeindex[:, 0].max()  # renders at the left edge (x-axis is inverted)
xmin  = timeindex[:, 0].min()  # renders at the right edge
for (t0, t1), color, label in zip(period_bounds, period_colors, period_labels):
    xs = [(b - time0).total_seconds() / 3600.0 for b in (t0, t1) if start_time <= b <= end_time]
    for x_pos in xs:
        for a in (ax_ivt, ax):
            # A boundary that lands exactly on the axis edge (e.g. period 2's end, which
            # sits at the left edge of the default window) is indistinguishable from a
            # normal axvline there, since it's drawn right on top of the spine. Color the
            # spine itself instead so the boundary stays visible.
            if np.isclose(x_pos, xmax):
                a.spines['left'].set_color(color)
                a.spines['left'].set_linewidth(1.5)
            elif np.isclose(x_pos, xmin):
                a.spines['right'].set_color(color)
                a.spines['right'].set_linewidth(1.5)
            else:
                a.axvline(x_pos, color=color, linewidth=1.5, zorder=110)

    if xs:
        mid = sum(xs) / len(xs) if len(xs) == 2 else xs[0]
        ax_ivt.text(mid, 1.04, label, transform=ax_ivt.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=fsize, fontweight='bold',
                    color='black', clip_on=False)

# Panel labels
props = dict(boxstyle='round', facecolor='white', alpha=0.9)
ax_ivt.text(0.02, 0.92, '(a)', transform=ax_ivt.transAxes, fontsize=fsize,
            bbox=props, fontweight='bold', va='top', zorder=130)
ax.text(0.02, 0.98, '(b)', transform=ax.transAxes, fontsize=fsize,
        bbox=props, fontweight='bold', va='top', zorder=130)

# x-axis ticks every tickstep hours
ax.set_xticks(timeindex[:, 0][::tickstep])
ax.set_xticklabels(times[::tickstep])

# y-axis
ytop    = 400
yticks  = np.arange(ytop, pbot + 1, 50)
ax.set_yticks(yticks)
ax.set_ylim(pbot, ytop)
ax.set_ylabel('Pressure (hPa)')
ax.set_xlabel(r'$\longleftarrow$ Time (UTC)')

# RH colorbar beside the bottom panel only
cb = fig.colorbar(plot_rh, cax=cax, drawedges=True, orientation='vertical')
cb.ax.tick_params(labelsize=fsize)
cb.set_label('Relative Humidity (%)', fontsize=fsize)

save_path = os.path.join(Fig_dir, 'Fig_04.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()
print('Saved: ' + save_path)
