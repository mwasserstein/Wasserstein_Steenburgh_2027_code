"""
Figure 6: WRF (CNTRL) time-height section at Salt Lake City
===========================================================
WRF counterpart of Figure 4, at the WRF d03 column nearest the ERA5 0.25 deg
grid point used in Figure 4 (nearest KSLC):
(a) integrated vapor transport (IVT, including the surface layer) and
(b) time-height section of relative humidity (shaded), equivalent potential
temperature (black contours), freezing level (blue line), and wind barbs,
23 Jan 2017 0000 UTC - 24 Jan 2017 0400 UTC. Time runs right to left.

Output: Fig/Fig_06.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os, sys
import datetime

import metpy.calc as mpcalc
from metpy.units import units

from netCDF4 import Dataset
from wrf import getvar, ll_to_xy, to_np

######## Time period and location ########
start_time = datetime.datetime(2017, 1, 23, 0)
end_time   = datetime.datetime(2017, 1, 24, 4)

# KSLC ASOS (Salt Lake City International Airport), snapped to the nearest
# ERA5 0.25 deg grid point so the WRF and ERA5 (Figure 4) sections use the
# same location
KSLC_lat, KSLC_lon = 40.77069, -111.96503
station_lat = float(np.round(KSLC_lat / 0.25) * 0.25) # Perform snap to nearest ERA5
station_lon = float(np.round(KSLC_lon / 0.25) * 0.25) # Perform snap to nearest ERA5

######## Paths ########
# Directory containing the CNTRL simulation's wrfout files
wrf_run_path = 'PATH/TO/DATA/CNTRL/'
domain       = 3

# Figures are written to Fig/ next to this script
Fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(Fig_dir, exist_ok=True)

######## Find WRF files ########
all_files = sorted(glob.glob(wrf_run_path + 'wrfout_d0{}_*'.format(domain)))
if not all_files:
    sys.exit('No wrfout_d0{} files found in {}'.format(domain, wrf_run_path))

file_times = pd.to_datetime([os.path.basename(f)[11:30] for f in all_files],
                            format='%Y-%m-%d_%H:%M:%S')

# Hourly times to match Figure 4; use the nearest wrfout file to each hour
plot_times = pd.date_range(start_time, end_time, freq='H')
numtimes   = len(plot_times)

# ERA5 pressure levels between 1000 and 400 hPa — WRF columns are interpolated
# to these so the section looks identical to Figure 4
levels    = np.array([1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750,
                      700, 650, 600, 550, 500, 450, 400], dtype=float)
numlevels = len(levels)

######## Extract WRF columns ########
g = 9.80665  # m s⁻² (same as Figures 3-5)

tc_plot  = np.full((numtimes, numlevels), np.nan)
rh_plot  = np.full((numtimes, numlevels), np.nan)
ua_plot  = np.full((numtimes, numlevels), np.nan)
va_plot  = np.full((numtimes, numlevels), np.nan)
q_plot   = np.full((numtimes, numlevels), np.nan)
sp_hpa   = np.full(numtimes, np.nan)
ivt      = np.full(numtimes, np.nan)
fzl_p    = np.full(numtimes, np.nan)

def interp_col(p_col, var_col):
    '''Interpolate a column (ordered surface → top, p decreasing) to the plotting
    levels in ln(p); levels below the surface or above the top become NaN.'''
    return np.interp(np.log(levels), np.log(p_col[::-1]), var_col[::-1],
                     left=np.nan, right=np.nan)

# Freezing level: highest 0°C crossing in each column (top of the highest above-freezing
# layer), found by scanning down from the model top and interpolating in ln(p). Computed on
# the native model levels (plus T2 at PSFC) rather than the coarse plotting levels, and
# plotted as a line rather than a 0°C contour so a surface-based cold layer under a warm
# layer can't produce a second crossing that gets joined across times.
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

xi = yi = None
for t, target in enumerate(plot_times):
    fidx = int(np.argmin(np.abs(file_times - target)))
    print('{} -> {}'.format(target, os.path.basename(all_files[fidx])))
    nc = Dataset(all_files[fidx])

    if xi is None:
        xy = ll_to_xy(nc, station_lat, station_lon)
        xi = int(to_np(xy[0]))
        yi = int(to_np(xy[1]))
        print('Target {:.4f}, {:.4f} -> WRF grid point ({}, {}) at {:.4f}, {:.4f}'.format(
            station_lat, station_lon, xi, yi,
            float(nc.variables['XLAT'][0, yi, xi]), float(nc.variables['XLONG'][0, yi, xi])))

    p_col  = to_np(getvar(nc, 'pressure', timeidx=0)[:, yi, xi])   # hPa
    tc_col = to_np(getvar(nc, 'tc',       timeidx=0)[:, yi, xi])   # deg C
    rh_col = to_np(getvar(nc, 'rh',       timeidx=0)[:, yi, xi])   # %
    ua_col = to_np(getvar(nc, 'ua',       timeidx=0)[:, yi, xi])   # m/s, earth-relative
    va_col = to_np(getvar(nc, 'va',       timeidx=0)[:, yi, xi])
    qv_col = nc.variables['QVAPOR'][0, :, yi, xi]                   # kg/kg (mixing ratio)
    q_col  = qv_col / (1.0 + qv_col)                                # specific humidity

    psfc = float(nc.variables['PSFC'][0, yi, xi])                   # Pa
    t2   = float(nc.variables['T2'][0, yi, xi]) - 273.15            # deg C
    q2   = float(nc.variables['Q2'][0, yi, xi])                     # kg/kg (mixing ratio)
    uv10 = to_np(getvar(nc, 'uvmet10', timeidx=0))                  # earth-relative 10 m wind
    u10  = float(uv10[0, yi, xi])
    v10  = float(uv10[1, yi, xi])
    rh2  = float(to_np(getvar(nc, 'rh2', timeidx=0)[yi, xi]))
    nc.close()

    sp_hpa[t] = psfc / 100.0

    # Prepend the surface values so the interpolated column reaches the ground
    p_full  = np.concatenate([[psfc / 100.0], p_col])
    tc_plot[t] = interp_col(p_full, np.concatenate([[t2],               tc_col]))
    rh_plot[t] = interp_col(p_full, np.concatenate([[rh2],              rh_col]))
    ua_plot[t] = interp_col(p_full, np.concatenate([[u10],              ua_col]))
    va_plot[t] = interp_col(p_full, np.concatenate([[v10],              va_col]))
    q_plot[t]  = interp_col(p_full, np.concatenate([[q2 / (1.0 + q2)],  q_col]))

    # IVT on native model levels plus the surface-to-lowest-level layer
    # (same method as Figures 3-5)
    p_pa     = p_col * 100.0
    uivt_col = -np.trapz(q_col * ua_col, p_pa) / g
    vivt_col = -np.trapz(q_col * va_col, p_pa) / g
    q2_spec  = q2 / (1.0 + q2)
    dp       = psfc - p_pa[0]
    uivt_sfc = 0.5 * (u10 * q2_spec + ua_col[0] * q_col[0]) * dp / g
    vivt_sfc = 0.5 * (v10 * q2_spec + va_col[0] * q_col[0]) * dp / g
    # Sum vector components before taking magnitude
    ivt[t]   = np.hypot(uivt_col + uivt_sfc, vivt_col + vivt_sfc)

    # Freezing level on native model levels with the surface (PSFC, T2) prepended
    fzl_p[t] = freezing_level(p_full, np.concatenate([[t2], tc_col]))

print('Freezing level (hPa):', np.round(fzl_p))

# Pressure array tiled to match (time, level) shape
p_plot = np.tile(levels, (numtimes, 1))

# Dewpoint and equivalent potential temperature via MetPy
td_plot   = mpcalc.dewpoint_from_specific_humidity(
                pressure            = p_plot * units.hPa,
                temperature         = tc_plot * units.degC,
                specific_humidity   = q_plot * units('kg/kg'))

thte_plot = mpcalc.equivalent_potential_temperature(
                p_plot * units.hPa,
                tc_plot * units.degC,
                td_plot).magnitude   # strip units for contour

# Mask pressure levels below the WRF surface pressure
below_surface = p_plot > sp_hpa[:, np.newaxis]
for arr in [tc_plot, rh_plot, ua_plot, va_plot, thte_plot]:
    arr[below_surface] = np.nan

# Bottom of the y-axis: same as Figure 4 (ERA5 surface pressure at this point is
# ~830-840 hPa, so its deepest valid level is 825 hPa) so the y-axes match exactly
pbot = 825.0

# Time index array for x-axis (shape: numtimes × numlevels)
timeindex = np.tile(np.arange(numtimes, dtype=float)[:, np.newaxis], (1, numlevels))

# x-tick labels
times = plot_times.strftime('%H%M\n%-d %b')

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

time0 = plot_times[0]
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

save_path = os.path.join(Fig_dir, 'Fig_06.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()
print('Saved: ' + save_path)
