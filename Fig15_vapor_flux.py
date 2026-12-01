#!/usr/bin/env python
"""
Figure 15: Period 2 water vapor flux at 2000 m MSL and along the bent cross section
================================================================================
2 x 3 figure, columns = CNTRL | NOUP | CNTRL - NOUP, with every field
time-averaged over Period 2 (2100 UTC 23 Jan - 0400 UTC 24 Jan 2017, every
2 min):

  Row 0 (plan view at PLOT_LEVEL = 2000 m MSL):
    Shaded  : water vapor flux magnitude (q|V|)  [g kg-1 m s-1]
    Vectors : water vapor flux (qu, qv)
    Black contour: terrain at PLOT_LEVEL (where the level intersects the ground)
    Black line: the bent Period 2 cross section (same as Figures 12 and 13);
                square / diamond / circle = start (W) / bend / end (NE)
  Row 1 (bent cross section, W -> bend -> NE, 1-6 km MSL):
    Shaded  : water vapor flux magnitude (q|V|)  [g kg-1 m s-1]
    Brown   : terrain
    Dashed vertical line: the bend; x-axis is distance along the path (km).
    Each leg is a separate straight vertcross, joined at the bend.
  Colorbars under row 1 apply to both rows (same levels).

Output: Fig/Fig_15.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import matplotlib.patheffects as pe
from matplotlib.ticker import FormatStrFormatter
from netCDF4 import Dataset
import cartopy.crs as ccrs
import pyart  # registers the pyart_HomeyerRainbow colormap
import wrf
from wrf import getvar, interplevel, to_np, latlon_coords

mpl.rcParams.update({
    'font.size'        : 11,
    'axes.titlesize'   : 12,
    'axes.labelsize'   : 11,
    'xtick.labelsize'  : 9,
    'ytick.labelsize'  : 9,
    'legend.fontsize'  : 10,
    'figure.dpi'       : 150,
    'savefig.dpi'      : 300,
    'savefig.bbox'     : 'tight',
    'font.family'      : 'sans-serif',
})

COL_TITLES = ['CNTRL', 'NOUP', 'CNTRL − NOUP']

# Bent Period 2 cross section, identical to Figures 12 and 13:
# (lat0, lon0) -> bend (latb, lonb) -> (lat1, lon1)
CROSS_SECTION = dict(lat0=40.42656, lon0=-112.8, latb=40.42656, lonb=-111.91841,
                     lat1=40.65547, lon1=-111.45)
XS_PTS  = [(CROSS_SECTION['lat0'], CROSS_SECTION['lon0']),
           (CROSS_SECTION['latb'], CROSS_SECTION['lonb']),
           (CROSS_SECTION['lat1'], CROSS_SECTION['lon1'])]
XS_LEGS = [(wrf.CoordPair(lat=a[0], lon=a[1]), wrf.CoordPair(lat=b[0], lon=b[1]))
           for a, b in zip(XS_PTS[:-1], XS_PTS[1:])]

XS_LEVELS    = np.arange(250, 7001, 100)  # m MSL interpolation levels for cross section
PLOT_LEVEL    = 2000                       # m MSL plan-view level (≈800 hPa)

# Period 2 averaging window
AVG_START, AVG_END = '2017-01-23 21:00', '2017-01-24 04:00'

# Directories containing the d03 wrfout files for each simulation
WRF_PATH1 = 'PATH/TO/DATA/CNTRL/'
WRF_PATH2 = 'PATH/TO/DATA/NOUP/'

# Figures are written to Fig/ next to this script
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')


def wrf_file(wrf_path, dt, domain='d03'):
    return wrf_path + pd.Timestamp(dt).strftime(f'wrfout_{domain}_%Y-%m-%d_%H:%M:%S')


def haversine_km(lat0, lon0, lat1, lon1):
    R    = 6371.0
    phi1 = np.radians(lat0)
    phi2 = np.radians(lat1)
    dphi = np.radians(lat1 - lat0)
    dlam = np.radians(lon1 - lon0)
    a    = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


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


def xs_vertcross(field3d, z, ds):
    """vertcross along each leg of XS_LEGS, joined at the bend (NaN below ground)."""
    return join_legs([np.asarray(to_np(wrf.vertcross(field3d, z, wrfin=[ds],
                                                     start_point=a, end_point=b,
                                                     latlon=True, levels=XS_LEVELS,
                                                     missing=np.nan)), dtype=float)
                      for a, b in XS_LEGS])


def xs_interpline(field2d, ds):
    """interpline along each leg of XS_LEGS, joined at the bend."""
    return join_legs([np.asarray(to_np(wrf.interpline(field2d, wrfin=[ds],
                                                      start_point=a, end_point=b,
                                                      latlon=True)), dtype=float)
                      for a, b in XS_LEGS])


def get_flux(ds, level):
    q    = getvar([ds], 'QVAPOR',   timeidx=0)
    ua   = getvar([ds], 'ua',       timeidx=0)
    va   = getvar([ds], 'va',       timeidx=0)
    z    = getvar([ds], 'z',        timeidx=0)                         # m MSL
    ter  = getvar([ds], 'ter',      timeidx=0)                         # m MSL

    q_lev  = to_np(interplevel(q,  z, level)).astype(float) * 1000.0  # g/kg
    ua_lev = to_np(interplevel(ua, z, level)).astype(float)            # m/s
    va_lev = to_np(interplevel(va, z, level)).astype(float)            # m/s

    flux_mag = q_lev * np.sqrt(ua_lev**2 + va_lev**2)
    qu = q_lev * ua_lev
    qv = q_lev * va_lev

    ter_np = to_np(ter).astype(float)

    # Cross section of flux magnitude along the bent path (NaN below ground)
    flux3d  = q * 1000.0 * np.sqrt(ua**2 + va**2)
    xs_flux = xs_vertcross(flux3d, z, ds)
    xs_ter  = xs_interpline(ter, ds)

    return flux_mag, qu, qv, ter_np, xs_flux, xs_ter


def nan_accumulate(acc, v):
    """Running (sum, count) that skips NaNs (cross-section cells below ground)."""
    ok = np.isfinite(v)
    if acc is None:
        return np.where(ok, v, 0.0), ok.astype(int)
    s, n = acc
    return s + np.where(ok, v, 0.0), n + ok


def nan_mean(acc):
    s, n = acc
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def draw_panel(ax, field, qu, qv, ter, hillshade, lons, lats,
               cmap, levels, norm, extend, label,
               zoom_extent, quiver_skip, scale,
               draw_quiver=True):
    left_lon, right_lon, bottom_lat, top_lat = zoom_extent
    PROJ = ccrs.PlateCarree()

    ax.set_extent([left_lon, right_lon, bottom_lat, top_lat], crs=PROJ)

    ax.pcolormesh(lons, lats, hillshade,
                  cmap='gray', vmin=0, vmax=1,
                  transform=PROJ, zorder=1)

    kw = dict(levels=levels, cmap=cmap, extend=extend, transform=PROJ,
              zorder=2, alpha=0.75)
    if norm is not None:
        kw['norm'] = norm
    cf = ax.contourf(lons, lats, field, **kw)

    ax.contour(lons, lats, ter,
               levels=[PLOT_LEVEL], colors='black', linewidths=1.0, linestyles='solid',
               transform=PROJ, zorder=4)

    # Bent cross-section line: black with white halo; square = start,
    # diamond = bend, circle = end (same style as Figure 12)
    halo = [pe.withStroke(linewidth=3.5, foreground='white')]
    ax.plot([p[1] for p in XS_PTS], [p[0] for p in XS_PTS],
            '-', color='black', lw=2.5, transform=PROJ, zorder=125, path_effects=halo)
    for (_lat, _lon), _mk, _ms in zip(XS_PTS, ['s', 'D', 'o'], [8, 7, 8]):
        ax.plot(_lon, _lat, marker=_mk, color='black', ms=_ms,
                mec='white', mew=1.3, transform=PROJ, zorder=126)

    Q = None
    if draw_quiver:
        sk = quiver_skip
        Q = ax.quiver(
            lons[::sk, ::sk], lats[::sk, ::sk],
            qu[::sk, ::sk],   qv[::sk, ::sk],
            scale=scale, scale_units='width', width=0.003,
            color='black', transform=PROJ, zorder=5
        )

    ax.set_facecolor('0.85')

    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.02, 0.98, label,
            transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top', ha='left', zorder=130,
            bbox=props)

    return cf, Q


def draw_xsec_panel(ax, xs_geom, xs_field, xs_ter,
                    cmap, levels, norm, extend, label,
                    show_ylabel=True):
    xs_dist, ter_dist = xs_geom['xs_dist'], xs_geom['ter_dist']
    dist_km = xs_dist[-1]

    kw = dict(levels=levels, cmap=cmap, extend=extend, zorder=2)
    if norm is not None:
        kw['norm'] = norm
    cf = ax.contourf(xs_dist, XS_LEVELS / 1000.0, xs_field, **kw)

    # Terrain fill + outline, start (square) / end (circle) markers, and a
    # dashed line + diamond at the bend, matching Figure 13
    ax.fill_between(ter_dist, xs_ter / 1000.0, 0, color='saddlebrown', zorder=6)
    ax.plot(ter_dist, xs_ter / 1000.0, 'k-', lw=1.8, zorder=7)
    ax.plot(0,       2, marker='s', color='black', ms=7, zorder=10, clip_on=False)
    ax.plot(dist_km, 2, marker='o', color='black', ms=7, zorder=10, clip_on=False)
    for _bk in xs_geom['bend_km']:
        ax.axvline(_bk, color='black', ls='--', lw=1.3, zorder=10)
        ax.plot(_bk, 2, marker='D', color='black', ms=6, zorder=10, clip_on=False)

    ax.set_xlim(0, dist_km)
    ax.set_ylim(1, 6)
    ax.set_xlabel('Distance along cross section (km)')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    if show_ylabel:
        ax.set_ylabel('Height (km MSL)')
    else:
        ax.tick_params(labelleft=False)

    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.02, 0.98, label,
            transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top', ha='left', zorder=130,
            bbox=props)

    return cf


def build_and_save_figure(panels, PROJ, lons, lats, zoom_extent,
                          quiver_skip, scale, quiver_ref,
                          xs_cb_configs, xs_geom, save_path):
    fig = plt.figure(figsize=(18, 10.5), facecolor='white')
    gs  = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.75],
                           wspace=0.06, hspace=-0.18)
    axes    = [fig.add_subplot(gs[0, c], projection=PROJ) for c in range(3)]
    axes_xs = [fig.add_subplot(gs[1, c]) for c in range(3)]

    Q_first = None

    for col_idx, (ax, pdata) in enumerate(zip(axes, panels)):
        lbl = f'({chr(ord("a") + col_idx)}) {COL_TITLES[col_idx]}'
        _, Q = draw_panel(
            ax, pdata['field'], pdata['qu'], pdata['qv'],
            pdata['ter'],
            pdata['hillshade'], lons, lats,
            pdata['cmap'], pdata['levels'], pdata['norm'],
            pdata['extend'], lbl,
            zoom_extent, quiver_skip, scale,
            draw_quiver=pdata['draw_quiver'],
        )
        if Q is not None and Q_first is None:
            Q_first = (ax, Q)

    if Q_first is not None:
        ax_q, Q = Q_first
        ax_q.quiverkey(Q, X=0.75, Y=1.025, U=quiver_ref,
                       label=rf'{quiver_ref} g kg$^{{-1}}$ m s$^{{-1}}$',
                       labelpos='E', coordinates='axes',
                       fontproperties={'size': 9}, zorder=11)

    # ── Row 1: bent cross sections ─────────────────────────────
    # Resolve cartopy's aspect-locked map positions, then place each cross
    # section directly below the map above it (same width, fixed gap) so any
    # empty space left by the map's aspect lock doesn't widen the row gap
    xs_gap = 0.02  # figure fraction between map bottom and cross-section top
    fig.canvas.draw()
    for ax_map, ax_xs in zip(axes, axes_xs):
        pm = ax_map.get_position()
        px = ax_xs.get_position()
        ax_xs.set_position([pm.x0, pm.y0 - xs_gap - px.height, pm.width, px.height])

    cf_xs = [None, None, None]
    for col_idx, (ax, pdata) in enumerate(zip(axes_xs, panels)):
        lbl = f'({chr(ord("d") + col_idx)}) {COL_TITLES[col_idx]}'
        cf_xs[col_idx] = draw_xsec_panel(
            ax, xs_geom, pdata['xs_field'], pdata['xs_ter'],
            pdata['cmap'], pdata['levels'], pdata['norm'],
            pdata['extend'], lbl,
            show_ylabel=(col_idx == 0),
        )

    for col_idx, cb_label, ticks, extend in xs_cb_configs:
        cb = fig.colorbar(cf_xs[col_idx], ax=axes_xs[col_idx],
                          orientation='horizontal', pad=0.14, fraction=0.06,
                          shrink=1.0, extend=extend)
        cb.set_label(cb_label, fontsize=10)
        cb.set_ticks(ticks)
        cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))  # 2.5, -30 (not 2.50, -30.0)
        cb.ax.tick_params(labelsize=9)
        cb.ax.minorticks_off()

    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(f'Saved → {save_path}')


def main():
    plot_level  = PLOT_LEVEL
    quiver_skip = 18
    scale       = 1800

    flux_levels = np.arange(10, 71, 5)
    # Every 5, except ±2.5 around zero so -2.5 to 2.5 can be a white
    # "no meaningful difference" band
    diff_levels = np.concatenate([np.arange(-30, -4, 5), [-2.5, 2.5], np.arange(5, 31, 5)])

    flux_cmap = mpl.colormaps['pyart_HomeyerRainbow'].with_extremes(under='gainsboro')

    # brown = CNTRL less flux, teal = CNTRL more; len+1 colors = bins + under/over ends
    diff_colors = plt.get_cmap('BrBG', len(diff_levels) + 1)(np.arange(len(diff_levels) + 1))
    diff_colors[len(diff_colors) // 2] = (1, 1, 1, 1)  # -2.5 to 2.5 bin is white
    diff_cmap = mpl.colors.ListedColormap(diff_colors)
    diff_norm = mpl.colors.BoundaryNorm(diff_levels, diff_cmap.N, extend='both')

    WRF_path1, WRF_path2 = WRF_PATH1, WRF_PATH2
    Fig_dir = FIG_DIR
    os.makedirs(Fig_dir, exist_ok=True)

    print(f'Level : {plot_level} m MSL')
    print(f'Figs  → {Fig_dir}')

    # Load static fields from the first averaging time step
    f1_static = wrf_file(WRF_path1, AVG_START)
    f2_static = wrf_file(WRF_path2, AVG_START)

    ds1_s = Dataset(f1_static)
    ds2_s = Dataset(f2_static)

    ter_np1 = to_np(getvar([ds1_s], 'ter', timeidx=0))
    ter_np2 = to_np(getvar([ds2_s], 'ter', timeidx=0))

    ter_ref    = getvar([ds1_s], 'ter', timeidx=0)
    lats, lons = latlon_coords(ter_ref)
    lats       = to_np(lats)
    lons       = to_np(lons)

    dx = float(ds1_s.DX)
    dy = float(ds1_s.DY)

    geobounds = wrf.geo_bounds(wrfin=ds1_s)
    zoom_extent = (
        geobounds.bottom_left.lon  + 0.1,
        geobounds.top_right.lon    - 0.1,
        geobounds.bottom_left.lat  + 0.1,
        geobounds.top_right.lat    - 0.1,
    )

    # Bent cross section: distance along the path (km) for the joined legs,
    # separately for vertcross fields and the interpline terrain profile
    z_ref      = getvar([ds1_s], 'z', timeidx=0)
    km_per_leg = [haversine_km(a.lat, a.lon, b.lat, b.lon) for a, b in XS_LEGS]
    n_xs  = [wrf.vertcross(z_ref, z_ref, wrfin=[ds1_s], start_point=a, end_point=b,
                           latlon=True, levels=XS_LEVELS).shape[-1] for a, b in XS_LEGS]
    n_ter = [wrf.interpline(ter_ref, wrfin=[ds1_s], start_point=a, end_point=b,
                            latlon=True).shape[-1] for a, b in XS_LEGS]
    xs_geom = dict(xs_dist=leg_distances(n_xs, km_per_leg),
                   ter_dist=leg_distances(n_ter, km_per_leg),
                   bend_km=list(np.cumsum(km_per_leg)[:-1]))

    ds1_s.close()
    ds2_s.close()

    ls = LightSource(azdeg=315, altdeg=45)
    hillshade1 = ls.hillshade(ter_np1, vert_exag=4, dx=dx, dy=dy)
    hillshade2 = ls.hillshade(ter_np2, vert_exag=4, dx=dx, dy=dy)

    PROJ = ccrs.PlateCarree()

    avg_times = pd.date_range(start=AVG_START, end=AVG_END, freq='2min')
    print(f'\n=== Period 2  ({AVG_START} – {AVG_END}, {len(avg_times)} steps) ===')

    flux_norm = mpl.colors.BoundaryNorm(flux_levels, flux_cmap.N, extend='both')

    diff_label = r'Difference (g kg$^{-1}$ m s$^{-1}$)'
    xs_flux_label = r'Vapor Flux (g kg$^{-1}$ m s$^{-1}$)'
    xs_cb_configs = [
        (0, xs_flux_label, flux_levels, 'both'),
        (1, xs_flux_label, flux_levels, 'both'),
        (2, diff_label,    diff_levels, 'both'),
    ]

    # Accumulate fields over averaging window (every 2-min step → time means)
    sum1  = {k: None for k in ['flux', 'qu', 'qv', 'ter', 'xs_ter']}
    sum2  = {k: None for k in ['flux', 'qu', 'qv', 'ter', 'xs_ter']}
    xs_acc1 = None   # (sum, count) of cross-section flux, NaN-aware
    xs_acc2 = None
    n_avg = 0

    for t in avg_times:
        f1 = wrf_file(WRF_path1, t)
        f2 = wrf_file(WRF_path2, t)
        if not os.path.isfile(f1) or not os.path.isfile(f2):
            print(f'  SKIP {pd.Timestamp(t).strftime("%b %-d %H:%M UTC")} — missing file')
            continue
        print(f'  {pd.Timestamp(t).strftime("%b %-d %H:%M UTC")} …', end=' ')
        ds1 = Dataset(f1)
        ds2 = Dataset(f2)
        flux1, qu1, qv1, ter1, xs_flux1, xs_ter1 = get_flux(ds1, plot_level)
        flux2, qu2, qv2, ter2, xs_flux2, xs_ter2 = get_flux(ds2, plot_level)
        ds1.close()
        ds2.close()

        xs_acc1 = nan_accumulate(xs_acc1, xs_flux1)
        xs_acc2 = nan_accumulate(xs_acc2, xs_flux2)

        for sums, vals in [(sum1, (flux1, qu1, qv1, ter1, xs_ter1)),
                           (sum2, (flux2, qu2, qv2, ter2, xs_ter2))]:
            for key, v in zip(['flux', 'qu', 'qv', 'ter', 'xs_ter'], vals):
                if sums[key] is None:
                    sums[key] = v.copy()
                else:
                    sums[key] += v
        n_avg += 1
        print('done.')

    if n_avg == 0:
        raise FileNotFoundError('No files found for averaging.')

    avg1 = {k: sum1[k] / n_avg for k in sum1}
    avg2 = {k: sum2[k] / n_avg for k in sum2}
    avg_flux_diff = avg1['flux'] - avg2['flux']
    avg_xs1 = nan_mean(xs_acc1)
    avg_xs2 = nan_mean(xs_acc2)

    print(f'\nAveraged {n_avg} steps. Building figure …')

    avg_panels = [
        dict(field=avg1['flux'],  qu=avg1['qu'],  qv=avg1['qv'],
             ter=avg1['ter'], hillshade=hillshade1, cmap=flux_cmap,
             levels=flux_levels,  norm=flux_norm, extend='both',
             draw_quiver=True,
             xs_field=avg_xs1, xs_ter=avg1['xs_ter']),
        dict(field=avg2['flux'],  qu=avg2['qu'],  qv=avg2['qv'],
             ter=avg1['ter'], hillshade=hillshade2, cmap=flux_cmap,
             levels=flux_levels,  norm=flux_norm, extend='both',
             draw_quiver=True,
             xs_field=avg_xs2, xs_ter=avg2['xs_ter']),
        dict(field=avg_flux_diff, qu=avg1['qu'],  qv=avg1['qv'],
             ter=avg1['ter'], hillshade=hillshade1, cmap=diff_cmap,
             levels=diff_levels,  norm=diff_norm,  extend='both',
             draw_quiver=False,
             xs_field=avg_xs1 - avg_xs2, xs_ter=avg1['xs_ter']),
    ]

    build_and_save_figure(avg_panels, PROJ, lons, lats, zoom_extent,
                          quiver_skip, scale, 50,
                          xs_cb_configs, xs_geom,
                          os.path.join(Fig_dir, 'Fig_15.png'))

    print('Done.')


if __name__ == '__main__':
    main()
