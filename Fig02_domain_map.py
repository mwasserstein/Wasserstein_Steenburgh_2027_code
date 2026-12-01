"""
Figure 2: WRF domain map
========================
Plots the three nested WRF domains with terrain shading, plus insets of the
innermost (d03) domain terrain for the CNTRL and NOUP simulations with the
Stansbury, Oquirrh, and Wasatch analysis boxes outlined.

Output: Fig/Fig_02.png
"""

import time
import glob
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from matplotlib import colors
from netCDF4 import Dataset
from wrf import cartopy_xlim, cartopy_ylim, geo_bounds, get_cartopy, getvar

t0  = time.time()

# ── paths ─────────────────────────────────────────────────────────────────────
# Directories containing the wrfout_d0* files for each simulation
WRF_path    = 'PATH/TO/DATA/CNTRL/'   # main domain map + first d03 inset
WRF_path_r2 = 'PATH/TO/DATA/NOUP/'    # second d03 inset
label1, label2 = 'CNTRL', 'NOUP'

# Figures are written to Fig/ next to this script
Fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
OUTPUT_FIG = os.path.join(Fig_dir, 'Fig_02.png')

# ── load data ─────────────────────────────────────────────────────────────────
data_files_d01 = sorted(glob.glob(WRF_path + '*wrfout_d01*'))
data_files_d02 = sorted(glob.glob(WRF_path + '*wrfout_d02*'))
data_files_d03 = sorted(glob.glob(WRF_path + '*wrfout_d03*'))

ncfile_d01 = Dataset(data_files_d01[0])
ncfile_d02 = Dataset(data_files_d02[0])
ncfile_d03 = Dataset(data_files_d03[0])

d_01_gridspacing = ncfile_d01.DX / 1000
d_02_gridspacing = ncfile_d02.DX
d_03_gridspacing = ncfile_d03.DX

ter_d01 = getvar(ncfile_d01, 'ter')
ter_d02 = getvar(ncfile_d02, 'ter')
ter_d03 = getvar(ncfile_d03, 'ter')

LU_INDEX_d01 = getvar(ncfile_d01, 'LU_INDEX', timeidx=-1)

cart_proj = get_cartopy(wrfin=ncfile_d01)

xlim_d01, ylim_d01 = cartopy_xlim(wrfin=ncfile_d01), cartopy_ylim(wrfin=ncfile_d01)
xlim_d02, ylim_d02 = cartopy_xlim(wrfin=ncfile_d02), cartopy_ylim(wrfin=ncfile_d02)
xlim_d03, ylim_d03 = cartopy_xlim(wrfin=ncfile_d03), cartopy_ylim(wrfin=ncfile_d03)

geobounds = geo_bounds(wrfin=ncfile_d03)
bottom_latitude = geobounds.bottom_left.lat
left_longitude  = geobounds.bottom_left.lon
top_latitude    = geobounds.top_right.lat
right_longitude = geobounds.top_right.lon

# ── load d03 for run2 (second inset) ─────────────────────────────────────────
data_files_d03_r2 = sorted(glob.glob(WRF_path_r2 + '*wrfout_d03*'))
ncfile_d03_r2 = Dataset(data_files_d03_r2[0])  # static fields (terrain), so any output time works
ter_d03_r2 = getvar(ncfile_d03_r2, 'ter')
xlim_d03_r2, ylim_d03_r2 = cartopy_xlim(wrfin=ncfile_d03_r2), cartopy_ylim(wrfin=ncfile_d03_r2)
geobounds_r2 = geo_bounds(wrfin=ncfile_d03_r2)
bottom_latitude_r2 = geobounds_r2.bottom_left.lat
left_longitude_r2  = geobounds_r2.bottom_left.lon
top_latitude_r2    = geobounds_r2.top_right.lat
right_longitude_r2 = geobounds_r2.top_right.lon

# ── terrain prep ──────────────────────────────────────────────────────────────
# mask ocean cells so they render as the axes background color. This run's d01
# ocean cells carry spurious positive terrain heights, so we key off the MODIS
# land-use "water" category (16). To keep inland water bodies (Utah Lake, Mono
# Lake, Pyramid Lake, etc.) shaded, take only the water connected to
# the domain edge — i.e. the Pacific — via a connected-components flood fill.
water = (LU_INDEX_d01.values == 16)
labels, _ = ndimage.label(water)
edge_labels = np.unique(np.concatenate([labels[:, 0], labels[0, :], labels[-1, :]]))
edge_labels = edge_labels[edge_labels != 0]
ocean = np.isin(labels, edge_labels)
ter_d01_adj = ter_d01.copy(data=np.where(ocean, np.nan, ter_d01.values))

def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    return colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n)))

new_cmap = truncate_colormap(plt.get_cmap('terrain'), 0.23, 1)
c_levels = range(-50, 3500, 100)
props = dict(boxstyle='square', facecolor='white', alpha=1, ec='gray')

# ── mountain boxes (d03 grid indices) ───────────────────────────────────────
MOUNTAIN_BOXES = {
    'Stansburys': dict(we_s=123, we_e=189, sn_s=214, sn_e=376),
    'Oquirrhs':   dict(we_s=230, we_e=302, sn_s=200, sn_e=373),
    'Wasatch':    dict(we_s=380, we_e=460, sn_s=280, sn_e=370),
}

def draw_mountain_boxes(ax, xlong, xlat, color='black', lw=1.2, linestyle='--',
                        label=False, label_fontsize=7):
    """Outline each MOUNTAIN_BOX by tracing its perimeter along d03 grid points."""
    for name, b in MOUNTAIN_BOXES.items():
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
        ax.plot(lon_edge, lat_edge, transform=ccrs.PlateCarree(),
                color=color, lw=lw, linestyle=linestyle, zorder=250)
        if label:
            # place the label just outside the top edge, centered on the box
            lon_top = 0.5 * (xlong[b['sn_e'], b['we_s']] + xlong[b['sn_e'], b['we_e']])
            lat_top = 0.5 * (xlat[b['sn_e'], b['we_s']] + xlat[b['sn_e'], b['we_e']])
            ax.text(lon_top, lat_top, name, transform=ccrs.PlateCarree(),
                    fontsize=label_fontsize, ha='center', va='bottom',
                    fontweight='bold', color=color, zorder=260, bbox=props)

# ── figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(8, 8), facecolor='white', edgecolor='k')
ax1 = plt.axes(projection=cart_proj)

ax1.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.5,  zorder=100)
ax1.add_feature(cfeature.STATES.with_scale('50m'),    linewidth=0.25, zorder=100)
ax1.add_feature(cfeature.BORDERS.with_scale('50m'),   linewidth=0.25, zorder=100)

margin_x = (xlim_d01[1] - xlim_d01[0]) / 15
margin_y = (ylim_d01[1] - ylim_d01[0]) / 15
ax1.set_xlim([xlim_d01[0] - margin_x, xlim_d01[1] + margin_x])
ax1.set_ylim([ylim_d01[0] - margin_y, ylim_d01[1] + margin_y])

ax1.set_facecolor('gainsboro')
ax1.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='lightblue', zorder=0)

# d01
ax1.add_patch(mpl.patches.Rectangle(
    (xlim_d01[0], ylim_d01[0]), xlim_d01[1]-xlim_d01[0], ylim_d01[1]-ylim_d01[0],
    fill=None, lw=3, edgecolor='black', zorder=10))
ax1.contourf(ter_d01.XLONG.values, ter_d01.XLAT.values, ter_d01_adj.values,
             cmap=new_cmap, transform=ccrs.PlateCarree(), levels=c_levels, extend='both',
             alpha = 1)

# d02
ax1.add_patch(mpl.patches.Rectangle(
    (xlim_d02[0], ylim_d02[0]), xlim_d02[1]-xlim_d02[0], ylim_d02[1]-ylim_d02[0],
    fill=None, lw=3, edgecolor='black', zorder=10))
ax1.contourf(ter_d02.XLONG.values, ter_d02.XLAT.values, ter_d02.values,
             cmap=new_cmap, transform=ccrs.PlateCarree(), levels=c_levels, extend='both',
             alpha = 1)

# d03
ax1.add_patch(mpl.patches.Rectangle(
    (xlim_d03[0], ylim_d03[0]), xlim_d03[1]-xlim_d03[0], ylim_d03[1]-ylim_d03[0],
    fill=None, lw=3, edgecolor='black', zorder=10))
ter = ax1.contourf(ter_d03.XLONG.values, ter_d03.XLAT.values, ter_d03.values,
                   cmap=new_cmap, transform=ccrs.PlateCarree(), levels=c_levels, extend='both',
                   alpha = 1)

# colorbar
cax = plt.axes([0.127, 0.18, 0.7685, 0.02])
plt.colorbar(ter, cax=cax, orientation='horizontal', label='Terrain Height (m)')

# grid-spacing labels
ax1.text((xlim_d01[0] + (xlim_d01[1]-xlim_d01[0])*0.05) - 50000,
         (ylim_d01[0] + (ylim_d01[1]-ylim_d01[0])*1.02) - 120000,
         f'{d_01_gridspacing} km', size=12, color='black', zorder=500, bbox=props)
ax1.text(xlim_d02[0] + (xlim_d02[1]-xlim_d02[0])*0.05,
         5000 + ylim_d02[0] + (ylim_d02[1]-ylim_d02[0])*1.1,
         f'{int(d_02_gridspacing)} m', size=12, color='black', zorder=500, bbox=props)
ax1.text(xlim_d03[0] - 27000,
         38000 + ylim_d03[0] + (ylim_d03[1]-ylim_d03[0])*1.05,
         f'{int(d_03_gridspacing)} m', size=12, color='black', zorder=500, bbox=props)

# inset top-right: d03 for the main run
axins = fig.add_axes([0.67, 0.55, 0.22, 0.22], projection=cart_proj)
axins.set_extent([left_longitude, right_longitude, bottom_latitude, top_latitude],
                 crs=ccrs.PlateCarree())
axins.contourf(ter_d03.XLONG.values, ter_d03.XLAT.values, ter_d03.values,
               cmap=new_cmap, transform=ccrs.PlateCarree(), levels=c_levels, extend='both')
axins.add_patch(mpl.patches.Rectangle(
    (xlim_d03[0], ylim_d03[0]), xlim_d03[1]-xlim_d03[0], ylim_d03[1]-ylim_d03[0],
    fill=None, lw=4, edgecolor='black'))
draw_mountain_boxes(axins, ter_d03.XLONG.values, ter_d03.XLAT.values)
axins.set_xticks([])
axins.text(0.425, 0.95, f'{label1} 300 m', transform=axins.transAxes,
           fontsize=7, ha='right', va='top', zorder=500, bbox=props)

# inset bottom-right: d03 for run2
axins2 = fig.add_axes([0.67, 0.22, 0.22, 0.22], projection=cart_proj)
axins2.set_extent([left_longitude_r2, right_longitude_r2, bottom_latitude_r2, top_latitude_r2],
                  crs=ccrs.PlateCarree())
axins2.contourf(ter_d03_r2.XLONG.values, ter_d03_r2.XLAT.values, ter_d03_r2.values,
                cmap=new_cmap, transform=ccrs.PlateCarree(), levels=c_levels, extend='both')
axins2.add_patch(mpl.patches.Rectangle(
    (xlim_d03_r2[0], ylim_d03_r2[0]), xlim_d03_r2[1]-xlim_d03_r2[0], ylim_d03_r2[1]-ylim_d03_r2[0],
    fill=None, lw=4, edgecolor='black'))
draw_mountain_boxes(axins2, ter_d03_r2.XLONG.values, ter_d03_r2.XLAT.values)
axins2.set_xticks([])
axins2.text(0.40, 0.95, f'{label2} 300 m', transform=axins2.transAxes,
            fontsize=7, ha='right', va='top', zorder=500, bbox=props)

# ── save ──────────────────────────────────────────────────────────────────────
os.makedirs(Fig_dir, exist_ok=True)
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches='tight')
print(f'Saved: {OUTPUT_FIG}')
plt.close()
print(f'Plotting time: {time.time() - t0:.1f} s')
