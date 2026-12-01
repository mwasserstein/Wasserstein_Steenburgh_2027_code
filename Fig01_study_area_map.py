"""
Figure 1: Study-area map
========================
Creates a 2-panel publication figure:
  (a) Northern Utah / Central Wasatch with topography and labeled mountain ranges
  (b) West-to-east terrain cross section through the Wasatch at Alta's latitude

Output: Fig/Fig_01.png
"""

import os
import sys
import time
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib import colors
import cartopy.crs as ccrs
from cartopy.io.img_tiles import GoogleTiles
import xarray as xr


# ── Paths ────────────────────────────────────────────────────────────────────

TERRAIN_FILE_NUTAH   = 'PATH/TO/DATA/nutahterrain_USGS30m.nc'
LAKES_SHP            = 'PATH/TO/DATA/utah-lakes/LakesNHDHighRes.shp'
STATES_SHP           = 'PATH/TO/DATA/state-shapefiles/state.shp'
# Figures are written to Fig/ next to this script
FIG_DIR              = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fig')
os.makedirs(FIG_DIR, exist_ok=True)
OUTPUT_FIG           = os.path.join(FIG_DIR, 'Fig_01.png')

# ── Map background ────────────────────────────────────────────────────────────
# Options: 'topo' (OpenTopoMap), 'hillshade', or 'hillshade-dark' (ESRI ArcGIS)
# Terms of use: https://www.arcgis.com/home/item.html?id=9c5370d0b54f4de1b48a3792d7377ff2
MAP_BACKGROUND = 'hillshade-dark'


# ── Tile image class ──────────────────────────────────────────────────────────

class ShadedReliefESRI(GoogleTiles):
    """Cartopy tile source that switches between OpenTopoMap and ESRI hillshade."""

    def _image_url(self, tile):
        x, y, z = tile
        if MAP_BACKGROUND == 'topo':
            return f'https://a.tile.opentopomap.org/{z}/{x}/{y}.png'
        elif MAP_BACKGROUND == 'hillshade':
            return (
                'https://server.arcgisonline.com/ArcGIS/rest/services/'
                f'World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}.jpg'
            )
        elif MAP_BACKGROUND == 'hillshade-dark':
            return (
                'https://services.arcgisonline.com/arcgis/rest/services/'
                f'Elevation/World_Hillshade_Dark/MapServer/tile/{z}/{y}/{x}.jpg'
            )
        else:
            sys.exit(f'Unknown MAP_BACKGROUND: {MAP_BACKGROUND}')


# ── Load terrain data ─────────────────────────────────────────────────────────

t0 = time.time()

# Northern Utah (30 m USGS DEM) — coords named 'lat'/'lon'
ds_nutah = xr.open_dataset(TERRAIN_FILE_NUTAH, decode_times=False)
ds_nutah = ds_nutah.sel(lat=slice(41.4, 39.71), lon=slice(-113.2, -111.2))
topo_CW  = ds_nutah['elevation'].values
lons_CW  = ds_nutah['lon'].values
lats_CW  = ds_nutah['lat'].values


# ── Load Utah lakes (filter to lakes ≥ 10 km², drop incomplete records) ───────
# Source: https://gis.utah.gov/data/water/lakes-rivers-dams/
lakes_gdf = gpd.read_file(LAKES_SHP)
lakes_gdf = lakes_gdf.loc[lakes_gdf['AreaSqKm'] >= 10.0].dropna()

# ── Load western US states (for the panel-a locator inset) ───────────────────
# Source: https://earthworks.stanford.edu/catalog/stanford-vt021tk4894
states_gdf = gpd.read_file(STATES_SHP)
states_gdf = states_gdf[states_gdf['STATE'].isin(
    ['Utah', 'Nevada', 'Colorado', 'Idaho', 'Wyoming', 'Arizona', 'New Mexico',
     'California', 'Montana', 'Oregon', 'Washington']
)]


# ── Helper: truncate a colormap to a sub-range ────────────────────────────────

def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    """Return a new colormap using only [minval, maxval] of cmap."""
    return colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n)),
    )

# Drop the lowest 23 % of 'terrain' so water-blue hues don't appear on land
cmap_topo = truncate_colormap(plt.get_cmap('terrain'), minval=0.23, maxval=1.0)


# ── Location coordinates used in this figure ─────────────────────────────────

# Nearby sites
CLN_lat, CLN_lon = 40.5763,  -111.6383   # CLN gauge
KSLC_lat, KSLC_lon = 40.77069, -111.96503  # Salt Lake City International Airport
LP_lat, LP_lon = 40.5267, 248.2448 - 360.   # Lone Peak (248.2448°E = -111.7552°)

# Nearest ERA5 0.25° grid point to KSLC (matches .sel(method='nearest') in Plot_Time_Height.py)
ERA5_lat = float(np.round(KSLC_lat / 0.25) * 0.25)
ERA5_lon = float(np.round(KSLC_lon / 0.25) * 0.25)

# Labeled mountain ranges on the N-Utah map
OQR_lat, OQR_lon = 40.495,   -112.23     # Oquirrh Range
STN_lat, STN_lon = 40.502,   -112.633    # Stansbury Range
CenW_lat, CenW_lon = 40.92,   -111.48     # Central Wasatch label position
LCC_label_lat, LCC_label_lon = 40.82, -111.80  # Little Cottonwood Canyon label position (left of Central Wasatch)
LCC_tip_lat,   LCC_tip_lon   = 40.575, -111.68 # LCC arrow tip (in the canyon)
SLV_lat, SLV_lon = 40.63,   -111.95     # Salt Lake Valley label
TV_lat,  TV_lon  = 40.58,    -112.35     # Tooele Valley label
SkV_lat, SkV_lon = 40.7,   -112.75     # Skull Valley label
UV_lat,  UV_lon  = 40.17,   -111.75     # Utah Valley label (east of Utah Lake, Orem/Provo)
AR_lat,  AR_lon  = 40.535,  -111.69     # Alpine Ridge (arrow tip; ridge S of Little Cottonwood)
AR_label_lat, AR_label_lon = 40.33, -111.60  # Alpine Ridge label position

# Latitude of the west-east cross section (coincides with Alta ski resort)
CROSS_LAT = 40.5777   # °N


# ── Figure layout ─────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(15, 15))
# Row 0 (top): N-Utah map
# Row 1 (bottom): cross-section profile
gs  = gridspec.GridSpec(2, 1, height_ratios=[1.6, 1])
ax1 = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())   # (a) N. Utah map
ax2 = fig.add_subplot(gs[1])                                   # (b) Cross section

# Shared contour levels for the map panel (m)
ELEV_MIN, ELEV_MAX, ELEV_INT = -50, 3500, 100
elev_levels = range(ELEV_MIN, ELEV_MAX, ELEV_INT)

# Shared label-box style for mountain ranges
range_box = dict(boxstyle='round', facecolor='white', alpha=0.4, ec='gray')
UV_box    = dict(boxstyle='round', facecolor='white', alpha=0.7, ec='gray')  # more opaque for Utah Valley over Utah Lake
# Panel-letter box style
panel_box = dict(boxstyle='round', facecolor='white', alpha=0.8)
LABEL_FS  = 16   # fontsize for on-map labels
# White outline (halo) applied to all on-map text, matching the KSLC label
WHITE_HALO = [path_effects.Stroke(linewidth=2.5, foreground='white'),
              path_effects.Normal()]


# Region labels
def outlined_text(ax, lon, lat, text, fs, rotation=0, **kwargs):
    """Draw black text with a white outline for legibility over terrain."""
    t = ax.text(lon, lat, text, fontsize=fs, color='black',
                transform=ccrs.PlateCarree(), zorder=100,
                ha='center', va='center', rotation=rotation,
                path_effects=WHITE_HALO, **kwargs)
    return t


# ── Panel (a): Northern Utah / Central Wasatch map ───────────────────────────

ax1.set_extent([lons_CW.min(), lons_CW.max(), lats_CW.min(), lats_CW.max()],
               crs=ccrs.PlateCarree())
ax1.add_image(ShadedReliefESRI(), 10, zorder=1)   # higher zoom for local panel

terrain_fill = ax1.contourf(
    lons_CW, lats_CW, topo_CW,
    levels=elev_levels, vmin=ELEV_MIN, vmax=ELEV_MAX,
    extend='max', alpha=1, antialiased=True,
    cmap=cmap_topo, zorder=2, transform=ccrs.PlateCarree(),
)

# Lakes
ax1.add_geometries(lakes_gdf.geometry, ccrs.PlateCarree(),
                   zorder=3, linewidth=1, facecolor='midnightblue')

# Locator inset (bottom-left of panel a): western US states with a rectangle
# showing where this panel's domain sits
axins = ax1.inset_axes([0.02, 0.02, 0.2, 0.2],
                       projection=ccrs.PlateCarree(), transform=ax1.transAxes)
axins.set_extent([-124.8, -102.0, 31.0, 49.2], crs=ccrs.PlateCarree())
axins.set_facecolor('none')
axins.spines['geo'].set_visible(False)

# Add states of interest
# Source: https://earthworks.stanford.edu/catalog/stanford-vt021tk4894
axins.add_geometries(states_gdf.geometry, ccrs.PlateCarree(),
                     zorder=3, linewidth=1, facecolor='darkgrey', edgecolor='white')

# Rectangle marking the extent of the main N-Utah panel
inset_bounding_lons = [lons_CW.min(), lons_CW.min(), lons_CW.max(), lons_CW.max()]
inset_bounding_lats = [lats_CW.min(), lats_CW.max(), lats_CW.max(), lats_CW.min()]
inset_poly_corners  = np.column_stack([inset_bounding_lons, inset_bounding_lats])
axins.add_patch(mpatches.Polygon(
    inset_poly_corners, closed=True,
    fc='none', ec='red', lw=1.5, zorder=4, transform=ccrs.PlateCarree(),
))

# Great Salt Lake label (split across three text calls to follow the shoreline)
for lon, lat, word in [(-112.7, 41.30, 'Great'),
                        (-112.5, 41.125, 'Salt'),
                        (-112.38, 40.95, 'Lake')]:
    outlined_text(ax1, lon, lat, word, fs=16)

# Labeled mountain ranges (white semi-transparent box for legibility)
ax1.text(-112.96, 40.53, 'Cedars', fontsize=LABEL_FS, color='black',
         transform=ccrs.PlateCarree(), zorder=201,
         ha='center', va='center', rotation=0, bbox=range_box,
         path_effects=WHITE_HALO)

ax1.text(OQR_lon, OQR_lat, 'Oquirrhs', fontsize=LABEL_FS, color='black',
         transform=ccrs.PlateCarree(), zorder=201,
         ha='center', va='center', rotation=0, bbox=range_box,
         path_effects=WHITE_HALO)

ax1.text(STN_lon, STN_lat, 'Stansburys', fontsize=LABEL_FS, color='black',
         transform=ccrs.PlateCarree(), zorder=201,
         ha='center', va='center', rotation=0, bbox=range_box,
         path_effects=WHITE_HALO)

# Salt Lake Valley (SLV) — white-outlined label (no box so it reads on dark terrain)
slv_t = ax1.text(SLV_lon, SLV_lat, 'Salt\nLake\nValley', fontsize=LABEL_FS, color='black',
                 transform=ccrs.PlateCarree(), zorder=800, ha='center', va='center')
slv_t.set_path_effects(WHITE_HALO)

# Tooele Valley (TV) — white-outlined label (no box so it reads on dark terrain)
tv_t = ax1.text(TV_lon-0.06, TV_lat, 'Tooele\nValley', fontsize=LABEL_FS, color='black',
                transform=ccrs.PlateCarree(), zorder=800, ha='center', va='center')
tv_t.set_path_effects(WHITE_HALO)

# Skull Valley (SkV) — white-outlined label (no box so it reads on dark terrain)
skv_t = ax1.text(SkV_lon, SkV_lat, 'Skull\nValley', fontsize=LABEL_FS, color='black',
                 transform=ccrs.PlateCarree(), zorder=800, ha='center', va='center')
skv_t.set_path_effects(WHITE_HALO)

# Utah Valley (UV) — boxed label, same style as the ranges
ax1.text(UV_lon, UV_lat, 'Utah\nValley', fontsize=LABEL_FS, color='black',
         transform=ccrs.PlateCarree(), zorder=201,
         ha='center', va='center', rotation=0, bbox=UV_box,
         path_effects=WHITE_HALO)

# Bounding box outlining the Central Wasatch
CenW_box_lats = [40.49, 40.74, 40.74, 40.49]
CenW_box_lons = [-111.8, -111.8, -111.51, -111.51]
ax1.add_patch(mpatches.Polygon(
    np.column_stack([CenW_box_lons, CenW_box_lats]), closed=True,
    ec='black', fc='none', lw=2.5, transform=ccrs.PlateCarree(), zorder=150,
))

# Central Wasatch label with a thin arrow to the top edge of the box
ax1.annotate(
    'Central\nWasatch',
    xy=(-111.59, 40.74), xycoords='data',           # arrow tip (top edge of box)
    xytext=(CenW_lon, CenW_lat), textcoords='data',  # label position
    arrowprops=dict(arrowstyle='simple,head_length=0.594,head_width=0.405,tail_width=0.108',
                    facecolor='black', edgecolor='white', linewidth=0.8),
    fontsize=LABEL_FS, color='black', ha='center', va='center',
    bbox=range_box, transform=ccrs.PlateCarree(), zorder=501,
).set_path_effects(WHITE_HALO)

# Little Cottonwood Canyon label with a skinnier arrow coming from the southwest
lcc_t = ax1.text(LCC_label_lon, LCC_label_lat, 'Little\nCottonwood\nCanyon', fontsize=LABEL_FS-4,
                 color='black', transform=ccrs.PlateCarree(), zorder=100,
                 ha='center', va='center', rotation=0, bbox=range_box)
lcc_t.set_path_effects(WHITE_HALO)

# x, y, dx, dy — tail sits just below the label, tip lands in the canyon
LCC_tail_lon, LCC_tail_lat = LCC_label_lon + 0.02, LCC_label_lat - 0.07
ax1.arrow(LCC_tail_lon, LCC_tail_lat,
          LCC_tip_lon - LCC_tail_lon, LCC_tip_lat - LCC_tail_lat,
          head_width=0.03, width=0.008, length_includes_head=True,
          fc='black', ec='white', linewidth=0.8,
          transform=ccrs.PlateCarree(), zorder=300)   # above the Central Wasatch box

# line marking the cross-section latitude (Panel b) — stands out against
# the terrain colormap's greens/browns and the lakes' blue better than red does
lati_cross = np.argmin(np.abs(lats_CW - CROSS_LAT))
lon_min_cross, lon_max_cross = -113.40, -111.31
inds_cross = np.where((lons_CW > lon_min_cross) & (lons_CW < lon_max_cross))[0]
ax1.plot(
    [lons_CW[inds_cross[0]], lons_CW[inds_cross[-1]]],
    [lats_CW[lati_cross], lats_CW[lati_cross]],
    color='#69cbcf', marker='o', linewidth=3, zorder=200, transform=ccrs.PlateCarree(),
)

# Annotated points of interest (star marker + arrow label)
def annotate_poi(ax, lon, lat, label, text_offset, color='black', ha='left', va='baseline',
                 marker='*', markercolor=None, markersize=12, arrow_scale=1.0):
    """Plot a marker (star by default) at (lon, lat) and add an arrow annotation.
    arrow_scale < 1 makes the arrow skinnier (scales head and tail widths)."""
    ax.plot(lon, lat, marker=marker, color=markercolor or color, markersize=markersize,
            markeredgecolor='black', transform=ccrs.PlateCarree(), zorder=500)
    t = ax.annotate(
        text=label,
        xy=(lon, lat),
        xytext=text_offset,
        color=color,
        fontsize=LABEL_FS,
        ha=ha,
        va=va,
        # Filled black arrow with a thin white edge, matching the Little
        # Cottonwood Canyon arrow (sizes in units of the label fontsize)
        arrowprops=dict(arrowstyle='simple,head_length={:.3f},head_width={:.3f},tail_width={:.3f}'.format(
                            1.1 * arrow_scale, 0.75 * arrow_scale, 0.2 * arrow_scale),
                        facecolor='black', edgecolor='white', linewidth=0.8),
        transform=ccrs.PlateCarree(),
        zorder=501,
    )
    t.set_path_effects(WHITE_HALO)

annotate_poi(ax1, CLN_lon, CLN_lat, 'Alta\nCollins', (CLN_lon + 0.27, CLN_lat - 0.10), ha = 'center')

# Alpine Ridge — boxed label (range style) with a skinny arrow to the ridge,
# placed in the space vacated by the Alta Collins label
ax1.annotate(
    text='Alpine\nRidge', xy=(AR_lon, AR_lat), xytext=(AR_label_lon, AR_label_lat),
    fontsize=LABEL_FS, color='black', ha='center', va='center',
    bbox=range_box,
    arrowprops=dict(arrowstyle='simple,head_length=0.594,head_width=0.405,tail_width=0.108',
                    facecolor='black', edgecolor='white', linewidth=0.8),
    transform=ccrs.PlateCarree(), zorder=501,
).set_path_effects(WHITE_HALO)
annotate_poi(ax1, KSLC_lon, KSLC_lat, 'KSLC',
             (KSLC_lon - 0.15, KSLC_lat + 0.08), arrow_scale=0.54)
# Lone Peak: triangle (summit) marker, label to the southwest (old LCC label spot)
annotate_poi(ax1, LP_lon, LP_lat, 'Lone\nPeak', (-111.88, 40.40),
             ha='center', va='center', marker='^', markersize=10, arrow_scale=0.54)
# ERA5 grid point: marker only, no label/arrow
ax1.plot(ERA5_lon, ERA5_lat, marker='s', color='#D62728', markersize=9,
         markeredgecolor='black', transform=ccrs.PlateCarree(), zorder=500)


# ── Panel (b): West-to-east terrain cross section ────────────────────────────

cross_topo = topo_CW[lati_cross, inds_cross[0]:inds_cross[-1]]
# lons_CW is ascending (west to east), so cross_topo already runs west (index 0)
# to east (last index) — plot it in that order so west is on the left.
cross_lons = lons_CW[inds_cross[0]:inds_cross[-1]]
# Along-cross-section distance (km) from the west end, using a simple
# equirectangular approximation (valid since the section runs along a
# single latitude line).
x = (cross_lons - cross_lons[0]) * 111.32 * np.cos(np.radians(CROSS_LAT))

ax2.fill_between(x, cross_topo, color='saddlebrown')
ax2.plot(x, cross_topo, color='black')

ax2.set_facecolor('gainsboro')
ax2.set_ylim(1000, 3500)
ax2.set_xlim(x[0], x[-1])
ax2.set_ylabel('Elevation (m)', fontsize=15)
ax2.set_xlabel('Distance along cross section (km)', fontsize=15)
ax2.set_yticks(np.arange(1000, 3501, 500))
ax2.tick_params(axis='both', labelsize=15)

# Range labels inside the cross section (white text on brown fill)
for x_pos, label in [(20.0, 'Cedars'),
                     (49.4, 'Stansburys'),
                     (88.1, 'Oquirrhs'),
                     (135, 'Wasatch')]:
    if label == 'Stansburys':
        ax2.text(x_pos, 1600, label, fontsize=24, color='white',
             zorder=100, ha='center', va='center', rotation=90)
    elif label == 'Wasatch':
        ax2.text(x_pos, 1800, label, fontsize=24, color='white',
             zorder=100, ha='center', va='center', rotation=90)
    else:
        ax2.text(x_pos, 1500, label, fontsize=24, color='white',
                zorder=100, ha='center', va='center', rotation=90)

# North arrow and panel labels
ax1.text(0.98, 0.98, u'▲\nN', ha='center', va='top',
         fontsize=200/12, zorder=4, transform=ax1.transAxes)
ax1.text(0.01, 0.98, '(a)', transform=ax1.transAxes,
         bbox=panel_box, fontsize=12, fontweight='bold', va='top', zorder=130)
ax2.text(0.01, 0.98, '(b)', transform=ax2.transAxes,
         bbox=panel_box, fontsize=12, fontweight='bold', va='top', zorder=130)


# ── Shared colorbar (elevation) ────────────────────────────────────────────────
# inset_axes anchored to ax1's own bbox (via transAxes) so the colorbar tracks
# ax1's actual on-figure position/height exactly, even if the layout shifts —
# unlike a plt.axes([...]) box placed at hardcoded figure-relative coordinates.

cax = inset_axes(
    ax1, width='2.5%', height='100%', loc='lower left',
    bbox_to_anchor=(1.03, 0.0, 1, 1), bbox_transform=ax1.transAxes, borderpad=0,
)
cb  = fig.colorbar(terrain_fill, cax=cax, orientation='vertical')
cb.set_label('Elevation (m)', fontsize=15)
cb.ax.tick_params(labelsize=15)


# ── Final layout and save ─────────────────────────────────────────────────────

plt.subplots_adjust(hspace=0.05)

# ax1 is a GeoAxes with an equal-aspect PlateCarree projection, so cartopy
# shrinks its width to preserve aspect once drawn — leaving it narrower than
# its gridspec cell and narrower than ax2. Force ax2 to match ax1's actual
# on-figure x-extent so both panels line up at the same width.
fig.canvas.draw()
pos1 = ax1.get_position()
pos2 = ax2.get_position()
ax2.set_position([pos1.x0, pos2.y0, pos1.width, pos2.height])

plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches='tight')
print(f'Saved: {OUTPUT_FIG}')
print(f'Plotting time: {time.time() - t0:.1f} s')
