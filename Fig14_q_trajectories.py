#!/usr/bin/env python3
"""
Figure 14: Period 2 specific humidity along central Wasatch back-trajectories
============================================================================
Four-panel (2x2) specific-humidity figure for the back-trajectories
released at 3500 m MSL above the central Wasatch every hour from 2300 UTC
23 Jan through 0400 UTC 24 Jan 2017 (Period 2), CNTRL (left) | NOUP (right):

    Row 0:  Q along each trajectory (lines)
    Row 1:  Q gridded onto a 40 x 40 lon/lat grid (mean of every trajectory
            point in each cell, contourf)

The black vertical line marks the longitude used to compute Q depletion
(domain entry -> LON_THRESHOLD crossing); per-trajectory and summary
depletion stats (absolute and percent) are printed to the terminal.

The back-trajectories are not computed here. They were precomputed with
LAGRANTO (Sprenger and Wernli 2015) from the CNTRL and NOUP d03 output
and are read from the LAGRANTO output files
traj.txy.<YYYYMMDD_HHMM>_central_wasatch (one file per release time)
by traj_io.py.

Colormap: truncated YlGnBu for Q (dry = yellow-green, moist = dark blue).

Output: Fig/Fig_14.png
"""

import glob
import os

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import wrf
from netCDF4 import Dataset
import metpy.calc as mpcalc
from metpy.units import units

from traj_io import load_trajectories

# ── Settings ──────────────────────────────────────────────────────────────────
r1, r2    = "CNTRL", "NOUP"          # left, right column
TRAJ_TYPE = "central_wasatch"        # trajectory release site (file suffix)
HEIGHT    = [3500]                   # release heights (m MSL) to use

# Period 2 release times, "YYYYMMDD_HHMM"
REF_TIMES = [
    "20170123_2300",
    "20170124_0000",
    "20170124_0100",
    "20170124_0200",
    "20170124_0300",
    "20170124_0400",
]

LON_THRESHOLD = -111.92  # Q-depletion crossing longitude (see compute_moisture_depletion)

# ── Paths ─────────────────────────────────────────────────────────────────────
# Directories containing the d03 wrfout files for each simulation
WRF_DIRS = {
    "CNTRL": "PATH/TO/DATA/CNTRL/",
    "NOUP":  "PATH/TO/DATA/NOUP/",
}

# LAGRANTO back-trajectory file for one run and release time
def traj_file_for(run, ref):
    return f"PATH/TO/DATA/{run}/LAGRANTO/traj.txy.{ref}_{TRAJ_TYPE}"

# Figures are written to Fig/ next to this script
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Fig")


def get_wrf_extent(run, adj=0.1):
    """Return [left_lon, right_lon, bottom_lat, top_lat] from wrf.geo_bounds.
    adj trims each edge inward by that many degrees."""
    run_dir = WRF_DIRS[run]
    files   = sorted(glob.glob(os.path.join(run_dir, "wrfout_d03_*")))
    ds      = Dataset(files[0])
    gb      = wrf.geo_bounds(wrfin=ds)
    ds.close()
    return [gb.bottom_left.lon  + adj,
            gb.top_right.lon    - adj,
            gb.bottom_left.lat  + adj,
            gb.top_right.lat    - adj]

# ── WRF terrain / lake background ─────────────────────────────────────────────
def load_wrf_background(run):
    """
    Load in basic information from the wrf dataset
    """
    run_dir = WRF_DIRS[run]
    files   = sorted(glob.glob(os.path.join(run_dir, "wrfout_d03_*")))
    if not files:
        raise FileNotFoundError(f"No wrfout_d03 files in {run_dir}")
    ds   = Dataset(files[0])
    lat  = ds.variables["XLAT"][0]
    lon  = ds.variables["XLONG"][0]
    hgt  = ds.variables["HGT"][0]
    lake = ds.variables["LAKEMASK"][0]
    ds.close()
    return lat, lon, hgt, lake


# ── Specific humidity (and vapor flux) along each trajectory ──────────────────
def compute_q_vf(trajs):
    """Return (q_per_traj, vf_per_traj) lists parallel to trajs."""
    q_per_traj  = []
    vf_per_traj = []
    for traj in trajs:
        w = traj["QVAPOR"] / 1000.0 * units("kg/kg")
        q = mpcalc.specific_humidity_from_mixing_ratio(w).magnitude * 1000.0
        q[~np.isfinite(traj["QVAPOR"])] = np.nan
        q_per_traj.append(q)
        speed = np.sqrt(traj["U"] ** 2 + traj["V"] ** 2) # Getting the wind speed here
        vf_per_traj.append(q * speed)
    return q_per_traj, vf_per_traj


# ── Q depletion from domain entry to the LON_THRESHOLD crossing ───────────────
def compute_moisture_depletion(trajs, vals_per_traj, extent, lon_threshold=-111.92):
    """
    For each trajectory, compute the change in a variable (e.g. Q or vapor
    flux) between the moment it first enters the plotted `extent` and the
    moment it crosses `lon_threshold`, walking forward in physical time.

    Trajectory arrays are ordered index 0 = release (most recent) to
    index -1 = oldest, so physical time increases as the array index
    decreases. `extent` is [lon_min, lon_max, lat_min, lat_max].

    Trajectories that never enter `extent`, or never cross `lon_threshold`
    afterward, are excluded from the returned list. The value at the
    threshold crossing is linearly interpolated between the two bracketing
    timesteps.

    Returns a list of dicts: entry_idx, cross_idx, val_entry, val_cross,
    abs_diff (val_entry - val_cross), pct_diff (100 * abs_diff / val_entry).
    """
    lon_min, lon_max, lat_min, lat_max = extent
    results = []
    for traj, val in zip(trajs, vals_per_traj):
        lons = traj["XLONG"]
        lats = traj["XLAT"]

        # Walk forward in physical time (oldest -> newest, i.e. high index -> 0)
        entry_idx = None
        for i in range(len(lons) - 1, -1, -1):
            if not (np.isfinite(lons[i]) and np.isfinite(lats[i])):
                continue
            if lon_min <= lons[i] <= lon_max and lat_min <= lats[i] <= lat_max:
                entry_idx = i
                break
        if entry_idx is None:
            continue

        # Continue forward in time from entry, looking for the threshold crossing
        cross_idx = None
        val_cross = None
        for i in range(entry_idx, 0, -1):
            lo_old, lo_new = lons[i], lons[i - 1]
            if not (np.isfinite(lo_old) and np.isfinite(lo_new)):
                continue
            if lo_old < lon_threshold <= lo_new:
                frac    = (lon_threshold - lo_old) / (lo_new - lo_old)
                v_old, v_new = val[i], val[i - 1]
                val_cross = v_old + frac * (v_new - v_old)
                cross_idx = i - 1
                break
        if val_cross is None or not np.isfinite(val_cross):
            continue

        val_entry = val[entry_idx]
        if not np.isfinite(val_entry):
            continue

        abs_diff = val_entry - val_cross
        results.append({
            "entry_idx": entry_idx, "cross_idx": cross_idx,
            "val_entry": val_entry, "val_cross": val_cross,
            "abs_diff": abs_diff, "pct_diff": abs_diff / val_entry * 100.0,
        })
    return results


def print_moisture_depletion(results, label, var_name="dQ", unit="g kg-1"):
    """Print per-trajectory and summary depletion stats to the terminal."""
    if not results:
        print(f"\n{label}: no trajectories entered the plotted region and "
              f"crossed the threshold.")
        return
    print(f"\n{label} -- {var_name} depletion from domain entry to longitude "
          f"crossing (n={len(results)})")
    entry_hdr = f"{var_name}_entry"
    cross_hdr = f"{var_name}_cross"
    abs_hdr   = f"{var_name} (abs)"
    pct_hdr   = f"{var_name} (%)"
    print(f"{'#':>4} {entry_hdr:>9} {cross_hdr:>9} {abs_hdr:>10} {pct_hdr:>9}")
    for i, r in enumerate(results):
        print(f"{i:4d} {r['val_entry']:9.3f} {r['val_cross']:9.3f} "
              f"{r['abs_diff']:10.3f} {r['pct_diff']:9.2f}")

    abs_vals = np.array([r["abs_diff"] for r in results])
    pct_vals = np.array([r["pct_diff"] for r in results])
    print(f"{'-' * 44}")
    print(f"  {var_name} (abs) [{unit}]:  mean={abs_vals.mean():.3f}  "
          f"median={np.median(abs_vals):.3f}  std={abs_vals.std():.3f}")
    print(f"  {var_name} (%):             mean={pct_vals.mean():.2f}  "
          f"median={np.median(pct_vals):.2f}  std={pct_vals.std():.2f}")



# ── Q colormap / norm ──────────────────────────────────────────────────────────
def make_q_cmap_norm():
    q_levels = np.arange(1.5, 4.1, 0.25)
    # YlGnBu truncated to 0.2–1.0 so the pale-yellow low end doesn't vanish on the gray background
    _base    = mpl.colormaps["YlGnBu"]
    cmap_q   = mcolors.ListedColormap(_base(np.linspace(0.2, 1.0, 256)))
    cmap_q.set_under("#c2a05a")  # under-range: tan, drier than the yellow-green low end
    cmap_q.set_over("#040c2c")   # over-range:  near-black navy, an extension of YlGnBu's dark-blue end
    return cmap_q, mcolors.BoundaryNorm(q_levels, cmap_q.N)


# ── Collect all trajectories across ref times for one run ─────────────────────
def collect_run(run, height, ref_times):
    all_trajs, all_q, used_times = [], [], []
    for ref in ref_times:
        col_names, trajs = load_trajectories(traj_file_for(run, ref), height)
        if not trajs:
            print(f"  Skipping {ref}: no trajectories")
            continue
        if "QVAPOR" not in col_names or "U" not in col_names or "V" not in col_names:
            print(f"  Skipping {ref}: QVAPOR/U/V not in columns ({col_names}).")
            continue
        q_per, _ = compute_q_vf(trajs)
        all_trajs.extend(trajs)
        all_q.extend(q_per)
        used_times.append(ref)
    return all_trajs, all_q, used_times


# ── Compute gridded mean on a shared set of bin edges ────────────────────────
def grid_on_edges(trajs, values_per_traj, lon_edges, lat_edges, min_count=1):
    """Compute gridded mean on pre-defined bin edges (shared across both runs for direct comparison)."""
    # trajs is a list of per-trajectory dicts, each holding a 1-D array of lon points
    # (one point per timestep along that trajectory). np.concatenate stitches all
    # trajectories' lon arrays end-to-end into one big flat 1-D array of every
    # lon value from every timestep of every trajectory, discarding which
    # trajectory/timestep each point came from — we only care about lon/lat/value
    # triplets from here on.
    lons = np.concatenate([t["XLONG"] for t in trajs])
    # Same idea, but for latitude — flattens every trajectory's XLAT array into one array.
    lats = np.concatenate([t["XLAT"]  for t in trajs])
    # values_per_traj is a parallel list to trajs (one values-array per trajectory,
    # e.g. specific humidity at each timestep). Flatten it the same way so that
    # lons[i], lats[i], vals[i] all refer to the same point in space/time.
    vals = np.concatenate(values_per_traj)

    # Build a boolean mask that is True only where lon, lat, AND value are all
    # finite (not NaN/inf). Trajectories can have NaN gaps (e.g. after leaving the
    # domain, or from the FILL-value masking in read_traj_file), and those points
    # must be excluded or they'd corrupt the averaging below.
    mask = np.isfinite(lons) & np.isfinite(lats) & np.isfinite(vals)
    # Apply the mask to all three arrays in lockstep, keeping only the "good" points.
    lons, lats, vals = lons[mask], lats[mask], vals[mask]

    # np.histogram2d bins the scattered (lon, lat) points into a 2-D grid defined by
    # lon_edges/lat_edges, and here just counts how many points fall in each cell.
    # counts has shape (len(lon_edges)-1, len(lat_edges)-1); the two `_` outputs are
    # the (unmodified) bin edges echoed back, which we don't need again.
    counts, _, _ = np.histogram2d(lons, lats, bins=[lon_edges, lat_edges])
    # Same binning, but instead of counting points, each point contributes its
    # `vals` entry (via `weights=vals`) — so each cell gets the SUM of the values
    # of every point that landed in it. This is the numerator for a per-cell average.
    wsum,   _, _ = np.histogram2d(lons, lats, bins=[lon_edges, lat_edges], weights=vals)

    # Divide weighted sum by count; suppress bins below min_count; avoid divide-by-zero.
    # Compute the per-cell mean = (sum of values in cell) / (number of points in cell).
    # np.where(counts > 0, counts, 1) swaps any zero-count cell's denominator to 1
    # (purely to dodge a 0/0 division warning/NaN-from-division — the numerator
    # there is also 0, so the result would be 0, not meaningful anyway).
    # The outer np.where then overwrites any cell with fewer than `min_count` points
    # with NaN, since a mean from too few (or zero) samples isn't trustworthy/plottable.
    mean_grid = np.where(counts >= min_count, wsum / np.where(counts > 0, counts, 1), np.nan)
    # np.ma.masked_invalid converts those NaN cells into a proper masked array so
    # contourf skips them (leaves them blank) instead of trying to contour NaN.
    # The `.T` (transpose) swaps the array from histogram2d's (lon, lat) axis order
    # to (lat, lon), because matplotlib's contourf(X, Y, Z) expects Z indexed as
    # Z[row=lat_index, col=lon_index] to match 2-D X/Y meshgrid conventions.
    mean_grid = np.ma.masked_invalid(mean_grid).T  # histogram2d returns (lon,lat); transpose to (lat,lon) for contourf

    # Bin edges define the boundaries of each grid cell (len = nbins+1); take the
    # midpoint of each adjacent pair of edges to get the representative lon
    # coordinate (the "center") of each cell, which is what contourf plots against.
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    # Same idea for latitude bin centers.
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    # Return the 1-D center coordinate arrays plus the 2-D masked mean grid —
    # exactly what ax.contourf(lon_centers, lat_centers, mean_grid, ...) needs.
    return lon_centers, lat_centers, mean_grid


# ── Publication-style map background ─────────────────────────────────────────
def draw_background_pub(ax, extent, lon2d, lat2d, hgt, lake, proj, draw_threshold_line=False):
    ax.set_extent(extent, crs=proj)
    ax.set_facecolor("gainsboro")
    ax.contour(lon2d, lat2d, hgt, levels=np.arange(500, 4000, 500),
               colors="k", linewidths=0.6, transform=proj)
    ax.contourf(lon2d, lat2d, lake, levels=[0.5, 1.5],
                colors=["#4da6ff"], alpha=0.75, transform=proj)
    ax.add_feature(cfeature.STATES, linewidth=0.6, edgecolor="0.3")
    ax.gridlines(draw_labels=False, linewidth=0.4, color="gray",
                 alpha=0.5, linestyle="--")
    if draw_threshold_line:
        ax.plot([LON_THRESHOLD, LON_THRESHOLD], [extent[2], extent[3]],
                color="black", linewidth=1.2, transform=proj, zorder=125)


# ── Draw trajectory lines colored by a variable ───────────────────────────────
def draw_traj_lines(ax, trajs, vals_per_traj, cmap, norm, proj):
    for traj, vals in zip(trajs, vals_per_traj):
        lons = traj["XLONG"]
        lats = traj["XLAT"]
        for i in range(len(lons) - 1):
            if not (np.isfinite(lons[i]) and np.isfinite(lons[i + 1])):
                continue
            color = cmap(norm(vals[i])) if np.isfinite(vals[i]) else (0.5, 0.5, 0.5, 0.5)
            ax.plot([lons[i], lons[i + 1]], [lats[i], lats[i + 1]],
                    color=color, linewidth=0.8, alpha=0.6, transform=proj)


# ── Draw a single contourf panel ──────────────────────────────────────────────
def draw_panel(ax, lon_c, lat_c, grid, cmap, norm, proj):
    levels = norm.boundaries if hasattr(norm, "boundaries") else 10
    ax.contourf(lon_c, lat_c, grid, levels=levels, cmap=cmap, norm=norm,
                transform=proj, extend="both", alpha=0.8)


# ── Main ──────────────────────────────────────────────────────────────────────
def plot():
    height    = HEIGHT
    ref_times = REF_TIMES

    # WRF backgrounds — one per run
    print("Loading WRF terrain/lakes...")
    lat2d_r1, lon2d_r1, hgt_r1, lake_r1 = load_wrf_background(r1)
    lat2d_r2, lon2d_r2, hgt_r2, lake_r2 = load_wrf_background(r2)
    extent_r1 = get_wrf_extent(r1)
    extent_r2 = get_wrf_extent(r2)

    proj                 = ccrs.PlateCarree()
    cmap_q, norm_q       = make_q_cmap_norm()

    # Use r1's domain to define shared bin edges for both runs so grids align cell-for-cell
    nbins     = 40
    lon_edges = np.linspace(lon2d_r1.min(), lon2d_r1.max(), nbins + 1)
    lat_edges = np.linspace(lat2d_r1.min(), lat2d_r1.max(), nbins + 1)

    # Collect trajectories for each run
    print(f"\nCollecting run {r1} trajectories...")
    trajs1, q1, used_times1 = collect_run(r1, height, ref_times)
    print(f"\nCollecting run {r2} trajectories...")
    trajs2, q2, used_times2 = collect_run(r2, height, ref_times)
    used_times = sorted(set(used_times1) | set(used_times2))

    if not trajs1 or not trajs2:
        print("One or both runs returned no data. Exiting.")
        return

    # ── Q depletion: domain entry → LON_THRESHOLD crossing ───────────────────
    dep1 = compute_moisture_depletion(trajs1, q1, extent_r1, lon_threshold=LON_THRESHOLD)
    dep2 = compute_moisture_depletion(trajs2, q2, extent_r2, lon_threshold=LON_THRESHOLD)
    print_moisture_depletion(dep1, "CNTRL", var_name="dQ", unit="g kg-1")
    print_moisture_depletion(dep2, "NOUP",  var_name="dQ", unit="g kg-1")

    # Gridded means on shared edges
    lon_c, lat_c, q1_grid = grid_on_edges(trajs1, q1, lon_edges, lat_edges)
    _,     _,     q2_grid = grid_on_edges(trajs2, q2, lon_edges, lat_edges)

    # ── Build 2x2 figure (top: line plots, bottom: contourf plots) ───────────
    fig = plt.figure(figsize=(14, 11))
    gs  = fig.add_gridspec(2, 2, hspace=-0.1, wspace=0.03)

    ax_line1 = fig.add_subplot(gs[0, 0], projection=proj)
    ax_line2 = fig.add_subplot(gs[0, 1], projection=proj)
    ax_c1    = fig.add_subplot(gs[1, 0], projection=proj)
    ax_c2    = fig.add_subplot(gs[1, 1], projection=proj)

    props = dict(boxstyle="round", facecolor="white", alpha=0.8)

    # ── Top row: trajectory-lines panels ──────────────────────────────────────
    line_panels = [
        (ax_line1, extent_r1, trajs1, lon2d_r1, lat2d_r1, hgt_r1, lake_r1, q1, "a", "CNTRL"),
        (ax_line2, extent_r2, trajs2, lon2d_r2, lat2d_r2, hgt_r2, lake_r2, q2, "b", "NOUP"),
    ]

    # ── Bottom row: contourf panels (CNTRL, NOUP) ─────────────────────────────
    contourf_panels = [
        (ax_c1, extent_r1, lon2d_r1, lat2d_r1, hgt_r1, lake_r1, q1_grid, cmap_q, norm_q, "c", "CNTRL"),
        (ax_c2, extent_r2, lon2d_r2, lat2d_r2, hgt_r2, lake_r2, q2_grid, cmap_q, norm_q, "d", "NOUP"),
    ]

    for ax, extent_bg, trajs, lon2d_bg, lat2d_bg, hgt_bg, lake_bg, vals, letter, col_label in line_panels:
        draw_background_pub(ax, extent_bg, lon2d_bg, lat2d_bg, hgt_bg, lake_bg, proj,
                             draw_threshold_line=True)
        draw_traj_lines(ax, trajs, vals, cmap_q, norm_q, proj)

        ax.text(0.02, 0.96, f"({letter}) {col_label}",
                transform=ax.transAxes, bbox=props,
                fontsize=11, fontweight="bold", va="top", zorder=130)

    for ax, extent_bg, lon2d_bg, lat2d_bg, hgt_bg, lake_bg, grid, cmap, norm, letter, col_label in contourf_panels:
        draw_background_pub(ax, extent_bg, lon2d_bg, lat2d_bg, hgt_bg, lake_bg, proj,
                             draw_threshold_line=True)
        draw_panel(ax, lon_c, lat_c, grid, cmap, norm, proj)

        ax.text(0.02, 0.96, f"({letter}) {col_label}",
                transform=ax.transAxes, bbox=props,
                fontsize=11, fontweight="bold", va="top", zorder=130)

    # Force a draw so cartopy's aspect-ratio adjustments are fully resolved
    # before we read axis positions to place the colorbar.
    fig.canvas.draw()

    # One shared vertical colorbar to the right of the 2x2 grid, spanning from
    # the top of the upper-right map to the bottom of the lower-right map.
    # All four panels use the same Q colormap/norm, so one colorbar covers them.
    pos_top = ax_line2.get_position()
    pos_bot = ax_c2.get_position()
    cb_w = 0.018  # colorbar width in figure fraction
    cb_p = 0.012  # gap between right edge of maps and colorbar
    cax = fig.add_axes([pos_top.x1 + cb_p, pos_bot.y0, cb_w, pos_top.y1 - pos_bot.y0])
    sm  = plt.cm.ScalarMappable(cmap=cmap_q, norm=norm_q)
    sm.set_array([])
    cb  = fig.colorbar(sm, cax=cax, orientation="vertical", extend="both")
    cb.ax.set_ylabel("Specific humidity (g kg⁻¹)", fontsize=14)
    cb.ax.tick_params(labelsize=13)

    os.makedirs(fig_dir, exist_ok=True)
    out = os.path.join(fig_dir, "Fig_14.png")

    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"\nRelease times used ({len(used_times)}): {', '.join(used_times)}")
    print(f"Trajectories used: {len(trajs1)} (CNTRL), {len(trajs2)} (NOUP)")
    print(f"Saved: {out}")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    plot()
