#!/usr/bin/env python3

# =============================================================================
# HEADER & DOCUMENTATION
# =============================================================================

"""
FV3 NetCDF Unified Diagnostic Tool (Spatial Maps & Time Series)
-------------------------------------------------------------------------------
Description:
    Processes FV3 NetCDF output files to generate both:
      1. Georeferenced global spatial maps with custom statistical inset box plots.
      2. Land-mean time series figures across the processing window.

    Multi-Run Search Logic:
      1. Scans each stream directory for run subdirectories in descending order
         (e.g., run3 -> run2 -> run1).
      2. Starts processing at the highest numbered run directory.
      3. If the highest run starts after start_time, older run directories are
         automatically searched and stitched to cover the full target period.
      4. Avoids duplicate image generation if a figure already exists.

Usage:
    python plot_land_variables.py

Configuration Parameters:
    ROOT_IN       : Root directory containing input stream subdirectories
    ROOT_OUT      : Root directory where output figures are saved
    STREAMS       : List of (stream, start_time) tuples to process
    VARIABLES     : Dict mapping variable names to plot labels
    Each STREAMS entry contains its own end_time; use None for no upper bound.
    CYCLE_HOURS   : List of UTC hours to plot/process (e.g., [0] for 00Z only)
    USE_LAND_MASK : If True, mask ocean/lakes and calculate land-only stats

Output Directory:
    ROOT_OUT/figures/<stream>/<variable>/<variable>_<YYYYMMDDHH>.png
    ROOT_OUT/figures/<stream>/<variable>/<variable>_land_mean_timeseries.png

Author: Yanjun Gan
Last Updated: July 2026
-------------------------------------------------------------------------------
"""

import os
import re
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------

ROOT_IN  = "/media/darr/results/cylc-run/score-monitoring/cylc_scout_v2"
ROOT_OUT = "/media/darr/data_raw/scout_v2/Yanjun.Gan"

STREAMS = [
    # (stream_name, start_time, end_time)
    ("scout_1988_gdas_gsi_install2", "1988010200", None),
    ("scout_1993_gdas_gsi_install2", "1993010200", None),
    ("scout_1997_gdas_gsi_install2", "1997010200", None),
    ("scout_2013_gdas_gsi_install2", "2013010200", None),
    ("scout_2018_gdas_gsi_install2", "2018010200", None),
    ("scout_2023_gdas_gsi_install2", "2023010200", None),
]

VARIABLES = {
    "snod":      "Snow depth (m)",
    "snowc_ave": "Snow cover fraction (%)",
    "soilt1":    "Soil temperature, layer 1 (K)",
    "soilw1":    "Soil moisture, layer 1 (m³/m³)",
    "tmpsfc":    "Surface temperature (K)",
    "tmp2m":     "2-m air temperature (K)"
}

CYCLE_HOURS   = [0]
USE_LAND_MASK = True

# ----------------------------------------------------------------------
# HELPER FUNCTIONS & LAND MASK
# ----------------------------------------------------------------------

def find_candidate_runs_descending(stream_dir):
    """
    Scans stream_dir for run subdirectories (e.g., run1, run2, run3)
    and returns them sorted in descending order (e.g., ['run3', 'run2', 'run1']).
    """
    if not os.path.exists(stream_dir):
        print(f"!! ERROR: Stream directory {stream_dir} does not exist.")
        return []

    runs = []
    pattern = re.compile(r"^run(\d+)$")

    for entry in os.listdir(stream_dir):
        full_path = os.path.join(stream_dir, entry)
        if os.path.isdir(full_path):
            match = pattern.match(entry)
            if match:
                runs.append((int(match.group(1)), entry))

    runs.sort(key=lambda x: x[0], reverse=True)
    return [r[1] for r in runs]


def build_land_mask(base_dir):
    """Builds a boolean land mask array where land == 1."""
    sfc_file = os.path.join(base_dir, "fv3sfc.nc")
    if not os.path.exists(sfc_file):
        return None
    with nc.Dataset(sfc_file) as ds:
        land = ds.variables["land"][:]
        if land.ndim == 3:
            land = land[0, :, :]
    return (land == 1)

# ----------------------------------------------------------------------
# MAP PROCESSING & PLOTTING (ORIGINAL LAYOUT)
# ----------------------------------------------------------------------

def plot_spatial_map(lons, lats, plot_data, data_compressed, ts_str, var_name, long_name, save_path):
    """Generates a georeferenced spatial map with original custom inset box plot."""
    if os.path.exists(save_path):
        return

    if 'snod' in var_name or 'snow' in var_name:
        cmap_choice = 'Blues'
    elif 'soilt' in var_name or 'tmpsfc' in var_name:
        cmap_choice = 'coolwarm'
    elif 'soilw' in var_name:
        cmap_choice = 'YlGnBu'
    else:
        cmap_choice = 'viridis'

    fig = plt.figure(figsize=(15, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())

    vmin = np.min(data_compressed)
    vmax = np.max(data_compressed)

    mesh = ax.pcolormesh(
        lons, lats, plot_data,
        shading='auto', cmap=cmap_choice,
        vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(), zorder=1
    )

    if USE_LAND_MASK:
        ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=2)
        ax.add_feature(cfeature.LAKES, facecolor='white', edgecolor='gray', zorder=2)

    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black', zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor='black', zorder=3)

    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3, color='gray', zorder=4)
    gl.top_labels = False
    gl.right_labels = False

    plt.colorbar(mesh, orientation='horizontal', pad=0.08, shrink=0.5, label=long_name)
    plt.title(f"{ts_str}", fontsize=12)

    # Inset box plot (Original positioning & formatting)
    min_val, max_val = np.min(data_compressed), np.max(data_compressed)
    p5, p95 = np.percentile(data_compressed, 5), np.percentile(data_compressed, 95)
    median, mean_val = np.median(data_compressed), np.mean(data_compressed)

    y_range = max_val - min_val
    y_pad = y_range * 0.05
    y_min_pad, y_max_pad = min_val - y_pad, max_val + y_pad

    axins = inset_axes(
        ax, width="8%", height="48%", loc="lower left",
        bbox_to_anchor=(0.06, 0.11, 1.0, 1.0),
        bbox_transform=ax.transAxes, borderpad=0
    )

    bar_x, bar_w, whisk_w = 0.0, 0.6, 0.3
    box_color, box_edge = "lightgray", "gray"

    axins.vlines(bar_x, min_val, max_val, colors=box_edge, linewidth=0.8, zorder=2)
    for cap in [min_val, max_val]:
        axins.hlines(cap, bar_x - whisk_w/2, bar_x + whisk_w/2, colors=box_edge, linewidth=0.8, zorder=3)

    axins.bar(bar_x, p95 - p5, bottom=p5, width=bar_w, color=box_color, alpha=0.9,
              linewidth=0.6, edgecolor=box_edge, zorder=4)

    axins.hlines(median, bar_x - bar_w/2, bar_x + bar_w/2, colors="blue", linewidth=1.2, zorder=5)
    axins.hlines(mean_val, bar_x - bar_w/2, bar_x + bar_w/2, colors="red", linewidth=1.0, linestyle="--", zorder=5)

    fmt = ".2f" if "snod" in var_name.lower() else ".1f"

    x_pos = 1.38
    for y_frac, val, color in [
        (0.75, max_val, "black"), (0.65, p95, "black"),
        (0.55, mean_val, "red"), (0.45, median, "blue"),
        (0.35, p5, "black"), (0.25, min_val, "black")
    ]:
        axins.text(x_pos, y_frac, f"{val:{fmt}}", transform=axins.transAxes,
                   fontsize=8, va='center', ha='right', color=color)

    axins.set_xlim(bar_x - 0.6, bar_x + 0.6)
    axins.set_ylim(y_min_pad, y_max_pad)
    axins.set_xticks([])
    axins.yaxis.tick_left()
    axins.set_ylabel(long_name, fontsize=8, labelpad=2)
    axins.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:{fmt}}"))
    axins.tick_params(axis="y", labelsize=8, pad=1, length=2)
    axins.yaxis.set_major_locator(MaxNLocator(nbins=5))

    axins.spines["top"].set_visible(False)
    axins.spines["right"].set_visible(False)
    axins.spines["left"].set_linewidth(0.5)
    axins.spines["bottom"].set_linewidth(0.5)
    axins.patch.set_facecolor("white")
    axins.patch.set_alpha(0.85)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {os.path.basename(save_path)}")

# ----------------------------------------------------------------------
# DATA PROCESSING ENGINE
# ----------------------------------------------------------------------

def process_file_data(file_path, var_name, long_name, output_dir, land_mask=None, start_str=None, end_str=None):
    """
    Processes NetCDF file, plots individual spatial maps for each timestep,
    and returns extracted timesteps & spatial means for time series stitching.
    """
    if not os.path.exists(file_path):
        return [], [], None

    try:
        ds = nc.Dataset(file_path, mode='r')
        if "time" not in ds.variables or var_name not in ds.variables:
            ds.close()
            return [], [], None

        time_var = ds.variables['time']
        calendar = getattr(time_var, 'calendar', 'standard')
        raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)

        dates = np.array([
            datetime(d.year, d.month, d.day, d.hour, d.minute, d.second)
            for d in raw_dates
        ])

        sort_order = np.array(sorted(range(len(dates)), key=lambda k: dates[k]))
        dates = dates[sort_order]

        data_start = dates.min()
        data_end = dates.max()

        target_start = datetime.strptime(start_str, "%Y%m%d%H") if start_str else None
        target_end = datetime.strptime(end_str, "%Y%m%d%H") if end_str else None

        time_mask = np.ones(len(dates), dtype=bool)

        if target_start is not None:
            time_mask &= (dates >= target_start)
        if target_end is not None:
            time_mask &= (dates <= target_end)

        indices = np.where(time_mask)[0]

        if CYCLE_HOURS:
            indices = np.array([i for i in indices if dates[i].hour in CYCLE_HOURS])

        if len(indices) == 0:
            print(f"  [Info] No matching timestamps in {os.path.basename(file_path)}")
            ds.close()
            return [], [], None

        earliest_processed_dt = dates[indices].min()
        latest_processed_dt = dates[indices].max()

        print(f"  Time range in file : {data_start} to {data_end}")
        print(f"  Valid target points: {len(indices)} timestamps ({earliest_processed_dt} to {latest_processed_dt})")

        lons = ds.variables['grid_xt'][:]
        lats = ds.variables['grid_yt'][:]
        target_var = ds.variables[var_name]

        file_dates = []
        file_means = []

        for idx in indices:
            raw_idx = sort_order[idx]
            current_date = dates[idx]
            ts_str = current_date.strftime('%Y-%m-%d %H:00')
            file_ts = current_date.strftime('%Y%m%d%H')

            save_name = f"{var_name}_{file_ts}.png"
            save_path = os.path.join(output_dir, save_name)

            data_slice = target_var[raw_idx, :, :]

            if not np.ma.is_masked(data_slice):
                data_slice = np.ma.array(data_slice)

            if land_mask is not None:
                plot_data = np.ma.masked_where(~land_mask, data_slice)
            else:
                plot_data = data_slice

            data_compressed = plot_data.compressed()
            data_compressed = data_compressed[np.isfinite(data_compressed)]

            if len(data_compressed) == 0:
                continue

            # Record metrics for time series plot
            file_dates.append(current_date)
            file_means.append(np.mean(data_compressed))

            # Render 2D spatial map
            plot_spatial_map(lons, lats, plot_data, data_compressed, ts_str, var_name, long_name, save_path)

        ds.close()
        return file_dates, file_means, earliest_processed_dt

    except Exception as e:
        print(f"!! ERROR processing {file_path}: {e}")
        return [], [], None

# ----------------------------------------------------------------------
# TIME SERIES PLOTTING (ORIGINAL LAYOUT)
# ----------------------------------------------------------------------

def plot_time_series(stream, var_name, long_name, dates, means, used_runs, output_dir):
    """Renders and saves the stitched land-mean time series plot."""
    if len(dates) == 0:
        print(f"  [Warning] No valid data found for {var_name} in any run directory.")
        return

    # Sort and remove duplicates
    dates = np.array(dates)
    means = np.array(means)

    sort_idx = np.argsort(dates)
    dates = dates[sort_idx]
    means = means[sort_idx]

    _, unique_indices = np.unique(dates, return_index=True)
    dates_final = dates[unique_indices]
    means_final = means[unique_indices]

    print(f"  --> Final count: {len(dates_final)} time steps ({dates_final[0]} to {dates_final[-1]})")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dates_final, means_final, linewidth=1.5, color="tab:blue")
    ax.set_xlabel("Date")
    ax.set_ylabel(long_name)
    ax.set_title(f"{stream} - {var_name.upper()} (Runs: {', '.join(reversed(used_runs))})")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_file = os.path.join(output_dir, f"{var_name}_land_mean_timeseries.png")
    plt.savefig(save_file, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  Saved: {save_file}")
    print("-" * 60)

# ----------------------------------------------------------------------
# MAIN EXECUTION
# ----------------------------------------------------------------------

if __name__ == "__main__":
    for stream, start_time, end_time in STREAMS:
        stream_path = os.path.join(ROOT_IN, stream)
        candidate_runs = find_candidate_runs_descending(stream_path)
        target_start_dt = datetime.strptime(start_time, "%Y%m%d%H") if start_time else None

        print("\n" + "="*60)
        print(f" STREAM: {stream}")
        print(f" Discovered Runs (descending): {candidate_runs}")
        print(f" Target Start Date: {start_time}")
        print(f" Target End Date: {end_time if end_time else 'None (no upper limit)'}")
        print("="*60)

        if not candidate_runs:
            print(f"  [Warning] No run directories found for {stream}. Skipping.")
            continue

        for var_name, long_name in VARIABLES.items():
            print("\n" + "-"*60)
            print(f" PROCESSING VARIABLE: {var_name.upper()}")
            print("-"*60)

            output_dir = os.path.join(ROOT_OUT, "figures", stream, var_name)
            os.makedirs(output_dir, exist_ok=True)

            stream_dates = []
            stream_means = []
            used_runs = []

            for run in candidate_runs:
                base = f"{ROOT_IN}/{stream}/{run}/share"
                file_path = os.path.join(base, f"{var_name}_fv3.nc")

                if not os.path.exists(file_path):
                    continue

                land_mask = build_land_mask(base) if USE_LAND_MASK else None

                print(f"\n  Checking [{run}]...")
                dates, means, earliest_dt = process_file_data(
                    file_path,
                    var_name,
                    long_name,
                    output_dir,
                    land_mask=land_mask,
                    start_str=start_time,
                    end_str=end_time
                )

                if len(dates) > 0:
                    stream_dates.extend(dates)
                    stream_means.extend(means)
                    used_runs.append(run)

                if earliest_dt and target_start_dt and earliest_dt <= target_start_dt:
                    print(f"  [Info] Reached start date ({start_time}) in {run}. Skipping older runs.")
                    break
                elif earliest_dt and target_start_dt:
                    print(f"  [Info] {run} starts at {earliest_dt}, which is after start date ({target_start_dt}). Searching previous run...")

            # Render time series plot
            plot_time_series(stream, var_name, long_name, stream_dates, stream_means, used_runs, output_dir)
