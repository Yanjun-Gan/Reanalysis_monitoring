#!/usr/bin/env python3

# =========================================================================================
# GDAS Conventional Atmospheric Diagnostics (t & q) - DA Impact & Error Mapping
# =========================================================================================
# Author: Yanjun Gan
# Date: August 2026
# Description:
#    1. Downloads gdas.t00z.cnvstat.tar archives from S3 for configured streams.
#    2. Gracefully skips days where cnvstat.tar is missing on S3 and advances to the next date.
#    3. Extracts and unzips both GES (guess) and ANL (analysis) NetCDF files:
#       - Temperature: diag_conv_t_ges.<YYYYMMDDHH>.nc4.gz & diag_conv_t_anl.<YYYYMMDDHH>.nc4.gz
#       - Humidity   : diag_conv_q_ges.<YYYYMMDDHH>.nc4.gz & diag_conv_q_anl.<YYYYMMDDHH>.nc4.gz
#    4. Reads O-B from GES files and O-A from ANL files.
#    5. Filters data using GSI usage flags (Analysis_Use == 1).
#    6. Generates variable-isolated plots ('t' and 'q'):
#        - Time series of mean O-B vs O-A with shaded Min-Max ranges.
#        - Daily 2-panel maps: Panel 1 O-B Error, Panel 2 DA Impact (|O-A| - |O-B|).
#        - Time-mean 2-panel maps with custom statistical inset box plots.
#
# Output Layout:
#    ROOT_OUT/analysis/atmos/<stream>/... (Downloaded/extracted data files)
#    ROOT_OUT/figures/<stream>/o-f/<var_type>_o-f_mean_timeseries.png
#    ROOT_OUT/figures/<stream>/o-f/<var_type>_o-f_mean_map.png
#    ROOT_OUT/figures/<stream>/o-f/<var_type>_o-f_<YYYYMMDDHH>.png
# =========================================================================================

import os
import gzip
import shutil
import tarfile
import s3fs
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from datetime import datetime, timedelta

# --- Configuration ---
ROOT_OUT = "/media/darr/data_raw/scout_v2/Yanjun.Gan"

# Save intermediate atmospheric files inside ROOT_OUT instead of current directory
BASE_ATMOS_DIR = os.path.join(ROOT_OUT, "analysis", "atmos")

# List of (stream_name, start_time_str) using YYYYMMDDHH
STREAMS = [
    ("scout_1988_gdas_gsi_install2", "1988010200"),
    ("scout_1993_gdas_gsi_install2", "1993010200"),
    ("scout_1997_gdas_gsi_install2", "1997010200"),
    ("scout_2013_gdas_gsi_install2", "2013010200"),
    ("scout_2018_gdas_gsi_install2", "2018010200"),
    ("scout_2023_gdas_gsi_install2", "2023010200"),
]

# Set END_TIME globally if you want a fixed cutoff (e.g., "1988011500") or set to None for no upper bound
END_TIME = None

TAR_FILENAME = "gdas.t00z.cnvstat.tar"

# Initialize S3 Connection
fs = s3fs.S3FileSystem(anon=True)


def download_and_extract_atmos_diagnostics(stream_name, dt_obj):
    """
    Downloads gdas.t00z.cnvstat.tar from S3 and extracts/decompresses both
    _ges and _anl diagnostic files for t and q.
    """
    year = dt_obj.strftime("%Y")
    month = dt_obj.strftime("%m")
    ymd = dt_obj.strftime("%Y%m%d")
    hour_str = dt_obj.strftime("%H")
    cycle_str = f"{ymd}{hour_str}"

    targets = {
        "t": {
            "ges": f"diag_conv_t_ges.{cycle_str}.nc4.gz",
            "anl": f"diag_conv_t_anl.{cycle_str}.nc4.gz"
        },
        "q": {
            "ges": f"diag_conv_q_ges.{cycle_str}.nc4.gz",
            "anl": f"diag_conv_q_anl.{cycle_str}.nc4.gz"
        }
    }

    stream_atmos_dir = os.path.join(BASE_ATMOS_DIR, stream_name)
    os.makedirs(stream_atmos_dir, exist_ok=True)

    s3_path = (
        f"noaa-reanalyses-pds/analyses/scout_runs/"
        f"3dvar_coupledreanl_scoutrun_v2/"
        f"{year}/{month}/{ymd}00/gdas.{ymd}/00/analysis/atmos/{TAR_FILENAME}"
    )

    local_tar_path = os.path.join(stream_atmos_dir, f"{ymd}_{TAR_FILENAME}")
    extracted_files = {}

    if not fs.exists(s3_path):
        print(f"  [Info] File not found on S3 for {cycle_str}: {s3_path}. Skipping date.")
        return extracted_files

    # 1. Download
    if not os.path.exists(local_tar_path):
        print(f"Downloading archive: {s3_path}")
        fs.get(s3_path, local_tar_path)
    else:
        print(f"Archive cached: {local_tar_path}")

    # 2. Extract and Decompress inner .nc4.gz files
    try:
        with tarfile.open(local_tar_path, "r") as tar:
            all_members = tar.getnames()
            for var_key, files_dict in targets.items():
                extracted_files[var_key] = {}
                for step_type, gz_target in files_dict.items():
                    matched = next((m for m in all_members if m.endswith(gz_target)), None)
                    if matched:
                        member = tar.getmember(matched)
                        member.name = os.path.basename(member.name)
                        gz_dest_path = os.path.join(stream_atmos_dir, member.name)
                        tar.extract(member, path=stream_atmos_dir)

                        # Decompress .nc4.gz to .nc4
                        nc4_dest_path = gz_dest_path.replace(".nc4.gz", ".nc4")
                        if not os.path.exists(nc4_dest_path):
                            with gzip.open(gz_dest_path, "rb") as f_in:
                                with open(nc4_dest_path, "wb") as f_out:
                                    shutil.copyfileobj(f_in, f_out)

                        extracted_files[var_key][step_type] = nc4_dest_path
    except Exception as e:
        print(f"Error extracting archive {local_tar_path}: {e}")

    return extracted_files


def read_conv_diagnostics(ges_file, anl_file, var_type):
    """
    Reads GES (O-B) and ANL (O-A) conventional NetCDF diagnostic files
    and returns georeferenced innovation arrays for assimilated points.
    """
    if not ges_file or not os.path.exists(ges_file):
        return None, None, None, None

    try:
        # Read Guess (O - B)
        ds_ges = nc.Dataset(ges_file, "r")

        # 1. Extract Latitudes & Longitudes
        if "Latitude" in ds_ges.variables:
            lats = ds_ges.variables["Latitude"][:]
            lons = ds_ges.variables["Longitude"][:]
        elif "MetaData" in ds_ges.groups:
            meta = ds_ges.groups["MetaData"]
            lats = meta.variables["latitude"][:]
            lons = meta.variables["longitude"][:]
        else:
            ds_ges.close()
            return None, None, None, None

        # 2. Extract O-B and Usage Flags
        if "Obs_Minus_Forecast_adjusted" in ds_ges.variables:
            ombg_val = ds_ges.variables["Obs_Minus_Forecast_adjusted"][:]
        elif "u_Obs_Minus_Forecast_adjusted" in ds_ges.variables:
            ombg_val = ds_ges.variables["u_Obs_Minus_Forecast_adjusted"][:]
        else:
            ds_ges.close()
            return None, None, None, None

        if "Analysis_Use" in ds_ges.variables:
            use_val = ds_ges.variables["Analysis_Use"][:]
        elif "iuse" in ds_ges.variables:
            use_val = ds_ges.variables["iuse"][:]
        else:
            use_val = np.ones_like(ombg_val)

        ombg_val = np.asarray(ombg_val)
        use_val = np.asarray(use_val)
        ds_ges.close()

        # 3. Read Analysis (O - A) if available
        if anl_file and os.path.exists(anl_file):
            ds_anl = nc.Dataset(anl_file, "r")
            if "Obs_Minus_Forecast_adjusted" in ds_anl.variables:
                oman_val = ds_anl.variables["Obs_Minus_Forecast_adjusted"][:]
            elif "u_Obs_Minus_Forecast_adjusted" in ds_anl.variables:
                oman_val = ds_anl.variables["u_Obs_Minus_Forecast_adjusted"][:]
            else:
                oman_val = ombg_val.copy()
            ds_anl.close()
        else:
            oman_val = ombg_val.copy()

        oman_val = np.asarray(oman_val)

        # 4. Filter Mask: Keep Assimilated Points (Analysis_Use == 1)
        qc_pass_mask = (
            (use_val == 1) &
            ~np.isnan(ombg_val) &
            ~np.isnan(oman_val)
        )

        filtered_lats = np.asarray(lats[qc_pass_mask])
        filtered_lons = np.asarray(lons[qc_pass_mask])
        filtered_ombg = np.asarray(ombg_val[qc_pass_mask])
        filtered_oman = np.asarray(oman_val[qc_pass_mask])

        # Scale specific humidity to g/kg for clearer visualization
        if var_type.lower() == "q":
            filtered_ombg = filtered_ombg * 1000.0
            filtered_oman = filtered_oman * 1000.0

        return filtered_lats, filtered_lons, filtered_ombg, filtered_oman

    except Exception as e:
        print(f"Error reading or filtering {ges_file}: {e}")
        return None, None, None, None


def plot_time_series(timestamps, mean_ombg, mean_oman, range_ombg, range_oman, figure_dir, stream_name, var_type):
    """
    Plots spatial mean O - B and O - A time series with shaded Minimum-Maximum ranges.
    """
    if len(timestamps) == 0:
        return

    save_path = os.path.join(figure_dir, f"{var_type.lower()}_o-f_mean_timeseries.png")
    if os.path.exists(save_path):
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    ombg_min, ombg_max = zip(*range_ombg)
    oman_min, oman_max = zip(*range_oman)

    unit_label = "g/kg" if var_type.lower() == "q" else "K"
    var_title = "Specific Humidity" if var_type.lower() == "q" else "Temperature"

    # 1. Shaded Min-Max Ranges
    ax.fill_between(timestamps, ombg_min, ombg_max, color="tab:blue", alpha=0.15, label=r"$\mathrm{O - B}$ Range (Min–Max)")
    ax.fill_between(timestamps, oman_min, oman_max, color="tab:red", alpha=0.15, label=r"$\mathrm{O - A}$ Range (Min–Max)")

    # 2. Mean Lines
    ax.plot(timestamps, mean_ombg, "o-", color="tab:blue", label=r"$\mathrm{O - B}$ Mean", linewidth=2)
    ax.plot(timestamps, mean_oman, "s-", color="tab:red", label=r"$\mathrm{O - A}$ Mean", linewidth=2)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel(f"{var_title} Error ({unit_label})", fontsize=11)
    ax.set_title(f"Conventional {var_title} Diagnostic Error ({var_type.upper()})", fontsize=12, fontweight="normal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=10, loc="upper right")

    fig.autofmt_xdate()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"    Time series saved to: {save_path}")


def plot_impact_map(all_lats, all_lons, all_ombg, all_oman, figure_dir, stream_name, var_type, date_str=None):
    """
    Plots 2-panel map with custom statistical inset box plots:
      - Panel 1: Background error (O - B)
      - Panel 2: Assimilation impact (|O - A| - |O - B|) [Blue = Improved, Red = Degraded]
    """
    if len(all_ombg) == 0:
        return

    # Calculate absolute error difference (|O-A| - |O-B|)
    impact = np.abs(all_oman) - np.abs(all_ombg)

    if date_str:
        file_name = f"{var_type.lower()}_o-f_{date_str}.png"
        dt_val = datetime.strptime(date_str, "%Y%m%d%H")
        panel_title = f"{dt_val.strftime('%Y-%m-%d %H:00')} ({var_type.upper()})"
    else:
        file_name = f"{var_type.lower()}_o-f_mean_map.png"
        panel_title = f"Time-mean ({var_type.upper()})"

    save_path = os.path.join(figure_dir, file_name)
    if os.path.exists(save_path):
        return

    fig, axes = plt.subplots(
        1, 2, figsize=(18, 7), subplot_kw={"projection": ccrs.PlateCarree()}
    )
    plt.subplots_adjust(wspace=0.08)

    land_color, ocean_color = "#d2b48c", "#add8e6"
    unit_str = "g/kg" if var_type.lower() == "q" else "K"

    # Dynamic color limits per variable
    vmax_ombg = np.nanpercentile(np.abs(all_ombg), 95)
    vmax_impact = np.nanpercentile(np.abs(impact), 95)

    titles = [
        rf"$\mathrm{{O - B}}$ ({unit_str})",
        rf"$|\mathrm{{O - A}}| - |\mathrm{{O - B}}|$ ({unit_str})"
    ]
    datasets = [all_ombg, impact]
    vlimits = [vmax_ombg, vmax_impact]

    for i, ax in enumerate(axes):
        ax.set_facecolor(ocean_color)
        ax.add_feature(cfeature.LAND, facecolor=land_color, zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor=ocean_color, zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
        ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.4, zorder=2)

        scatter = ax.scatter(
            all_lons,
            all_lats,
            c=datasets[i],
            cmap="RdBu_r",
            vmin=-vlimits[i],
            vmax=vlimits[i],
            s=12,
            alpha=0.8,
            transform=ccrs.PlateCarree(),
            zorder=1,
        )

        ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
        gl = ax.gridlines(draw_labels=True, color="gray", linestyle="--", linewidth=0.5, zorder=3)
        gl.top_labels = gl.right_labels = False

        cbar = fig.colorbar(scatter, ax=ax, orientation="horizontal", pad=0.08, aspect=30, shrink=0.85)
        cbar.set_label(titles[i], fontsize=10)

        ax.set_title(panel_title, fontsize=12, fontweight="normal")

        # --- Custom Inset Box Plot ---
        data = datasets[i][~np.isnan(datasets[i])]
        if len(data) > 0:
            min_val, max_val = np.min(data), np.max(data)
            p5, p95 = np.percentile(data, 5), np.percentile(data, 95)
            median, mean_val = np.median(data), np.mean(data)

            y_range = max_val - min_val if max_val != min_val else 1.0
            y_pad = y_range * 0.05
            y_min_pad, y_max_pad = min_val - y_pad, max_val + y_pad

            axins = inset_axes(
                ax, width="10%", height="42%", loc="lower left",
                bbox_to_anchor=(0.09, 0.12, 1.0, 1.0),
                bbox_transform=ax.transAxes, borderpad=0
            )

            bar_x, bar_w, whisk_w = 0.0, 0.5, 0.25
            box_color, box_edge = "lightgray", "gray"

            # Whiskers and Cap Lines
            axins.vlines(bar_x, min_val, max_val, colors=box_edge, linewidth=0.8, zorder=2)
            for cap in [min_val, max_val]:
                axins.hlines(cap, bar_x - whisk_w/2, bar_x + whisk_w/2, colors=box_edge, linewidth=0.8, zorder=3)

            # 5th-95th percentile box
            axins.bar(bar_x, p95 - p5, bottom=p5, width=bar_w, color=box_color, alpha=0.9,
                      linewidth=0.6, edgecolor=box_edge, zorder=4)

            # Median (blue line) and Mean (red dashed line)
            axins.hlines(median, bar_x - bar_w/2, bar_x + bar_w/2, colors="blue", linewidth=1.2, zorder=5)
            axins.hlines(mean_val, bar_x - bar_w/2, bar_x + bar_w/2, colors="red", linewidth=1.0, linestyle="--", zorder=5)

            # Stat summary text
            x_pos = 1.50
            fmt_str = ".2f" if var_type.lower() == "q" else ".1f"
            for y_frac, val, color in [
                (0.85, max_val, "black"), (0.72, p95, "black"),
                (0.58, mean_val, "red"), (0.45, median, "blue"),
                (0.32, p5, "black"), (0.18, min_val, "black")
            ]:
                axins.text(x_pos, y_frac, f"{val:{fmt_str}}", transform=axins.transAxes,
                           fontsize=7.5, va='center', ha='right', color=color)

            axins.set_xlim(bar_x - 0.5, bar_x + 0.5)
            axins.set_ylim(y_min_pad, y_max_pad)
            axins.set_xticks([])
            axins.yaxis.tick_left()

            axins.set_ylabel(titles[i], fontsize=8, labelpad=2)
            axins.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:{fmt_str}}"))
            axins.tick_params(axis="y", labelsize=7.5, pad=1, length=2)
            axins.yaxis.set_major_locator(MaxNLocator(nbins=5))

            axins.spines["top"].set_visible(False)
            axins.spines["right"].set_visible(False)
            axins.spines["left"].set_linewidth(0.5)
            axins.spines["bottom"].set_linewidth(0.5)
            axins.patch.set_facecolor("white")
            axins.patch.set_alpha(0.85)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"    Saved impact map: {file_name}")


def process_stream(stream_name, start_time_str):
    """Processes conventional atmospheric diagnostics (t & q) and plots figures for a single stream."""
    start_date = datetime.strptime(start_time_str, "%Y%m%d%H")
    end_date = datetime.strptime(END_TIME, "%Y%m%d%H") if END_TIME else None

    print("\n" + "="*70)
    print(f" PROCESSING ATMOSPHERIC DIAGNOSTICS STREAM: {stream_name}")
    print(f" Start Date: {start_time_str}")
    print(f" End Date  : {END_TIME if END_TIME else 'No Limit (Process all available dates)'}")
    print("="*70)

    figure_dir = os.path.join(ROOT_OUT, "figures", stream_name, "o-f")
    os.makedirs(figure_dir, exist_ok=True)

    current_date = start_date

    # Variable-isolated storage structures ('t' and 'q')
    var_types = ["t", "q"]
    timestamps = {k: [] for k in var_types}
    stats = {k: {"mean_ombg": [], "mean_oman": [], "range_ombg": [], "range_oman": []} for k in var_types}
    all_spatial = {k: {"lats": [], "lons": [], "ombg": [], "oman": []} for k in var_types}

    while True:
        if end_date and current_date > end_date:
            break

        extracted_files = download_and_extract_atmos_diagnostics(stream_name, current_date)

        # Simply advance to the next day if no files are found
        if extracted_files:
            cycle_str = current_date.strftime("%Y%m%d%H")

            for var_type, steps_dict in extracted_files.items():
                ges_file = steps_dict.get("ges", None)
                anl_file = steps_dict.get("anl", None)

                lats, lons, ombg, oman = read_conv_diagnostics(ges_file, anl_file, var_type=var_type)
                if ombg is not None and len(ombg) > 0:

                    all_spatial[var_type]["lats"].append(lats)
                    all_spatial[var_type]["lons"].append(lons)
                    all_spatial[var_type]["ombg"].append(ombg)
                    all_spatial[var_type]["oman"].append(oman)

                    timestamps[var_type].append(current_date)
                    stats[var_type]["mean_ombg"].append(np.mean(ombg))
                    stats[var_type]["mean_oman"].append(np.mean(oman))
                    stats[var_type]["range_ombg"].append((np.min(ombg), np.max(ombg)))
                    stats[var_type]["range_oman"].append((np.min(oman), np.max(oman)))

                    plot_impact_map(
                        lats, lons, ombg, oman,
                        figure_dir, stream_name, var_type=var_type, date_str=cycle_str
                    )

        current_date += timedelta(days=1)

    # Process and Plot Time Series & Spatial Means per Variable ('t' and 'q')
    for var_type in var_types:
        if timestamps[var_type]:
            plot_time_series(
                timestamps[var_type],
                stats[var_type]["mean_ombg"],
                stats[var_type]["mean_oman"],
                stats[var_type]["range_ombg"],
                stats[var_type]["range_oman"],
                figure_dir,
                stream_name,
                var_type=var_type
            )
        else:
            print(f"  [Warning] No valid data found for {var_type.upper()} time series plot in {stream_name}.")

        if all_spatial[var_type]["ombg"]:
            cat_lats = np.concatenate(all_spatial[var_type]["lats"])
            cat_lons = np.concatenate(all_spatial[var_type]["lons"])
            cat_ombg = np.concatenate(all_spatial[var_type]["ombg"])
            cat_oman = np.concatenate(all_spatial[var_type]["oman"])

            plot_impact_map(
                cat_lats, cat_lons, cat_ombg, cat_oman,
                figure_dir, stream_name, var_type=var_type, date_str=None
            )
        else:
            print(f"  [Warning] No valid spatial data found for {var_type.upper()} time-mean map plot in {stream_name}.")


# --- Main Driver ---
def main():
    for stream_name, start_time_str in STREAMS:
        process_stream(stream_name, start_time_str)


if __name__ == "__main__":
    main()
