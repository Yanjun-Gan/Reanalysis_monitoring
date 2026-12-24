#!/usr/bin/env python3

# =========================================================================================
# GDAS Snow Observation Diagnostics (IODA HoFX) - Uniform QC & ObsValue Filtered Mapping
# =========================================================================================
# Author: Yanjun Gan
# Date: July 2026
# Description:
#    1. Downloads ioda_hofx.tar.gz archives from S3 for configured streams.
#    2. Extracts GHCN and IMS snow diagnostic NetCDF files into ROOT_OUT/analysis/snow/<stream>/.
#    3. Reads 'ombg', 'oman', and 'ObsValue' totalSnowDepth variables.
#    4. Filters data uniformly across GHCN and IMS:
#        - EffectiveQC1 == 0
#        - ObsValue/totalSnowDepth > 0  (Masks out zero and negative snow depth)
#    5. Generates instrument-isolated plots (GHCN & IMS):
#        - Time series of mean O-B vs O-A with shaded Min-Max ranges.
#        - Daily 2-panel maps: Panel 1 O-B Error, Panel 2 DA Impact (|O-A| - |O-B|).
#        - Time-mean 2-panel maps with custom statistical inset box plots.
#
# Output Layout:
#    ROOT_OUT/analysis/snow/<stream>/... (Extracted data cache)
#    ROOT_OUT/figures/<stream>/o-f/<obs_type>_o-f_mean_timeseries.png
#    ROOT_OUT/figures/<stream>/o-f/<obs_type>_o-f_mean_map.png
#    ROOT_OUT/figures/<stream>/o-f/<obs_type>_o-f_<YYYYMMDDHH>.png
# =========================================================================================

import os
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

# Save intermediate snow data inside ROOT_OUT instead of current directory
BASE_SNOW_DIR = os.path.join(ROOT_OUT, "analysis", "snow")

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

TAR_FILENAME = "gdas.t00z.snow_analysis.ioda_hofx.tar.gz"

# Initialize S3 Connection
fs = s3fs.S3FileSystem(anon=True)


def download_and_extract_snow_diagnostics(stream_name, dt_obj):
    """Downloads ioda_hofx archive from S3 and extracts diagnostic files for a stream."""
    year = dt_obj.strftime("%Y")
    month = dt_obj.strftime("%m")
    ymd = dt_obj.strftime("%Y%m%d")
    hour_str = dt_obj.strftime("%H")

    target_files = [
        f"diag_ghcn_snow_{ymd}{hour_str}.nc",
        f"diag_ims_snow_{ymd}{hour_str}.nc"
    ]

    # Stream-isolated cache directory inside ROOT_OUT
    stream_snow_dir = os.path.join(BASE_SNOW_DIR, stream_name)
    os.makedirs(stream_snow_dir, exist_ok=True)

    s3_path = (
        f"noaa-reanalyses-pds/analyses/scout_runs/"
        f"3dvar_coupledreanl_scoutrun_v2/"
        f"{year}/{month}/{ymd}00/gdas.{ymd}/00/analysis/snow/{TAR_FILENAME}"
    )

    local_tar_path = os.path.join(stream_snow_dir, f"{ymd}_{TAR_FILENAME}")
    extracted_files = []

    if not fs.exists(s3_path):
        print(f"File not found on S3: {s3_path}")
        return extracted_files

    # 1. Download
    if not os.path.exists(local_tar_path):
        print(f"Downloading archive: {s3_path}")
        fs.get(s3_path, local_tar_path)
    else:
        print(f"Archive cached: {local_tar_path}")

    # 2. Extract
    try:
        with tarfile.open(local_tar_path, "r:gz") as tar:
            all_members = tar.getnames()
            for target in target_files:
                matched = next((m for m in all_members if m.endswith(target)), None)
                if matched:
                    member = tar.getmember(matched)
                    member.name = os.path.basename(member.name)
                    dest_path = os.path.join(stream_snow_dir, member.name)
                    tar.extract(member, path=stream_snow_dir)
                    extracted_files.append(dest_path)
    except Exception as e:
        print(f"Error extracting archive {local_tar_path}: {e}")

    return extracted_files


def read_ioda_diagnostics(file_path, obs_type):
    """
    Reads IODA NetCDF file for 'totalSnowDepth' across both GHCN and IMS.

    Filtering Rules (Uniform for GHCN and IMS):
      - EffectiveQC1 == 0
      - ObsValue/totalSnowDepth > 0 (masks out locations <= 0)
    """
    try:
        ds = nc.Dataset(file_path, "r")
        var_name = "totalSnowDepth"

        # 1. Extract Latitudes & Longitudes
        if "MetaData" in ds.groups:
            meta = ds.groups["MetaData"]
            lats = meta.variables["latitude"][:]
            lons = meta.variables["longitude"][:]
        elif "latitude" in ds.variables and "longitude" in ds.variables:
            lats = ds.variables["latitude"][:]
            lons = ds.variables["longitude"][:]
        else:
            ds.close()
            return None, None, None, None

        # 2. Extract ombg, oman, EffectiveQC1, and ObsValue variables for totalSnowDepth
        ombg_var, oman_var, qc_var, obsval_var = None, None, None, None

        if "ombg" in ds.groups and "oman" in ds.groups:
            ombg_grp = ds.groups["ombg"]
            oman_grp = ds.groups["oman"]
            eqc_grp = ds.groups.get("EffectiveQC1", None)
            obsval_grp = ds.groups.get("ObsValue", None)

            if var_name in ombg_grp.variables:
                ombg_var = ombg_grp.variables[var_name]
                oman_var = oman_grp.variables[var_name]
                if eqc_grp and var_name in eqc_grp.variables:
                    qc_var = eqc_grp.variables[var_name]
                if obsval_grp and var_name in obsval_grp.variables:
                    obsval_var = obsval_grp.variables[var_name]
        else:
            # Flat NetCDF structure support
            if f"ombg_{var_name}" in ds.variables:
                ombg_var = ds.variables[f"ombg_{var_name}"]
                oman_var = ds.variables[f"oman_{var_name}"]
                qc_var = ds.variables.get(f"EffectiveQC1_{var_name}", None)
                obsval_var = ds.variables.get(f"ObsValue_{var_name}", None)

        if ombg_var is None or oman_var is None or qc_var is None or obsval_var is None:
            print(f"  [Info] Skipping {os.path.basename(file_path)}: Missing required groups/variables for 'totalSnowDepth'.")
            ds.close()
            return None, None, None, None

        ombg_val = np.asarray(ombg_var[:])
        oman_val = np.asarray(oman_var[:])
        qc_val = np.asarray(qc_var[:])
        obsval_val = np.asarray(obsval_var[:])

        # Handle Fill Values
        fill_val = getattr(ombg_var, "_FillValue", -3.368795e38)

        # 3. QC & Snow-Covered Filter Mask (EffectiveQC1 == 0 AND ObsValue > 0)
        qc_pass_mask = (
            (qc_val == 0) &
            (obsval_val > 0) &
            (ombg_val != fill_val) &
            (oman_val != fill_val) &
            ~np.isnan(ombg_val) &
            ~np.isnan(oman_val) &
            ~np.isnan(obsval_val)
        )

        n_pts = np.sum(qc_pass_mask)
        if n_pts == 0:
            unique_codes, counts = np.unique(qc_val, return_counts=True)
            qc_info = ", ".join([f"{c}:{cnt}" for c, cnt in zip(unique_codes, counts)])
            print(f"  [QC Debug] {os.path.basename(file_path)} ({obs_type.upper()}): 0 points passed filter. Found QC codes: [{qc_info}]")

        filtered_lats = np.asarray(lats[qc_pass_mask])
        filtered_lons = np.asarray(lons[qc_pass_mask])
        filtered_ombg = np.asarray(ombg_val[qc_pass_mask])
        filtered_oman = np.asarray(oman_val[qc_pass_mask])

        ds.close()
        return filtered_lats, filtered_lons, filtered_ombg, filtered_oman

    except Exception as e:
        print(f"Error reading or filtering {file_path}: {e}")
        return None, None, None, None


def plot_time_series(timestamps, mean_ombg, mean_oman, range_ombg, range_oman, figure_dir, stream_name, obs_type):
    """
    Plots spatial mean O - B and O - A time series with shaded Minimum-Maximum ranges for a specific instrument.
    """
    if len(timestamps) == 0:
        return

    save_path = os.path.join(figure_dir, f"{obs_type.lower()}_o-f_mean_timeseries.png")
    if os.path.exists(save_path):
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    ombg_min, ombg_max = zip(*range_ombg)
    oman_min, oman_max = zip(*range_oman)

    # 1. Shaded Min-Max Ranges
    ax.fill_between(timestamps, ombg_min, ombg_max, color="tab:blue", alpha=0.15, label=r"$\mathrm{O - B}$ Range (Min–Max)")
    ax.fill_between(timestamps, oman_min, oman_max, color="tab:red", alpha=0.15, label=r"$\mathrm{O - A}$ Range (Min–Max)")

    # 2. Mean Lines
    ax.plot(timestamps, mean_ombg, "o-", color="tab:blue", label=r"$\mathrm{O - B}$ Mean", linewidth=2)
    ax.plot(timestamps, mean_oman, "s-", color="tab:red", label=r"$\mathrm{O - A}$ Mean", linewidth=2)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Snow depth error (mm)", fontsize=11)
    ax.set_title(f"Snow Depth Diagnostic Error - {obs_type.upper()}", fontsize=12, fontweight="normal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=10, loc="upper right")

    fig.autofmt_xdate()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"    Time series saved to: {save_path}")


def plot_impact_map(all_lats, all_lons, all_ombg, all_oman, figure_dir, stream_name, obs_type, date_str=None):
    """
    Plots a 2-panel map with custom statistical inset box plots:
      - Panel 1: Background error (O - B)
      - Panel 2: Assimilation impact (|O - A| - |O - B|) [Blue = Improved, Red = Degraded]
    """
    if len(all_ombg) == 0:
        return

    # Calculate absolute error difference (|O-A| - |O-B|)
    impact = np.abs(all_oman) - np.abs(all_ombg)

    if date_str:
        file_name = f"{obs_type.lower()}_o-f_{date_str}.png"
        dt_val = datetime.strptime(date_str, "%Y%m%d%H")
        panel_title = f"{dt_val.strftime('%Y-%m-%d %H:00')} ({obs_type.upper()})"
    else:
        file_name = f"{obs_type.lower()}_o-f_mean_map.png"
        panel_title = f"Time-mean ({obs_type.upper()})"

    save_path = os.path.join(figure_dir, file_name)
    if os.path.exists(save_path):
        return

    fig, axes = plt.subplots(
        1, 2, figsize=(18, 7), subplot_kw={"projection": ccrs.PlateCarree()}
    )
    plt.subplots_adjust(wspace=0.08)

    land_color, ocean_color = "#d2b48c", "#add8e6"

    # Symmetric color limits per variable
    vmax_ombg = np.nanpercentile(np.abs(all_ombg), 95)
    vmax_impact = np.nanpercentile(np.abs(impact), 95)

    titles = [
        r"$\mathrm{O - B}$ (mm)",
        r"$|\mathrm{O - A}| - |\mathrm{O - B}|$ (mm)"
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
            for y_frac, val, color in [
                (0.85, max_val, "black"), (0.72, p95, "black"),
                (0.58, mean_val, "red"), (0.45, median, "blue"),
                (0.32, p5, "black"), (0.18, min_val, "black")
            ]:
                axins.text(x_pos, y_frac, f"{val:.1f}", transform=axins.transAxes,
                           fontsize=7.5, va='center', ha='right', color=color)

            axins.set_xlim(bar_x - 0.5, bar_x + 0.5)
            axins.set_ylim(y_min_pad, y_max_pad)
            axins.set_xticks([])
            axins.yaxis.tick_left()

            axins.set_ylabel(titles[i], fontsize=8, labelpad=2)
            axins.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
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
    """Processes observation diagnostics and plots figures for a single stream."""
    start_date = datetime.strptime(start_time_str, "%Y%m%d%H")
    end_date = datetime.strptime(END_TIME, "%Y%m%d%H") if END_TIME else None

    print("\n" + "="*70)
    print(f" PROCESSING DIAGNOSTICS STREAM: {stream_name}")
    print(f" Start Date: {start_time_str}")
    print(f" End Date  : {END_TIME if END_TIME else 'No Limit (Process all available dates)'}")
    print("="*70)

    figure_dir = os.path.join(ROOT_OUT, "figures", stream_name, "o-f")
    os.makedirs(figure_dir, exist_ok=True)

    current_date = start_date

    # Instrument-isolated storage structures
    obs_types = ["ghcn", "ims"]
    timestamps = {k: [] for k in obs_types}
    stats = {k: {"mean_ombg": [], "mean_oman": [], "range_ombg": [], "range_oman": []} for k in obs_types}
    all_spatial = {k: {"lats": [], "lons": [], "ombg": [], "oman": []} for k in obs_types}

    while True:
        if end_date and current_date > end_date:
            break

        extracted_files = download_and_extract_snow_diagnostics(stream_name, current_date)

        if not extracted_files:
            if END_TIME is None:
                print(f"  [Info] End of data stream reached at {current_date.strftime('%Y%m%d%H')}.")
                break

        cycle_str = current_date.strftime("%Y%m%d%H")

        for file_path in extracted_files:
            file_basename = os.path.basename(file_path).lower()
            obs_type = "ghcn" if "ghcn" in file_basename else "ims"

            lats, lons, ombg, oman = read_ioda_diagnostics(file_path, obs_type=obs_type)
            if ombg is not None and len(ombg) > 0:

                all_spatial[obs_type]["lats"].append(lats)
                all_spatial[obs_type]["lons"].append(lons)
                all_spatial[obs_type]["ombg"].append(ombg)
                all_spatial[obs_type]["oman"].append(oman)

                timestamps[obs_type].append(current_date)
                stats[obs_type]["mean_ombg"].append(np.mean(ombg))
                stats[obs_type]["mean_oman"].append(np.mean(oman))
                stats[obs_type]["range_ombg"].append((np.min(ombg), np.max(ombg)))
                stats[obs_type]["range_oman"].append((np.min(oman), np.max(oman)))

                plot_impact_map(
                    lats, lons, ombg, oman,
                    figure_dir, stream_name, obs_type=obs_type, date_str=cycle_str
                )

        current_date += timedelta(days=1)

    # Process and Plot Time Series & Spatial Means per Instrument
    for obs_type in obs_types:
        if timestamps[obs_type]:
            plot_time_series(
                timestamps[obs_type],
                stats[obs_type]["mean_ombg"],
                stats[obs_type]["mean_oman"],
                stats[obs_type]["range_ombg"],
                stats[obs_type]["range_oman"],
                figure_dir,
                stream_name,
                obs_type=obs_type
            )
        else:
            print(f"  [Warning] No valid data found for {obs_type.upper()} time series plot in {stream_name}.")

        if all_spatial[obs_type]["ombg"]:
            cat_lats = np.concatenate(all_spatial[obs_type]["lats"])
            cat_lons = np.concatenate(all_spatial[obs_type]["lons"])
            cat_ombg = np.concatenate(all_spatial[obs_type]["ombg"])
            cat_oman = np.concatenate(all_spatial[obs_type]["oman"])

            plot_impact_map(
                cat_lats, cat_lons, cat_ombg, cat_oman,
                figure_dir, stream_name, obs_type=obs_type, date_str=None
            )
        else:
            print(f"  [Warning] No valid spatial data found for {obs_type.upper()} time-mean map plot in {stream_name}.")


# --- Main Driver ---
def main():
    for stream_name, start_time_str in STREAMS:
        process_stream(stream_name, start_time_str)


if __name__ == "__main__":
    main()
