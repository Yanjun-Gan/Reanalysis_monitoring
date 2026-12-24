#!/usr/bin/env python3
"""
scout_run Snow-Cover Evaluation Against IMS

Description
-----------
Evaluates scout_run snow-cover fraction (snowc_ave) against daily IMS
snow-cover observations over the Northern Hemisphere.

For each configured Scout stream, the script:
  1. Discovers available runN directories and combines their model records,
     preferring newer runs when dates overlap.
  2. Selects the configured model cycle(s) and matches model dates with
     available daily IMS files.
  3. Applies the Northern Hemisphere evaluation mask together with the
     configured water and snow/ice land-cover masks.
  4. Calculates daily categorical snow-cover statistics and the
     Heidke Skill Score (HSS).
  5. Produces a period-mean snow-cover occurrence-frequency difference map
     (scout_run minus IMS) in percentage points.
  6. Produces a daily HSS time series.
  7. Produces a daily scout_run-versus-IMS snow-covered-area time series
     using latitude-dependent grid-cell area weighting.
  8. Checks the area identity
     scout_run - IMS = False Alarm - Miss using grid-cell area weighting.

Model input
-----------
Root directory:
    /media/darr/results/cylc-run/score-monitoring/cylc_scout_v2

Expected model file:
    <stream>/runN/share/snowc_ave_fv3.nc

IMS input
---------
Directory:
    /media/darr/data_raw/scout_v2/Yanjun.Gan/IMS

Primary IMS filename:
    IMSscf.C192.24km.YYYYMMDD.nc

Snow-cover definitions
----------------------
scout_run:
    snowc_ave > 0.5

IMS:
    IMS_class == 4

Evaluation domain
-----------------
Northern Hemisphere only. Water and the configured snow/ice land-cover
category are excluded when vtype is available.

Outputs
-------
For each stream, the script saves:
  - scout_run-minus-IMS snow-cover occurrence-frequency difference map
  - Daily HSS time series
  - Daily scout_run and IMS snow-covered-area time series

Snow-covered area is reported in million km^2.
Each STREAMS entry may define its own start and end time; an end time of
None means that no upper time limit is applied.
"""

import re
from datetime import datetime, time
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from matplotlib.colors import TwoSlopeNorm


# =============================================================================
# USER SETTINGS
# =============================================================================

ROOT_IN = Path("/media/darr/results/cylc-run/score-monitoring/cylc_scout_v2")
IMS_DIR = Path("/media/darr/data_raw/scout_v2/Yanjun.Gan/IMS")
ROOT_OUT = Path("/media/darr/data_raw/scout_v2/Yanjun.Gan/figures")

STREAMS = [
    # (stream_name, start_time, end_time)
    ("scout_1997_gdas_gsi_install2", "1997020500", None),
    ("scout_2013_gdas_gsi_install2", "2013010200", None),
    ("scout_2018_gdas_gsi_install2", "2018010200", None),
    ("scout_2023_gdas_gsi_install2", "2023010200", None),
]

CYCLE_HOURS = [0]

MODEL_VAR = "snowc_ave"
IMS_VAR = "IMS_class"
MODEL_SNOW_THRESHOLD = 0.5
IMS_SNOW_CLASS = 4

# IMS evaluation is restricted to the Northern Hemisphere because the
# IMS product used here does not provide Southern Hemisphere observations.
# Additional masks match the original evaluation:
#   vtype == 0  -> water
#   vtype == 15 -> snow/ice land-cover category
MASK_SOUTH_OF_EQUATOR = True
MASK_WATER = True
MASK_SNOW_ICE = True

N_BOOT = 10000
BOOTSTRAP_SEED = 42

# Color range for the occurrence-frequency difference map, in percentage
# points. Values outside this range are saturated at the end colors.
# Keeping a fixed range makes maps from different Scout streams comparable.
OCCURRENCE_DIFF_COLOR_LIMIT = 30.0

ROOT_OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================

def find_candidate_runs_descending(stream_dir: Path):
    """Return run directories sorted by run number, highest first."""
    if not stream_dir.exists():
        print(f"!! ERROR: stream directory does not exist: {stream_dir}")
        return []

    runs = []
    pattern = re.compile(r"^run(\d+)$")
    for entry in stream_dir.iterdir():
        if not entry.is_dir():
            continue
        match = pattern.match(entry.name)
        if match:
            runs.append((int(match.group(1)), entry.name))

    runs.sort(key=lambda x: x[0], reverse=True)
    return [name for _, name in runs]


def calculate_hss(model_binary, obs_binary, valid_mask):
    """Return FA, Hit, Miss, Correct Negative, and HSS."""
    fa = np.sum((model_binary == 1) & (obs_binary == 0) & valid_mask)
    hit = np.sum((model_binary == 1) & (obs_binary == 1) & valid_mask)
    miss = np.sum((model_binary == 0) & (obs_binary == 1) & valid_mask)
    cn = np.sum(valid_mask) - (fa + hit + miss)

    num = 2.0 * (hit * cn - fa * miss)
    den = (hit + miss) * (miss + cn) + (hit + fa) * (fa + cn)
    hss = num / den if den != 0 else np.nan

    return int(fa), int(hit), int(miss), int(cn), float(hss)


def calculate_gridcell_area_km2(lon2d, lat2d):
    """
    Calculate grid-cell area (km^2) for a regular latitude-longitude grid.

    The area is calculated on a sphere using latitude/longitude cell edges.
    This allows snow-cover area to be compared in physical units rather than
    simply counting grid cells, which would over-weight high latitudes.
    """
    earth_radius_km = 6371.0

    lons = np.asarray(lon2d[0, :], dtype=float)
    lats = np.asarray(lat2d[:, 0], dtype=float)

    if lons.size < 2 or lats.size < 2:
        raise ValueError("At least two longitude and latitude points are required.")

    # Longitude width. The Scout/IMS grid is regular, so the median spacing
    # is robust to the longitude seam.
    lon_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(lons)))
    dlon = float(np.median(np.abs(np.diff(lon_unwrapped))))
    if not np.isfinite(dlon) or dlon <= 0:
        raise ValueError("Could not determine a valid longitude spacing.")

    # Build latitude cell edges from center coordinates.
    lat_edges = np.empty(lats.size + 1, dtype=float)
    lat_edges[1:-1] = 0.5 * (lats[:-1] + lats[1:])
    lat_edges[0] = lats[0] - 0.5 * (lats[1] - lats[0])
    lat_edges[-1] = lats[-1] + 0.5 * (lats[-1] - lats[-2])
    lat_edges = np.clip(lat_edges, -90.0, 90.0)

    dlon_rad = np.deg2rad(dlon)
    lat_south = np.deg2rad(lat_edges[:-1])
    lat_north = np.deg2rad(lat_edges[1:])

    row_area = (
        earth_radius_km ** 2
        * dlon_rad
        * np.abs(np.sin(lat_north) - np.sin(lat_south))
    )

    return np.repeat(row_area[:, np.newaxis], lons.size, axis=1)


def format_time_axis(ax, dates):
    """
    Put a tick on the first day of every month but show only a subset of labels.

    <= about 1 year : label every 2 months
    1-3 years       : label every 6 months
    > about 3 years : label every year
    """
    dates = np.asarray(dates)
    date_span_days = (dates[-1] - dates[0]).days

    if date_span_days <= 400:
        major_locator = mdates.MonthLocator(bymonthday=1, interval=2)
        major_formatter = mdates.DateFormatter("%Y-%m")
    elif date_span_days <= 3 * 365:
        major_locator = mdates.MonthLocator(bymonthday=1, interval=6)
        major_formatter = mdates.DateFormatter("%Y-%m")
    else:
        major_locator = mdates.YearLocator()
        major_formatter = mdates.DateFormatter("%Y")

    ax.xaxis.set_major_locator(major_locator)
    ax.xaxis.set_major_formatter(major_formatter)

    # Minor ticks: first day of every month, no labels.
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=1))
    ax.tick_params(axis="x", which="major", length=5, labelsize=8)
    ax.tick_params(axis="x", which="minor", length=3, labelbottom=False)

    ax.set_xlim(dates[0], dates[-1])
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")


def bootstrap_mean_ci(values, n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    """Return mean and a bootstrap 95% CI for a single HSS time series."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, (np.nan, np.nan)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boot_means = values[idx].mean(axis=1)
    ci = np.percentile(boot_means, [2.5, 97.5])
    return float(values.mean()), (float(ci[0]), float(ci[1]))


def read_ims(ims_file: Path):
    """Read the first IMS record and return binary snow plus its grid."""
    with nc.Dataset(ims_file) as ds:
        if IMS_VAR not in ds.variables:
            raise KeyError(f"Variable {IMS_VAR!r} not found in {ims_file}")
        if "grid_xt" not in ds.variables or "grid_yt" not in ds.variables:
            raise KeyError(f"IMS grid coordinates not found in {ims_file}")

        ims_class = np.asarray(ds.variables[IMS_VAR][0, :, :])
        lons = np.asarray(ds.variables["grid_xt"][:])
        lats = np.asarray(ds.variables["grid_yt"][:])

    ims_snow = np.asarray(ims_class == IMS_SNOW_CLASS, dtype=np.float32)
    lon2d, lat2d = np.meshgrid(lons, lats)
    return ims_snow, lon2d, lat2d


def build_valid_mask(lat2d, vtype=None):
    """Build the Northern Hemisphere evaluation mask."""
    # IMS comparison is NH-only.
    if MASK_SOUTH_OF_EQUATOR:
        valid = lat2d >= 0
    else:
        valid = np.ones(lat2d.shape, dtype=bool)

    # Preserve the original vtype masking.
    if vtype is not None:
        if MASK_WATER:
            valid &= vtype != 0
        if MASK_SNOW_ICE:
            valid &= vtype != 15

    return valid


def get_model_records(file_path: Path, start_time: datetime, end_time: datetime | None):
    """
    Read 00Z model records from one run.

    Returns
    -------
    records : dict
        Keys are datetime.date objects; values are binary snow masks.
    lon2d, lat2d, vtype : arrays or None
    """
    records = {}

    with nc.Dataset(file_path) as ds:
        if MODEL_VAR not in ds.variables or "time" not in ds.variables:
            return records, None, None, None
        if "grid_xt" not in ds.variables or "grid_yt" not in ds.variables:
            raise KeyError(f"Model grid coordinates not found in {file_path}")

        time_var = ds.variables["time"]
        calendar = getattr(time_var, "calendar", "standard")
        raw_dates = nc.num2date(
            time_var[:], units=time_var.units, calendar=calendar
        )
        dates = [
            datetime(d.year, d.month, d.day, d.hour, d.minute, d.second)
            for d in raw_dates
        ]

        lons = np.asarray(ds.variables["grid_xt"][:])
        lats = np.asarray(ds.variables["grid_yt"][:])
        lon2d, lat2d = np.meshgrid(lons, lats)

        vtype = None
        if "vtype" in ds.variables:
            raw_vtype = ds.variables["vtype"][:]
            vtype = np.asarray(raw_vtype[0, :, :] if raw_vtype.ndim == 3 else raw_vtype)

        target = ds.variables[MODEL_VAR]

        for idx, dt in enumerate(dates):
            if dt < start_time or (end_time is not None and dt > end_time):
                continue
            if dt.hour not in CYCLE_HOURS:
                continue

            arr = np.asarray(target[idx, :, :])
            if np.ma.isMaskedArray(arr):
                arr = np.ma.filled(arr, np.nan)

            model_snow = np.asarray(arr > MODEL_SNOW_THRESHOLD, dtype=np.float32)
            records[dt.date()] = model_snow

    return records, lon2d, lat2d, vtype


def find_model_file(stream: str, run: str):
    return ROOT_IN / stream / run / "share" / f"{MODEL_VAR}_fv3.nc"


def find_ims_file(day):
    """Return the standard daily 24-km IMS file for a date."""
    return IMS_DIR / f"IMSscf.C192.24km.{day:%Y%m%d}.nc"


def discover_ims_file(day):
    """
    Find an IMS file for a date.

    The primary/current naming convention is checked first. A small fallback
    search is included because older periods may use a different filename.
    The function only returns files that actually exist; it never fabricates
    an older-product match.
    """
    primary = find_ims_file(day)
    if primary.exists():
        return primary

    # Fallback: search by date, while still restricting to NetCDF files in IMS_DIR.
    date_str = day.strftime("%Y%m%d")
    candidates = sorted(IMS_DIR.glob(f"*{date_str}*.nc"))
    if candidates:
        # Prefer filenames containing the expected 24-km product marker.
        preferred = [p for p in candidates if "24km" in p.name.lower()]
        return preferred[0] if preferred else candidates[0]

    return None


def stitch_model_runs(stream: str, start_time: datetime, end_time: datetime | None):
    """Stitch runN model output, preferring newer runs for overlaps."""
    all_days = {}
    lon2d = lat2d = vtype = None
    runs = find_candidate_runs_descending(ROOT_IN / stream)

    print(f"Runs (descending): {runs}")

    for run in runs:
        model_file = find_model_file(stream, run)
        if not model_file.exists():
            continue

        print(f"  Checking [{run}]: {model_file}")
        try:
            run_records, this_lon2d, this_lat2d, this_vtype = get_model_records(
                model_file, start_time, end_time
            )
        except Exception as exc:
            print(f"    [Warning] Failed to read {model_file.name}: {exc}")
            continue

        if not run_records:
            continue

        # Newer runs are processed first, so do not overwrite an already-used
        # date with an older run.
        for day, field in run_records.items():
            if day not in all_days:
                all_days[day] = field

        if lon2d is None:
            lon2d = this_lon2d
            lat2d = this_lat2d
            vtype = this_vtype

        earliest = min(run_records)
        latest = max(run_records)
        print(f"    Found {len(run_records)} records: {earliest} to {latest}")

        if datetime.combine(earliest, time.min) <= start_time:
            print(f"    Reached stream start {start_time:%Y-%m-%d %H:%M}; stop older-run search.")
            break
        print("    Run starts after requested stream start; searching previous run...")

    return all_days, lon2d, lat2d, vtype


# =============================================================================
# PLOTTING
# =============================================================================


def prepare_global_plot_grid(lon2d, lat2d, data):
    """
    Convert longitudes to [-180, 180) and reorder columns for global plotting.

    This affects plotting only. The underlying calculations remain on the
    original model/IMS grid. Reordering avoids the 0/360-degree seam causing
    one hemisphere to disappear in Cartopy pcolormesh plots.
    """
    lon_plot = ((np.asarray(lon2d, dtype=float) + 180.0) % 360.0) - 180.0
    lat_plot = np.asarray(lat2d, dtype=float)

    # The grid is rectilinear, so one longitude row defines the column order.
    order = np.argsort(lon_plot[0, :])
    lon_plot = lon_plot[:, order]
    lat_plot = lat_plot[:, order]
    data_plot = data[:, order]

    return lon_plot, lat_plot, data_plot

def plot_occurrence_frequency_difference_map(
    stream, matched_dates, model_frequency, ims_frequency,
    lon2d, lat2d, valid_mask, gridcell_area_km2, output_dir
):
    """
    Plot the period-mean snow-cover occurrence-frequency difference.

    At each grid cell:

        difference = 100 * (scout_run frequency - IMS frequency)

    Positive values mean scout_run has snow more often than IMS.
    Negative values mean IMS has snow more often than scout_run.
    """
    difference_pct = 100.0 * (model_frequency - ims_frequency)

    plot_mask = (~valid_mask) | (~np.isfinite(difference_pct))
    data = np.ma.masked_where(plot_mask, difference_pct)

    limit = float(OCCURRENCE_DIFF_COLOR_LIMIT)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError(
            "OCCURRENCE_DIFF_COLOR_LIMIT must be a positive finite number."
        )

    # Blue = IMS snow occurs more frequently.
    # Red  = scout_run snow occurs more frequently.
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgray")
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    valid_values = difference_pct[valid_mask & np.isfinite(difference_pct)]
    if valid_values.size:
        print("\n  Snow-cover occurrence-frequency difference")
        print("  ------------------------------------------")
        print(
            f"  scout_run - IMS range : "
            f"{np.nanmin(valid_values):+.2f} to {np.nanmax(valid_values):+.2f} percentage points"
        )
        map_area_bias = np.sum(
            gridcell_area_km2[valid_mask] *
            (model_frequency[valid_mask] - ims_frequency[valid_mask])
        ) / 1.0e6
        print(
            f"  Area-integrated bias  : "
            f"{map_area_bias:+.3f} million km^2"
        )
        print(f"  Map color range       : {-limit:.0f} to +{limit:.0f} percentage points")

    fig = plt.figure(figsize=(10, 5.2))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_facecolor("lightgray")

    # Normalize/sort longitudes for plotting.  Some Scout/IMS grids are stored
    # on a 0-360 degree longitude convention; plotting those directly on a
    # -180 to 180 map can leave one hemisphere blank.
    plot_lon2d, plot_lat2d, plot_data = prepare_global_plot_grid(
        lon2d, lat2d, data
    )

    mesh = ax.pcolormesh(
        plot_lon2d, plot_lat2d, plot_data,
        cmap=cmap, norm=norm, shading="auto",
        transform=ccrs.PlateCarree(), zorder=1,
    )

    ax.set_extent([-180, 180, 0, 90])
    ax.coastlines(linewidth=0.6, zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=True,
        linewidth=0.4, color="gray", alpha=0.6, linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8}
    gl.ylabel_style = {"size": 8}

    ax.set_title(
        f"{matched_dates[0]:%Y-%m-%d} to {matched_dates[-1]:%Y-%m-%d} ({stream})",
        fontsize=10,
    )

    cbar = fig.colorbar(
        mesh, ax=ax, orientation="horizontal",
        pad=0.08, shrink=0.78, extend="both",
    )
    cbar.set_label(
            "Snow-cover occurrence-frequency difference: scout_run \u2212 IMS (%)",
        fontsize=9,
    )
    cbar.ax.tick_params(labelsize=8)

    fig.text(
        0.5, 0.025,
        "Blue: IMS snow occurs more often    |    Red: scout_run snow occurs more often",
        ha="center", va="bottom", fontsize=8,
    )

    save_file = output_dir / "snowc_ave_vs_IMS_occurrence_frequency_difference_map.png"
    plt.savefig(save_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved occurrence-frequency difference map: {save_file}")


def plot_hss_timeseries(stream, matched_dates, hss_values, output_dir):
    """Plot daily scout_run-vs-IMS HSS for one stream."""
    fig, ax = plt.subplots(figsize=(10, 3.8))

    dates = np.asarray(matched_dates)
    hss_values = np.asarray(hss_values, dtype=float)

    ax.plot(
        dates, hss_values,
        linewidth=1.2, color="firebrick", alpha=0.85,
        label="scout_run vs. IMS",
    )
    ax.axhline(0.0, linewidth=0.7, color="gray", linestyle="--", alpha=0.6)

    ax.set_xlabel("Date", fontsize=9)
    ax.set_ylabel("Heidke Skill Score", fontsize=9)
    ax.set_title(f"{stream}: scout_run snow cover HSS vs. IMS (NH only)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_xmargin(0)

    format_time_axis(ax, dates)
    plt.yticks(fontsize=8)

    save_file = output_dir / (
        f"snowc_ave_vs_IMS_HSS_timeseries.png"
    )
    plt.savefig(save_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved HSS time series: {save_file}")


def plot_snow_area_timeseries(
    stream, matched_dates, scout_area_km2, ims_area_km2, output_dir
):
    """Plot daily Northern Hemisphere snow-covered area for scout_run and IMS."""
    fig, ax = plt.subplots(figsize=(10, 3.8))

    dates = np.asarray(matched_dates)
    scout_area = np.asarray(scout_area_km2, dtype=float) / 1.0e6
    ims_area = np.asarray(ims_area_km2, dtype=float) / 1.0e6

    ax.plot(
        dates, scout_area,
        linewidth=1.2, alpha=0.9,
        label="scout_run",
    )
    ax.plot(
        dates, ims_area,
        linewidth=1.2, alpha=0.9,
        label="IMS",
    )

    ax.set_xlabel("Date", fontsize=9)
    ax.set_ylabel(r"Snow-covered area ($10^6$ km$^2$)", fontsize=9)
    ax.set_title(
        f"Northern Hemisphere snow-covered area ({stream})",
        fontsize=10,
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9, frameon=False)
    ax.set_xmargin(0)

    format_time_axis(ax, dates)
    plt.yticks(fontsize=8)

    save_file = output_dir / "snowc_ave_vs_IMS_snow_area_timeseries.png"
    plt.savefig(save_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved snow-cover-area time series: {save_file}")


# =============================================================================
# ONE-STREAM EVALUATION
# =============================================================================

def evaluate_stream(stream: str, start_time_str: str, end_time_str: str | None):
    start_time = datetime.strptime(start_time_str, "%Y%m%d%H")
    end_time = datetime.strptime(end_time_str, "%Y%m%d%H") if end_time_str else None
    output_dir = ROOT_OUT / stream / MODEL_VAR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"STREAM: {stream}")
    print(f"Start : {start_time:%Y-%m-%d %H:%M}")
    print(f"End   : {end_time:%Y-%m-%d %H:%M}" if end_time is not None else "End   : no upper limit")
    print("=" * 78)

    model_days, lon2d, lat2d, vtype = stitch_model_runs(stream, start_time, end_time)
    if not model_days:
        print("  [Warning] No model snowc_ave data found. Skipping stream.")
        return

    matched_model = []
    matched_ims = []
    matched_dates = []
    hss_values = []
    counts = []
    scout_area_km2 = []
    ims_area_km2 = []
    false_alarm_area_km2 = []
    miss_area_km2 = []

    valid_mask = None
    gridcell_area_km2 = None
    coord_checked = False

    for day in sorted(model_days):
        ims_file = discover_ims_file(day)
        if ims_file is None:
            print(f"  [Skip] No IMS file found for {day:%Y-%m-%d}")
            continue

        try:
            ims_snow, ims_lon2d, ims_lat2d = read_ims(ims_file)
        except Exception as exc:
            print(f"  [Skip] Could not read IMS for {day:%Y-%m-%d}: {exc}")
            continue

        model_snow = model_days[day]

        if model_snow.shape != ims_snow.shape:
            print(
                f"  [Skip] Grid shape mismatch on {day:%Y-%m-%d}: "
                f"model={model_snow.shape}, IMS={ims_snow.shape}"
            )
            continue

        if not coord_checked:
            if lon2d is None or lat2d is None:
                lon2d, lat2d = ims_lon2d, ims_lat2d
            else:
                if not np.allclose(lon2d, ims_lon2d, equal_nan=True):
                    print("  [Warning] Model/IMS longitude grids differ.")
                if not np.allclose(lat2d, ims_lat2d, equal_nan=True):
                    print("  [Warning] Model/IMS latitude grids differ.")
            valid_mask = build_valid_mask(lat2d, vtype=vtype)
            gridcell_area_km2 = calculate_gridcell_area_km2(lon2d, lat2d)
            coord_checked = True

        valid = valid_mask & np.isfinite(model_snow) & np.isfinite(ims_snow)
        fa, hit, miss, cn, hss = calculate_hss(model_snow, ims_snow, valid)

        # Area-weighted snow cover using the same NH evaluation domain.
        scout_area = np.sum(
            gridcell_area_km2[(model_snow == 1) & valid]
        )
        ims_area = np.sum(
            gridcell_area_km2[(ims_snow == 1) & valid]
        )

        # Area-weighted categorical components. These provide a direct
        # consistency check for the snow-covered-area time series:
        #
        #   scout_run area - IMS area = False Alarm area - Miss area
        #
        false_alarm_area = np.sum(
            gridcell_area_km2[
                (model_snow == 1) & (ims_snow == 0) & valid
            ]
        )
        miss_area = np.sum(
            gridcell_area_km2[
                (model_snow == 0) & (ims_snow == 1) & valid
            ]
        )

        matched_model.append(model_snow)
        matched_ims.append(ims_snow)
        matched_dates.append(datetime.combine(day, time.min))
        hss_values.append(hss)
        counts.append((fa, hit, miss, cn))
        scout_area_km2.append(float(scout_area))
        ims_area_km2.append(float(ims_area))
        false_alarm_area_km2.append(float(false_alarm_area))
        miss_area_km2.append(float(miss_area))

        print(
            f"  {day:%Y-%m-%d}: IMS={ims_file.name} | "
            f"FA={fa:,} Hit={hit:,} Miss={miss:,} CN={cn:,} HSS={hss:.4f} | "
            f"Area Scout={scout_area/1.0e6:.3f}, IMS={ims_area/1.0e6:.3f} million km^2"
        )

    if not matched_model:
        print("  [Warning] No model/IMS dates could be matched. Skipping stream.")
        return

    # Snow-cover occurrence frequency across all matched days.
    # Do not threshold these period means back into categorical snow/no-snow.
    # Their continuous difference directly shows where scout_run has snow
    # more or less frequently than IMS.
    model_frequency = np.mean(np.stack(matched_model), axis=0)
    ims_frequency = np.mean(np.stack(matched_ims), axis=0)

    plot_occurrence_frequency_difference_map(
        stream=stream,
        matched_dates=matched_dates,
        model_frequency=model_frequency,
        ims_frequency=ims_frequency,
        lon2d=lon2d,
        lat2d=lat2d,
        valid_mask=valid_mask,
        gridcell_area_km2=gridcell_area_km2,
        output_dir=output_dir,
    )
    plot_hss_timeseries(stream, matched_dates, hss_values, output_dir)
    plot_snow_area_timeseries(
        stream,
        matched_dates,
        scout_area_km2,
        ims_area_km2,
        output_dir,
    )

    hss_arr = np.asarray(hss_values, dtype=float)
    finite = np.isfinite(hss_arr)
    hss_mean, hss_ci = bootstrap_mean_ci(hss_arr[finite])

    min_idx = int(np.nanargmin(hss_arr))
    max_idx = int(np.nanargmax(hss_arr))

    print("\n  Summary")
    print("  -------")
    print(f"  Matched days     : {finite.sum()}")
    print(f"  Period           : {matched_dates[0]:%Y-%m-%d} to {matched_dates[-1]:%Y-%m-%d}")
    print(f"  Mean daily HSS   : {hss_mean:.5f}")
    print(f"  95% bootstrap CI : [{hss_ci[0]:.5f}, {hss_ci[1]:.5f}]")
    print(f"  Minimum HSS      : {hss_arr[min_idx]:.5f} on {matched_dates[min_idx]:%Y-%m-%d}")
    print(f"  Maximum HSS      : {hss_arr[max_idx]:.5f} on {matched_dates[max_idx]:%Y-%m-%d}")
    scout_area_arr = np.asarray(scout_area_km2, dtype=float) / 1.0e6
    ims_area_arr = np.asarray(ims_area_km2, dtype=float) / 1.0e6
    false_alarm_area_arr = np.asarray(false_alarm_area_km2, dtype=float) / 1.0e6
    miss_area_arr = np.asarray(miss_area_km2, dtype=float) / 1.0e6

    area_bias = scout_area_arr - ims_area_arr
    categorical_area_bias = false_alarm_area_arr - miss_area_arr
    area_identity_residual = area_bias - categorical_area_bias

    print(f"  Mean Scout area  : {np.nanmean(scout_area_arr):.3f} million km^2")
    print(f"  Mean IMS area    : {np.nanmean(ims_area_arr):.3f} million km^2")
    print(f"  Mean area bias   : {np.nanmean(area_bias):+.3f} million km^2")
    print(f"  Mean FA area     : {np.nanmean(false_alarm_area_arr):.3f} million km^2")
    print(f"  Mean Miss area   : {np.nanmean(miss_area_arr):.3f} million km^2")
    print(
        f"  FA - Miss area   : "
        f"{np.nanmean(categorical_area_bias):+.3f} million km^2"
    )
    print(
        f"  Max identity err : "
        f"{np.nanmax(np.abs(area_identity_residual)):.6e} million km^2"
    )
    print(f"  Output directory : {output_dir}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    for stream, start_time_str, end_time_str in STREAMS:
        evaluate_stream(stream, start_time_str, end_time_str)

