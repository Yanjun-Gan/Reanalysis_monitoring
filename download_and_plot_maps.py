"""
=========================================================================================
GDAS Atmospheric Analysis Visualization Script
=========================================================================================
Author: Yanjun Gan
Date: July 2026
Description:
    This script downloads GDAS surface analysis NetCDF 
    files from the NOAA AWS S3 bucket. It extracts global 
    gridded variables (e.g., Snow Depth), masks out water/ocean bodies using the model's 
    vegetation classifications ("vtype"), and generates standard PlateCarree map projections.

Features:
    - Automatically streams/caches data files via "s3fs".
    - Distinctive custom styling differentiating land mass from ocean and water networks.
    - Decoupled color mapping: renders full statistical scale but caps map legend 
      at the 95th percentile to highlight spatial density variability.
    - Custom inset clean-style minimalist distribution box-and-whisker plot mapping 
      Max, 95%, Mean, 50%, 5%, and Min values.
    - Automatically organizes directory paths for data and production output graphics.

Requirements:
    - Packages: numpy, matplotlib, netCDF4, cartopy, s3fs
=========================================================================================
"""

import os
import s3fs
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from datetime import datetime, timedelta

# --- Configuration ---
START_DATE = datetime(2023, 1, 2, 0)
END_DATE = datetime(2023, 1, 2, 0)
FILENAME = "gdas.t00z.analysis.sfc.a006.nc"
VARIABLE_NAME = "snod"
LONG_NAME = "Snow depth"

# Directory Names
DATA_DIR = "analysis/atmos"
FIGURE_DIR = "figures/snod"  

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

fs = s3fs.S3FileSystem(anon=True)

def plot_nc_variable(file_path, dt_obj):
    try:
        ymd_hm = dt_obj.strftime("%Y-%m-%d %H:00")
        print("============================================================")
        print(f"Processing: {file_path}")

        dataset = nc.Dataset(file_path, 'r')
        raw_data = dataset.variables[VARIABLE_NAME][:]
        var_data = raw_data[0, :, :] if raw_data.ndim == 3 else raw_data

        # 1. Handle Vegetation Type for Water Masking
        if 'vtype' in dataset.variables:
            vtype_raw = dataset.variables['vtype'][:]
            vtype_data = vtype_raw[0, :, :] if vtype_raw.ndim == 3 else vtype_raw
            water_mask = (vtype_data == 0)
            var_data_masked = np.ma.masked_where(water_mask, var_data)
        else:
            var_data_masked = var_data

        if '_FillValue' in dataset.variables[VARIABLE_NAME].ncattrs():
            var_data_masked = np.ma.masked_equal(var_data_masked, dataset.variables[VARIABLE_NAME]._FillValue)

        # 2. Statistics
        valid_data = var_data_masked.compressed()
        s_stats = [
            np.max(valid_data), np.percentile(valid_data, 95),
            np.mean(valid_data), np.percentile(valid_data, 50),
            np.percentile(valid_data, 5), np.min(valid_data)
        ]
        s_max, s_95, s_mean, s_med, s_5, s_min = s_stats
        labels = ['Max', '95%', 'Mean', '50%', '5%', 'Min']

        lats = dataset.variables['lat'][:] if 'lat' in dataset.variables else dataset.variables['latitude'][:]
        lons = dataset.variables['lon'][:] if 'lon' in dataset.variables else dataset.variables['longitude'][:]
        units = dataset.variables[VARIABLE_NAME].getncattr('units') if 'units' in dataset.variables[VARIABLE_NAME].ncattrs() else ''

        # 3. Map Setup
        fig, ax = plt.subplots(figsize=(12, 8), subplot_kw={'projection': ccrs.PlateCarree()})
        land_color, ocean_color = '#d2b48c', '#add8e6'

        ax.add_feature(cfeature.LAND, facecolor=land_color, zorder=0)

        # Base Water Layer
        water_cmap = ListedColormap([ocean_color])
        water_plot_data = np.ma.masked_where(~water_mask, vtype_data)
        ax.pcolormesh(lons, lats, water_plot_data, transform=ccrs.PlateCarree(),
                      cmap=water_cmap, shading='auto', zorder=1)

        # Snow Layer
        snow_cmap = LinearSegmentedColormap.from_list('snow_fade', [land_color, '#ffffff'])
        snow_cmap.set_over('#ffffff')

        plot = ax.pcolormesh(lons, lats, var_data_masked, transform=ccrs.PlateCarree(),
                             cmap=snow_cmap, shading='auto',
                             vmin=s_min, vmax=s_95, zorder=2)

        # 4. Final Map Touches
        plt.colorbar(plot, orientation='horizontal', pad=0.1, aspect=50,
                     extend='max', label=f"{LONG_NAME} ({units})")

        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
        ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.4, zorder=3)

        ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(draw_labels=True, color='gray', linestyle='--', linewidth=0.5, zorder=4)
        gridlines.right_labels = gridlines.top_labels = False

        plt.title(f"GDAS Analysis: {VARIABLE_NAME}\nTime: {ymd_hm}", fontsize=14)

        # 5. Inset
        ax_ins = fig.add_axes([0.16, 0.37, 0.05, 0.20])
        ax_ins.patch.set_visible(False)
        ax_ins.vlines(0, s_min, s_max, colors='black', linewidth=1.0)
        ax_ins.hlines([s_min, s_max], -0.05, 0.05, colors='black', linewidth=1.0)
        box_width = 0.15
        rect = plt.Rectangle((-box_width/2, s_5), box_width, s_95-s_5,
                              facecolor='white', edgecolor='black', linewidth=1.0, zorder=2)
        ax_ins.add_patch(rect)
        ax_ins.hlines(s_med, -box_width/2, box_width/2, colors='black', linewidth=1.0, zorder=3)
        ax_ins.hlines(s_mean, -box_width/2, box_width/2, colors='red', linewidth=1.0, zorder=4)

        y_pos_text = np.linspace(0.8, 0.1, len(s_stats))
        for i, (lab, val) in enumerate(zip(labels, s_stats)):
            color = 'red' if lab == 'Mean' else 'black'
            ax_ins.text(0.9, y_pos_text[i], f"{lab}: {val:.3f}", transform=ax_ins.transAxes,
                        va='center', ha='left', fontsize=8, color=color,
                        fontweight='bold' if lab == 'Mean' else 'normal')

        ax_ins.set_xlim(-0.15, 0.15)
        ax_ins.set_xticks([])
        ax_ins.tick_params(axis='y', labelsize=8)
        ax_ins.set_ylabel(f"{LONG_NAME} ({units})", fontsize=9)
        
        ax_ins.spines['top'].set_visible(False)
        ax_ins.spines['right'].set_visible(False)

        # Save Path handling
        plot_filename = f"{VARIABLE_NAME.lower()}_{dt_obj.strftime('%Y%m%d_%H')}.png"
        save_path = os.path.join(FIGURE_DIR, plot_filename)
        
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"Figure saved to: {save_path}")

        plt.close() 
        dataset.close()

    except Exception as e:
        print(f"Error: {e}")

# --- Execution ---
current_date = START_DATE
while current_date <= END_DATE:
    year = current_date.strftime("%Y")
    month = current_date.strftime("%m")
    ymd = current_date.strftime("%Y%m%d")

    # Updated to follow the new v2 nested directory structure (Year/Month/YMD00)
    s3_path = (
        f"noaa-reanalyses-pds/analyses/scout_runs/"
        f"3dvar_coupledreanl_scoutrun_v2/"
        f"{year}/{month}/{ymd}00/gdas.{ymd}/00/analysis/atmos/{FILENAME}"
    )

    local_name = os.path.join(DATA_DIR, f"{ymd}_{FILENAME}")

    if fs.exists(s3_path):
        if not os.path.exists(local_name):
            print(f"Downloading {s3_path}...")
            fs.get(s3_path, local_name)
        plot_nc_variable(local_name, current_date)
    else:
        print(f"File not found on S3: {s3_path}")

    current_date += timedelta(days=1)
