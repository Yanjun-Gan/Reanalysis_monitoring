#!/bin/bash
#SBATCH --job-name=multi_plot_job
#SBATCH --partition=medmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=multi_plot_%j.out
#SBATCH --error=multi_plot_%j.err

echo "Starting job $SLURM_JOB_ID at $(date)"
echo "Running on $(hostname)"
echo "Working directory: $(pwd)"

PYTHON=/media/darr/opt/micromamba/envs/darr_score_sqlalchemy1_env/bin/python3

echo "Python executable: $PYTHON"
$PYTHON --version

echo "--- Running plot_atmos_o-f.py ---"
$PYTHON /media/darr/share/Yanjun.Gan/evaluation/plot_atmos_o-f.py

echo "--- Running plot_snow_o-f.py ---"
$PYTHON /media/darr/share/Yanjun.Gan/evaluation/plot_snow_o-f.py

echo "--- Running plot_land_variables.py ---"
$PYTHON /media/darr/share/Yanjun.Gan/evaluation/plot_land_variables.py

echo "Finished all scripts at $(date)"
