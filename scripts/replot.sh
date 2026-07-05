#!/bin/bash
#SBATCH --partition=amdfast
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --job-name=replot
#SBATCH --output=outputs/logs/replot_%j.out
set -e
cd /home/papezmil/design/MechReact
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
export PYTHONPATH=.
python scripts/plot_params_vs_metrics.py
python scripts/plot_model_comparison.py
echo "########## REPLOT DONE ##########"
