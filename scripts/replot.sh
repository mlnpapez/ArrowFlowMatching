#!/bin/bash
#SBATCH --partition=amdfast
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --job-name=replot
#SBATCH --output=outputs/logs/replot_%j.out
# Redraws every figure the sweep produces: the model comparison at each rung of
# the size ladder, and the scaling figure under each regime a run is evaluated
# in -- the three protocol regimes plus the branch-aware reading of the beam one,
# which shares its metrics file and differs only in the key suffix it reads.
set -e
cd /home/papezmil/design/MechReact
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate basic
export PYTHONPATH=.
for regime in beam_score beam_marginal sample_score sample_frequency beam_score_branch; do
    echo "=== params_vs_metrics $regime"
    python scripts/plot_params_vs_metrics.py "$regime"
done
for size in $(python -c "from scripts.style import SIZES; print(' '.join(SIZES))"); do
    echo "=== model_comparison $size"
    python scripts/plot_model_comparison.py "$size"
done
echo "########## REPLOT DONE ##########"
