#!/bin/bash
# Redraws every figure the sweep produces: the model comparison at each rung of
# the size ladder, and the scaling figure under each regime a run is evaluated
# in -- the three protocol regimes plus the branch-aware reading of the beam one,
# which shares its metrics file and differs only in the key suffix it reads.
#
# Run it from the repository root inside the environment, or submit it with
#     python scripts/slurm.py scripts/replot.sh
set -e
for regime in beam_score beam_marginal sample_score sample_frequency beam_score_branch; do
    echo "=== params_vs_metrics $regime"
    python scripts/plot_params_vs_metrics.py "$regime"
done
for size in $(python -c "from scripts.style import SIZES; print(' '.join(SIZES))"); do
    echo "=== model_comparison $size"
    python scripts/plot_model_comparison.py "$size"
done
echo "########## REPLOT DONE ##########"
