#!/bin/bash
# Pareto sweep on Stanford FarmShare. From the repo root, after setup (see README):
#     sbatch scripts/farmshare/pareto.sbatch                 # 500 paired missions, hazard prior 0.15
#     sbatch scripts/farmshare/pareto.sbatch 500 0.25        # another hazard prior
# Each hazard prior writes its own results/pareto_hazard<p>.{csv,pdf,png}, so jobs can run side by side.
#SBATCH --job-name=rover-pareto
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --output=slurm-pareto-%j.out
set -euo pipefail
EPISODES="${1:-500}"
HAZARD="${2:-0.15}"
source .venv/bin/activate
TAG=$(python -c 'import sys; print(f"{float(sys.argv[1]):g}")' "$HAZARD")
# Pass the allocation explicitly: --jobs 0 would count every core on the node.
python scripts/pareto.py --episodes "$EPISODES" --hazard-prob "$HAZARD" --jobs "${SLURM_CPUS_PER_TASK:-4}"
python scripts/plot_pareto.py "results/pareto_hazard${TAG}.csv"
