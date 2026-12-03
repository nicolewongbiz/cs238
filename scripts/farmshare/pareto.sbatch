#!/bin/bash
# Pareto sweep on Stanford FarmShare. From the repo root, after setup (see README):
#     sbatch scripts/farmshare/pareto.sbatch            # default 500 paired missions
#     sbatch scripts/farmshare/pareto.sbatch 1000
#SBATCH --job-name=rover-pareto
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%j.out
set -euo pipefail
EPISODES="${1:-500}"
source .venv/bin/activate
# Pass the allocation explicitly: --jobs 0 would count every core on the node.
python scripts/pareto.py --episodes "$EPISODES" --jobs "${SLURM_CPUS_PER_TASK:-4}"
python scripts/plot_pareto.py results/pareto_hazard0.15.csv
