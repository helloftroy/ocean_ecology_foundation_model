#!/bin/bash
#SBATCH --job-name=oefm_mur_days
#SBATCH --partition=service
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# MUR SST files for the Bio-GO-SHIP sample days before the archive (2011-2017; ~130 days, ~90 GB) into
# data/raw/mur_sst_extra (scripts/mur_days.py). Internet job, so on service. Does not use the manifest.
#   sbatch --account=191001-366746 cluster/mur_days.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source cluster/env.sh
echo "Job started: $(date)"
python scripts/mur_days.py --bundle data_biogoship/processed/regional/eval/benchmark_export \
  --have data/raw/mur_sst --out data/raw/mur_sst_extra --before 2017-11-03
du -sh data/raw/mur_sst_extra
echo "Job finished: $(date)"
