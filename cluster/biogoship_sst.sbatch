#!/bin/bash
#SBATCH --job-name=oefm_bgs_sst
#SBATCH --partition=gpu-a100-mig7
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Satellite SST (MUR, global daily files kept in data/raw/mur_sst) at every Bio-GO-SHIP benchmark sample,
# for the diagnose step (scripts/biogoship_sst.py). CPU only, reads ~1 MUR file per sample day.
#   sbatch --account=191001-366746 cluster/biogoship_sst.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source cluster/env.sh
echo "Job started: $(date)"
python scripts/biogoship_sst.py --bundle data_biogoship/processed/regional/eval/benchmark_export \
  --mur-dir data/raw/mur_sst $( [ -d data/raw/mur_sst_extra ] && echo data/raw/mur_sst_extra ) --out data_biogoship/eval_external/biogoship_sst.csv
echo "Job finished: $(date)"
