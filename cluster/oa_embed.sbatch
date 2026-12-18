#!/bin/bash
#SBATCH --job-name=oefm_oa_embed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu-a100-mig7
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# OA pilot: embeddings + per-sample QC at the 525 GOMECC-3 / -4 surface samples (scripts/oa_embed.py),
# config/oa_gomecc.yaml (the GOMECC corridors, data_oa/); with the pilot config only the 71 points in the
# pilot tiles get an embedding.
#   sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/oa_gomecc.yaml,OEFM_DATA_ROOT=$PWD/data_oa cluster/oa_embed.sbatch
#   sbatch --account=191001-366746 --export=ALL,RUNS="v3_A_s1 j5_A_s1",OUT=data/runs/oa_pilot cluster/oa_embed.sbatch

set -euo pipefail
export OEFM_ENV="${OEFM_GPU_ENV:-/scratch/ptolemy/users/${USER}/envs/oefm_gpu}"
source "${SLURM_SUBMIT_DIR:-$(pwd)}/cluster/env.sh"
RUNS="${RUNS:-v3_A_s1 j5_A_s1}"; OUT="${OUT:-${OEFM_DATA_ROOT:-data}/runs/oa_pilot}"
echo "Job started: $(date) | config ${OEFM_CONFIG:-config/pilot.yaml} | runs: ${RUNS} | out ${OUT}"
python scripts/oa_embed.py --points config/oa_pilot_points.csv --runs ${RUNS} --out "${OUT}" --workers 14 ${EXTRA:-}
echo "Job finished: $(date)"
