#!/bin/bash
#SBATCH --job-name=oefm_granite_fair
#SBATCH --partition=gpu-a100-mig7
#SBATCH --gres=none
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Granite vs our E1 on the Granite project's own eDNA test (scripts/granite_fair.py run): its Hellinger
# NMF targets (16S k7 / 18S k8), folds (event date, 12.6 km block, cruise; 3 repeats) and CatBoost probe,
# plus ridge and a 2024 hold-out. CPU only. Needs data/eval_external/granite_fair_inputs.npz (made on the
# laptop by `granite_fair.py prepare`) and catboost in the environment.
#   sbatch --account=191001-366746 --export=ALL,EMB=stage2_j5 cluster/granite_fair.sbatch
# G-fair2 (temperature + Granite concatenated; output dir gets SUFFIX):
#   sbatch --account=191001-366746 --export=ALL,EMB=stage2_j5,SUFFIX=_tc,EXTRA="--windows causal --extras temperature concat" cluster/granite_fair.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export OEFM_ENV="${OEFM_GPU_ENV:-/scratch/ptolemy/users/${USER}/envs/oefm_gpu}"
source cluster/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EMB="${EMB:-stage2_j5}"
python -c "import catboost, joblib, sklearn; print('catboost', catboost.__version__)"
echo "Job started: $(date) | embeddings eval_${EMB}"
python scripts/granite_fair.py run --inputs data/eval_external/granite_fair_inputs.npz \
  --emb-dir "data/runs/eval_${EMB}" --out "data/runs/granite_fair_${EMB}${SUFFIX:-}" ${EXTRA:-}
echo "Job finished: $(date)"
