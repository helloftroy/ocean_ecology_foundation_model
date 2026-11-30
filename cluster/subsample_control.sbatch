#!/bin/bash
#SBATCH --job-name=oefm_subsample
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu-a100-mig7
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-20
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Sample-size control for A vs D3 on the strict subset (scripts/subsample_control.py). Task 0-19: a
# random 393-event subset (strict size per year, no closeness filter); task 20: the strict mask
# itself (must reproduce eval_granite_strict). Rotation only, on stage1_5's embeddings, CPU only.
#   python scripts/subsample_control.py make data/eval_external/granite_strict.npz data/eval_external/subsample --n 20
#   sbatch --account=191001-366746 cluster/subsample_control.sbatch

set -euo pipefail
export OEFM_ENV="${OEFM_GPU_ENV:-/scratch/ptolemy/users/${USER}/envs/oefm_gpu}"
source "${SLURM_SUBMIT_DIR:-$(pwd)}/cluster/env.sh"
RUNS="${RUNS:-stage1_A stage1_D3}"; EMB="${EMB:-stage1_5}"; PREFIX="${PREFIX:-subsample}"
# D5: sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5",EMB=stage1_6,PREFIX=subsample_d5 cluster/subsample_control.sbatch
i=${SLURM_ARRAY_TASK_ID}
if [ "$i" -ge 20 ]; then s=strict; else s=$(printf %02d "$i"); fi
echo "Job started: $(date) | subset ${s} | runs ${RUNS} | embeddings ${EMB} | prefix ${PREFIX}"
python -m oefm.model.evaluate --runs ${RUNS} --tag "${PREFIX}_${s}" --workers 8 \
  --embeddings-from "${EMB}" --extra-features "data/eval_external/subsample/rand_${s}.npz" \
  --windows causal retro retro1 retro3 --steps robust --robust rotate --seq-covariates on
echo "Job finished: $(date)"
