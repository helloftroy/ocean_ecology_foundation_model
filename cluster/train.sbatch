#!/bin/bash
#SBATCH --job-name=oefm_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Stage 1 training of one arm on 4 A100s (step 2.9). Saves before the 48 h limit and resubmits
# itself up to CHAIN more times; each run resumes from data/runs/<NAME>/checkpoint.pt.
#   sbatch --account=191001-366746 --export=ALL,ARM=B,CHAIN=3 cluster/train.sbatch
# Extra settings: OVERRIDES="optim.per_gpu_batch=4 optim.steps=30000" (from the benchmark).
# NAME: run name (default stage1_<ARM>), e.g. the second stage-1.5 reconstruction weight:
#   sbatch --account=191001-366746 --export=ALL,ARM=D,NAME=stage1_D3,OVERRIDES="loss.nu=0.3",CHAIN=1 cluster/train.sbatch

# EXCLUDE=<nodes>: also keep the follow-on jobs off these nodes (pass --exclude=<nodes> to the first sbatch too),
# e.g. EXCLUDE=ptolemy-gpu-02 (2026-12-13: its GPUs were held by something else; CUDA out of memory at set_device).
# Several nodes: Slurm hostlist syntax without commas (EXCLUDE=ptolemy-gpu-0[2-4]), or put EXCLUDE=a,b in front of
# sbatch as an environment variable; inside --export=... a comma starts the next variable.

set -euo pipefail
echo "Host: $(hostname) | GPUs in use before start:"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
# GPUs that are already full (2026-12-13: gpu-02 and gpu-03 handed out with ~80.8 GB of 81.9 GB in use; torch then
# fails at set_device with "CUDA error: out of memory"): report who holds them, resubmit this same job
# excluding this node (at most 3 times, GPU_RETRY), and stop before queueing a follow-on.
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 2000' | wc -l || echo 0)
if [ "${busy:-0}" -gt 0 ]; then
  echo "GPUs busy on $(hostname -s): ${busy} GPU(s) with > 2 GB already in use. Processes holding them:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | paste -sd, - || true)
  [ -n "${pids}" ] && ps -o user=,pid=,etime=,args= -p "${pids}" | cut -c1-200 || true
  tries="${GPU_RETRY:-0}"
  if [ "${tries}" -lt 3 ]; then
    ex="${EXCLUDE:+${EXCLUDE},}$(hostname -s)"
    # via the environment, not --export=...,EXCLUDE=a,b: --export splits on commas and drops ",b" (2026-12-14:
    # retry 3 lost gpu-03 and landed on it again)
    again=$(EXCLUDE="${ex}" GPU_RETRY=$((tries + 1)) sbatch --parsable --account="${SLURM_JOB_ACCOUNT}" \
            --exclude="${ex}" --export=ALL "${SLURM_SUBMIT_DIR:-$(pwd)}/cluster/train.sbatch")
    echo "Resubmitted as job ${again} excluding ${ex} (retry $((tries + 1)) of 3)"
  else
    echo "Busy GPUs on 3 nodes in a row: not resubmitting; tell the admins"
  fi
  exit 1
fi
export OEFM_ENV="${OEFM_GPU_ENV:-/scratch/ptolemy/users/${USER}/envs/oefm_gpu}"
source "${SLURM_SUBMIT_DIR:-$(pwd)}/cluster/env.sh"
ARM="${ARM:?set ARM=A, B, C or D}"
NAME="${NAME:-stage1_${ARM}}"
if [ "${CHAIN:-0}" -gt 0 ]; then
  next=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} --account="${SLURM_JOB_ACCOUNT}" \
         ${EXCLUDE:+--exclude=${EXCLUDE}} \
         --export=ALL,ARM=${ARM},NAME=${NAME},CHAIN=$((CHAIN - 1)) "${REPO_ROOT}/cluster/train.sbatch")
  echo "Queued follow-on job ${next} (CHAIN=$((CHAIN - 1)))"
fi
echo "Job started: $(date) | arm ${ARM} | run ${NAME} | overrides ${OVERRIDES:-none}"
torchrun --standalone --nproc_per_node=4 -m oefm.model.train --arm "${ARM}" --name "${NAME}" ${OVERRIDES:+--override ${OVERRIDES}}
# finished all steps: cancel the queued follow-on instead of letting it start and do nothing
if [ -n "${next:-}" ] && [ -f "${OEFM_DATA_ROOT}/runs/${NAME}/weights_final.pt" ]; then
  scancel "${next}" && echo "Training complete: cancelled follow-on job ${next}"
fi
echo "Job finished: $(date)"
