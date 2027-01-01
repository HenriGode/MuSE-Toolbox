#!/bin/bash
# ==============================================================================
# Generic Native Slurm Job-Array Worker for MuSE-Toolbox on UOL ROSA
# ==============================================================================
# Reads Hydra CLI override lines from MANIFEST_FILE and executes task
# SLURM_ARRAY_TASK_ID on GPU 0. Resource flags (--partition, --gres, --time,
# --cpus-per-task, --mem, --array) are supplied at submission time via `sbatch`.
# ==============================================================================

set -euo pipefail

: "${MANIFEST_FILE:?MANIFEST_FILE must be exported when submitting via sbatch}"
: "${ROSA_REPO_DIR:?ROSA_REPO_DIR must be exported}"
: "${ROSA_CONDA_ENV_PREFIX:?ROSA_CONDA_ENV_PREFIX must be exported}"

ROSA_CACHE_DIR="${ROSA_CACHE_DIR:-$(dirname "${ROSA_REPO_DIR}")/.cache}"
ROSA_CONDA_MODULE="${ROSA_CONDA_MODULE:-Anaconda3/2023.09-0}"
WANDB_MODE_POLICY="${WANDB_MODE_POLICY:-auto}"

if ! type module >/dev/null 2>&1; then
  [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
  [[ -f /etc/profile.d/lmod.sh ]] && source /etc/profile.d/lmod.sh
fi
if type module >/dev/null 2>&1; then
  module load "${ROSA_CONDA_MODULE}" || true
fi

export PATH="${ROSA_CONDA_ENV_PREFIX}/bin:${PATH}"
PYTHON_BIN="${ROSA_CONDA_ENV_PREFIX}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python binary not found at ${PYTHON_BIN}" >&2
  exit 1
fi

mapfile -t TASKS < <(grep -vE '^\s*(#|$)' "${MANIFEST_FILE}")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [[ "${TASK_ID}" -lt 0 || "${TASK_ID}" -ge "${#TASKS[@]}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID=${TASK_ID} out of range [0, ${#TASKS[@]})." >&2
  exit 1
fi
TASK_OVERRIDES="${TASKS[$TASK_ID]}"

export PROJECT_ROOT="${ROSA_REPO_DIR}"
export DISPLAY=""
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TORCH_HOME="${ROSA_CACHE_DIR}/torch"
export WANDB_CACHE_DIR="${ROSA_CACHE_DIR}/wandb"
export WANDB_DIR="${ROSA_REPO_DIR}/outputs"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID:-$$}"
export HYDRA_FULL_ERROR=1
mkdir -p "${MPLCONFIGDIR}"

# Raise soft open-file limit to hard limit (avoids EMFILE on large mmap datasets)
HARD_NOFILE="$(ulimit -Hn 2>/dev/null || echo '')"
if [[ -n "${HARD_NOFILE}" && "${HARD_NOFILE}" != "unlimited" ]]; then
  ulimit -n "${HARD_NOFILE}" 2>/dev/null || true
elif [[ "${HARD_NOFILE}" == "unlimited" ]]; then
  ulimit -n 65536 2>/dev/null || true
fi

case "${WANDB_MODE_POLICY}" in
  offline)
    export WANDB_MODE=offline
    ;;
  online)
    export WANDB_MODE=online
    ;;
  auto)
    if command -v curl >/dev/null 2>&1 && curl -sI --max-time 4 https://api.wandb.ai >/dev/null 2>&1; then
      export WANDB_MODE=online
    else
      echo "NOTE: https://api.wandb.ai unreachable from compute node; switching to WANDB_MODE=offline."
      export WANDB_MODE=offline
    fi
    ;;
  *)
    echo "ERROR: Invalid WANDB_MODE_POLICY='${WANDB_MODE_POLICY}'" >&2
    exit 1
    ;;
esac

cd "${ROSA_REPO_DIR}"
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"

echo "=============================================================================="
echo "SLURM Job ID:       ${SLURM_JOB_ID:-none} (Array Task ${TASK_ID} of ${#TASKS[@]})"
echo "Node / Partition:   $(hostname) / ${SLURM_JOB_PARTITION:-unknown}"
echo "Account / CPUs:     ${SLURM_JOB_ACCOUNT:-unknown} / ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Git SHA:            ${GIT_SHA}"
echo "Python:             ${PYTHON_BIN}"
echo "WANDB_MODE:         ${WANDB_MODE}"
echo "Manifest:           ${MANIFEST_FILE}"
echo "Overrides:          ${TASK_OVERRIDES}"
echo "=============================================================================="
nvidia-smi -L || true
echo ""

eval "TASK_ARGS=(${TASK_OVERRIDES})"
exec "${PYTHON_BIN}" scripts/main.py "${TASK_ARGS[@]}" trainer.devices=[0]
