#!/usr/bin/env bash
# ==============================================================================
# Rosa HPC SLURM Launcher (via Hydra Submitit + Tmux) — Journal 3 Transformer
# ==============================================================================
# Submits jobs to the Rosa SLURM cluster (hfag.p partition) from a detached
# master tmux session so Hydra's submitit launcher stays alive until all SLURM
# array tasks complete.
#
# Prerequisite on Rosa:
#   conda run -n j3 pip install hydra-submitit-launcher
#
# Usage (from anywhere on Rosa):
#   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-j3}"
SESSION="${SESSION:-rosa_j3_master}"
EXP_NAME="${EXP_NAME:-J3_cornell_ami_baselines}"

# Rosa SLURM resource defaults
PARTITION="${PARTITION:-hfag.p}"
GRES="${GRES:-gpu:L40S:1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-16}"
MEM_GB="${MEM_GB:-64}"
TIMEOUT_MIN="${TIMEOUT_MIN:-4320}"
ARRAY_PARALLELISM="${ARRAY_PARALLELISM:-8}"
MODULE_SETUP="${MODULE_SETUP:-module load Miniconda3/23.5.2-0}"

SLURM_ARGS="trainer.devices=[0] \
  hydra/launcher=submitit_slurm \
  hydra.launcher.partition=${PARTITION} \
  hydra.launcher.gres=\"${GRES}\" \
  hydra.launcher.cpus_per_task=${CPUS_PER_TASK} \
  hydra.launcher.mem_gb=${MEM_GB} \
  hydra.launcher.timeout_min=${TIMEOUT_MIN} \
  hydra.launcher.array_parallelism=${ARRAY_PARALLELISM} \
  hydra.launcher.setup=[\"${MODULE_SETUP}\"]"

COMMON_AMI="experiment_name=${EXP_NAME} logger.project=${EXP_NAME} dataset=ami dataset.only_8ch_circular=true"

# --- Pre-flight checks ---
if [[ ! -d "${PROJECT_ROOT}/data/datasets/ami/train" ]]; then
  echo "ERROR: Precomputed AMI dataset not found at ${PROJECT_ROOT}/data/datasets/ami/train" >&2
  echo "       Precompute data/datasets/ami ONCE first before submitting parallel SLURM jobs." >&2
  exit 1
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists. Attach ('tmux attach -t ${SESSION}') or kill it first." >&2
  exit 1
fi

echo "Starting master SLURM submission tmux session '${SESSION}' in ${PROJECT_ROOT}..."

# Window 0: Single-channel LogMel baseline (1 SLURM job via -m submitit_slurm)
CMD_LOGMEL="cd \"${PROJECT_ROOT}\" && DISPLAY=\"\" conda run -n ${CONDA_ENV} python scripts/main.py -m \
  ${COMMON_AMI} \
  model=osc \
  model.source_count_estimator.causal=false \
  hydra.launcher.name=\"J3_AMI_LogMel\" \
  ${SLURM_ARGS}; exec bash"

# Window 1: LogMel + CSIPD Early & Late FiLM baselines (2-job SLURM array via -m)
CMD_FUSION="cd \"${PROJECT_ROOT}\" && DISPLAY=\"\" conda run -n ${CONDA_ENV} python scripts/main.py -m \
  ${COMMON_AMI} \
  model=osc_fusion \
  model.source_count_estimator.fusion_mode=early,film \
  model.source_count_estimator.causal=false \
  hydra.launcher.name=\"J3_AMI_Fusion\" \
  ${SLURM_ARGS}; exec bash"

tmux new-session -d -s "${SESSION}" -n "0_ami_logmel" "${CMD_LOGMEL}"
tmux new-window -t "${SESSION}" -n "1_ami_fusion" "${CMD_FUSION}"

# ------------------------------------------------------------------------------
# Optional Template (Commented Out): Synthetic PRA-ANF Single-Stream Sweep
# ------------------------------------------------------------------------------
# CMD_PRA_SWEEP="cd \"${PROJECT_ROOT}\" && DISPLAY=\"\" conda run -n ${CONDA_ENV} python scripts/main.py -m \
#   experiment=J3_pra_anf \
#   dataset=pra_anf_circ_8ch,pra_anf_rand_8ch,pra_anf_rand_3-8ch \
#   model=osc \
#   model/feature_extractor=pure_stft,log_mel,gmsc,wgmsc \
#   model.source_count_estimator.causal=true \
#   hydra.launcher.name=\"J3_PRA_Sweep\" \
#   ${SLURM_ARGS}; exec bash"
# tmux new-window -t "${SESSION}" -n "2_pra_sweep" "${CMD_PRA_SWEEP}"

echo ""
echo "Master SLURM submission session '${SESSION}' is running in the background."
echo "  Attach master:  tmux attach -t ${SESSION}"
echo "  Check queue:    squeue -u \$USER"
echo "  Detach:         Ctrl+B, then D"
