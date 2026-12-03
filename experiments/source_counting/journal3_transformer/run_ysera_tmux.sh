#!/usr/bin/env bash
# DEPRECATED: Use 'bash scripts/launch.sh ysera experiments/source_counting/journal3_transformer/cornells_baselines/<run>.yaml' instead.
# ==============================================================================
# Local Multi-GPU Tmux Launcher (Ysera) — Journal 3 Transformer Baselines
# ==============================================================================
# Launches the 3 non-causal Cornell et al. (2022) AMI 8-ch baselines in parallel
# across separate GPUs inside a detached tmux session.
#
# Logger names & output directories are generated automatically via ${run_name:...}:
#   0 -> ami_8ch_logmel_transformer_noncausal
#   1 -> ami_8ch_logmel+csipd_transformer_early_noncausal
#   2 -> ami_8ch_logmel+csipd_transformer_film_noncausal
#
# Usage (from anywhere):
#   bash experiments/source_counting/journal3_transformer/run_ysera_tmux.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/henrig/.conda/envs/j3/bin/python}"
SESSION="${SESSION:-j3_ami_baselines}"
EXP_NAME="${EXP_NAME:-J3_cornell_ami_baselines}"

# Map each run below to a physical GPU index on Ysera (4x RTX A5000: 0, 1, 2, 3)
GPUS=(0 1 2)

WINDOW_NAMES=(
  "0_logmel_nc"
  "1_early_nc"
  "2_film_nc"
  # --- Uncomment together with GPUS=(0 1 2) for Phase 2 (Causal Baselines) ---
  # "0_logmel_causal"
  # "1_early_causal"
  # "2_film_causal"
)

COMMON_ARGS="experiment_name=${EXP_NAME} logger.project=${EXP_NAME} dataset=ami dataset.only_8ch_circular=true"

RUN_OVERRIDES=(
  "${COMMON_ARGS} model=osc model.source_count_estimator.causal=false"
  "${COMMON_ARGS} model=osc_fusion model.source_count_estimator.fusion_mode=early model.source_count_estimator.causal=false"
  "${COMMON_ARGS} model=osc_fusion model.source_count_estimator.fusion_mode=film model.source_count_estimator.causal=false"
  # --- Phase 2: Strictly Causal Baselines (decide chunking before enabling) ---
  # "${COMMON_ARGS} model=osc model.source_count_estimator.causal=true"
  # "${COMMON_ARGS} model=osc_fusion model.source_count_estimator.fusion_mode=early model.source_count_estimator.causal=true"
  # "${COMMON_ARGS} model=osc_fusion model.source_count_estimator.fusion_mode=film model.source_count_estimator.causal=true"
)

# --- Pre-flight checks ---
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python binary not found or not executable at: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${PROJECT_ROOT}/data/datasets/ami/train" ]]; then
  echo "ERROR: Precomputed AMI dataset not found at ${PROJECT_ROOT}/data/datasets/ami/train" >&2
  echo "       Precompute data/datasets/ami ONCE first to avoid parallel prepare_data() races." >&2
  exit 1
fi

if [[ "${#WINDOW_NAMES[@]}" -ne "${#RUN_OVERRIDES[@]}" ]] || [[ "${#WINDOW_NAMES[@]}" -gt "${#GPUS[@]}" ]]; then
  echo "ERROR: Array length mismatch (WINDOW_NAMES=${#WINDOW_NAMES[@]}, RUN_OVERRIDES=${#RUN_OVERRIDES[@]}, GPUS=${#GPUS[@]})." >&2
  exit 1
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists. Attach ('tmux attach -t ${SESSION}') or kill it first." >&2
  exit 1
fi

echo "Starting tmux session '${SESSION}' in ${PROJECT_ROOT}..."

for i in "${!WINDOW_NAMES[@]}"; do
  win="${WINDOW_NAMES[$i]}"
  gpu="${GPUS[$i]}"
  overrides="${RUN_OVERRIDES[$i]}"
  cmd="cd \"${PROJECT_ROOT}\" && DISPLAY=\"\" \"${PYTHON_BIN}\" scripts/main.py ${overrides} trainer.devices=[${gpu}]; exec bash"

  if [[ "${i}" -eq 0 ]]; then
    tmux new-session -d -s "${SESSION}" -n "${win}" "${cmd}"
  else
    tmux new-window -t "${SESSION}" -n "${win}" "${cmd}"
  fi

  echo "  [GPU ${gpu}] ${win} -> ${overrides}"
  sleep 2
done

echo ""
echo "All ${#WINDOW_NAMES[@]} runs launched in detached tmux session '${SESSION}'."
echo "  Attach:  tmux attach -t ${SESSION}"
echo "  Detach:  Ctrl+B, then D"
echo "  List:    tmux ls"
