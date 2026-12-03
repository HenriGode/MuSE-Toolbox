#!/usr/bin/env bash
# DEPRECATED: Use 'bash scripts/launch.sh ysera experiments/source_counting/journal3_transformer/cornells_baselines/<run>.yaml --smoke' instead.
# ==============================================================================
# End-to-End Smoke Test Launcher — 3 Non-Causal Cornell AMI 8-ch Baselines
# ==============================================================================
# Exercises the full pipeline (training, validation, best-ckpt testing, metrics,
# CSV result saving, and WandB logging) with limited epochs and batches:
#   - max_epochs:        2
#   - train batches:     8  (8 x 16 = 128 chunks/epoch)
#   - val batches:       4  (4 x 16 = 64 chunks)
#   - test batches:    128  (8 x 16 single-item chunks)
#
# Usage:
#   bash experiments/source_counting/journal3_transformer/run_ysera_smoke_test.sh
#   bash experiments/source_counting/journal3_transformer/run_ysera_smoke_test.sh --tmux
#   bash experiments/source_counting/journal3_transformer/run_ysera_smoke_test.sh --offline
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/henrig/.conda/envs/j3/bin/python}"
SESSION="${SESSION:-j3_ami_smoke_test}"
EXP_NAME="${EXP_NAME:-J3_cornell_ami_smoke_test}"
GPU="${GPU:-0}"
GPUS=(0 1 2)

USE_TMUX="false"
OFFLINE_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tmux)
      USE_TMUX="true"
      shift
      ;;
    --offline)
      OFFLINE_FLAG="logger.offline=true"
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument '$1'. Supported: --tmux, --offline, -h/--help" >&2
      exit 1
      ;;
  esac
done

WINDOW_NAMES=(
  "0_logmel_smoke"
  "1_early_smoke"
  "2_film_smoke"
)

COMMON_ARGS="experiment_name=${EXP_NAME} \
  logger.project=${EXP_NAME} \
  ${OFFLINE_FLAG} \
  dataset=ami \
  dataset.only_8ch_circular=true \
  trainer.max_epochs=2 \
  +trainer.limit_train_batches=8 \
  +trainer.limit_val_batches=4 \
  +trainer.limit_test_batches=128"

RUN_OVERRIDES=(
  "${COMMON_ARGS} model=osc model.source_count_estimator.causal=false"
  "${COMMON_ARGS} model=osc_fusion model.source_count_estimator.fusion_mode=early model.source_count_estimator.causal=false"
  "${COMMON_ARGS} model=osc_fusion model.source_count_estimator.fusion_mode=film model.source_count_estimator.causal=false"
)

# --- Pre-flight checks ---
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python binary not found or not executable at: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${PROJECT_ROOT}/data/datasets/ami/train" ]]; then
  echo "ERROR: Precomputed AMI dataset not found at ${PROJECT_ROOT}/data/datasets/ami/train" >&2
  echo "       Run 'bash scripts/prepare_ami.sh --tmux' first." >&2
  exit 1
fi

if [[ "${USE_TMUX}" == "true" ]]; then
  if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "ERROR: tmux session '${SESSION}' already exists. Attach ('tmux attach -t ${SESSION}') or kill it first." >&2
    exit 1
  fi

  echo "Launching 3 smoke-test runs in detached tmux session '${SESSION}' across GPUs ${GPUS[*]}..."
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
    echo "  [GPU ${gpu}] ${win}"
    sleep 2
  done

  echo ""
  echo "All 3 smoke-test runs launched in tmux session '${SESSION}'."
  echo "  Attach: tmux attach -t ${SESSION}"
  echo "  Detach: Ctrl+B, then D"
else
  cd "${PROJECT_ROOT}"
  for i in "${!WINDOW_NAMES[@]}"; do
    win="${WINDOW_NAMES[$i]}"
    overrides="${RUN_OVERRIDES[$i]}"
    echo ""
    echo "======================================================================"
    echo "Running smoke test $((i + 1))/${#WINDOW_NAMES[@]} (${win}) on GPU ${GPU}..."
    echo "======================================================================"
    # shellcheck disable=SC2086
    DISPLAY="" "${PYTHON_BIN}" scripts/main.py ${overrides} trainer.devices="[${GPU}]"
  done

  echo ""
  echo "All 3 smoke-test runs completed successfully!"
  echo "Inspect outputs under: ${PROJECT_ROOT}/outputs/source_counting/${EXP_NAME}/"
fi
