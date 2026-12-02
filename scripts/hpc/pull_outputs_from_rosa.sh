#!/usr/bin/env bash
# ==============================================================================
# Pull Training Outputs & Checkpoints from ROSA -> Ysera
# ==============================================================================
# By default, pulls EVERYTHING inside ROSA's outputs/ directory (including
# checkpoints/*.ckpt, results CSVs, system_profile.{json,csv}, main.log,
# .hydra/, wandb/, and slurm_logs/) so pulled runs match native ysera runs.
#
# Usage (on ysera):
#   bash scripts/hpc/pull_outputs_from_rosa.sh
#   bash scripts/hpc/pull_outputs_from_rosa.sh --exp J3_cornell_ami_baselines
#   bash scripts/hpc/pull_outputs_from_rosa.sh --exp J3_cornell_ami_baselines --sync-wandb
#   bash scripts/hpc/pull_outputs_from_rosa.sh --dry-run
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=rosa_config.env
source "${SCRIPT_DIR}/rosa_config.env"

EXP_NAME=""
TASK_NAME="source_counting"
INCLUDE_CHECKPOINTS="true"
SYNC_WANDB="false"
DRY_RUN="false"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Resumable rsync pull of outputs (including checkpoints by default) from ROSA to ysera.

Options:
  --exp <name>             Sync only outputs/<task>/<name>/ (+ outputs/slurm_logs/).
                           When omitted, syncs the entire outputs/ directory.
  --task <name>            Task subdir under outputs/ when --exp is set (default: source_counting).
  --exclude-checkpoints    Skip *.ckpt files for fast metadata-only pulls.
  --sync-wandb             After pulling, run 'wandb sync' on any pulled offline-run-* folders.
  --dry-run                Preview rsync transfers without copying bytes.
  -h, --help               Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp) EXP_NAME="$2"; shift 2 ;;
    --task) TASK_NAME="$2"; shift 2 ;;
    --exclude-checkpoints) INCLUDE_CHECKPOINTS="false"; shift ;;
    --sync-wandb) SYNC_WANDB="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

RSYNC_OPTS=(-avh --partial --info=progress2)
[[ "${INCLUDE_CHECKPOINTS}" == "false" ]] && RSYNC_OPTS+=(--exclude='*.ckpt')
[[ "${DRY_RUN}" == "true" ]] && RSYNC_OPTS+=(--dry-run)

echo "=== Pulling Outputs from ${ROSA_SSH_HOST} ==="
echo "  Checkpoints included: ${INCLUDE_CHECKPOINTS}"
echo "  Dry run:              ${DRY_RUN}"
echo ""

if [[ -n "${EXP_NAME}" ]]; then
  REMOTE_EXP="${ROSA_REPO_DIR}/outputs/${TASK_NAME}/${EXP_NAME}"
  LOCAL_EXP="${LOCAL_ROOT}/outputs/${TASK_NAME}/${EXP_NAME}"
  mkdir -p "${LOCAL_EXP}"
  echo "--- Syncing ${TASK_NAME}/${EXP_NAME} ---"
  rsync "${RSYNC_OPTS[@]}" "${ROSA_SSH_HOST}:${REMOTE_EXP}/" "${LOCAL_EXP}/"

  REMOTE_SLURM="${ROSA_REPO_DIR}/outputs/slurm_logs"
  LOCAL_SLURM="${LOCAL_ROOT}/outputs/slurm_logs"
  if ssh "${ROSA_SSH_HOST}" "test -d '${REMOTE_SLURM}'" 2>/dev/null; then
    mkdir -p "${LOCAL_SLURM}"
    echo "--- Syncing slurm_logs ---"
    rsync "${RSYNC_OPTS[@]}" "${ROSA_SSH_HOST}:${REMOTE_SLURM}/" "${LOCAL_SLURM}/"
  fi
  SYNC_TARGET="${LOCAL_EXP}"
else
  LOCAL_OUT="${LOCAL_ROOT}/outputs"
  mkdir -p "${LOCAL_OUT}"
  echo "--- Syncing full outputs/ directory ---"
  rsync "${RSYNC_OPTS[@]}" "${ROSA_SSH_HOST}:${ROSA_REPO_DIR}/outputs/" "${LOCAL_OUT}/"
  SYNC_TARGET="${LOCAL_OUT}"
fi

if [[ "${SYNC_WANDB}" == "true" && "${DRY_RUN}" == "false" ]]; then
  if [[ -x "${YSERA_WANDB_BIN}" ]]; then
    mapfile -t OFFLINE_RUNS < <(find "${SYNC_TARGET}" -type d -name "offline-run-*" | sort)
    if [[ "${#OFFLINE_RUNS[@]}" -eq 0 ]]; then
      echo "No offline WandB runs found under ${SYNC_TARGET}."
    else
      echo "--- Syncing ${#OFFLINE_RUNS[@]} offline WandB run(s) ---"
      for run_dir in "${OFFLINE_RUNS[@]}"; do
        "${YSERA_WANDB_BIN}" sync "${run_dir}"
      done
    fi
  else
    echo "WARNING: wandb binary not found at ${YSERA_WANDB_BIN}; skipping WandB sync." >&2
  fi
fi

echo ""
echo "Output pull finished."
