#!/usr/bin/env bash
# ==============================================================================
# Push Precomputed Datasets from Ysera -> ROSA ($WORK/MuSE-Toolbox/data/datasets)
# ==============================================================================
# Uses resumable rsync so only precomputed memory-mapped arrays (*_audio.npy,
# *_sad.npy, *_meta.pt, single_speaker_index_*.npy) are transferred (no raw WAVs).
# Defaults to transferring the FULL `ami` dataset (`data/datasets/ami`).
#
# Usage (on ysera):
#   bash scripts/hpc/push_data_to_rosa.sh
#   bash scripts/hpc/push_data_to_rosa.sh --dry-run
#   bash scripts/hpc/push_data_to_rosa.sh --dataset ami --dataset sanity_ami
#   bash scripts/hpc/push_data_to_rosa.sh --all-datasets
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=rosa_config.env
source "${SCRIPT_DIR}/rosa_config.env"

DATASETS=()
ALL_DATASETS="false"
DRY_RUN="false"
BWLIMIT=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Resumable rsync push of precomputed datasets from ysera to ROSA.

Options:
  --dataset <id>     Dataset folder under data/datasets/ to push (repeatable).
                     Defaults to: ami (full precomputed AMI corpus).
  --all-datasets     Push every directory currently in data/datasets/.
  --dry-run          Preview rsync transfers without copying bytes.
  --bwlimit <KBPS>   Optional rsync bandwidth cap in KB/s.
  -h, --help         Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASETS+=("$2")
      shift 2
      ;;
    --all-datasets)
      ALL_DATASETS="true"
      shift
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    --bwlimit)
      BWLIMIT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ "${ALL_DATASETS}" == "true" ]]; then
  for d in "${LOCAL_ROOT}/data/datasets"/*; do
    [[ -d "${d}" ]] && DATASETS+=("$(basename "${d}")")
  done
elif [[ "${#DATASETS[@]}" -eq 0 ]]; then
  DATASETS=("ami")
fi

RSYNC_OPTS=(-avh --partial --info=progress2)
[[ "${DRY_RUN}" == "true" ]] && RSYNC_OPTS+=(--dry-run)
[[ -n "${BWLIMIT}" ]] && RSYNC_OPTS+=(--bwlimit="${BWLIMIT}")

echo "=== Pushing Precomputed Datasets to ${ROSA_SSH_HOST} ==="
echo "  Local root:  ${LOCAL_ROOT}/data/datasets"
echo "  Remote root: ${ROSA_SSH_HOST}:${ROSA_REPO_DIR}/data/datasets"
echo "  Datasets:    ${DATASETS[*]}"
echo "  Dry run:     ${DRY_RUN}"
echo ""

for ds in "${DATASETS[@]}"; do
  src_dir="${LOCAL_ROOT}/data/datasets/${ds}"
  if [[ ! -d "${src_dir}" ]]; then
    echo "ERROR: Local precomputed dataset directory not found: ${src_dir}" >&2
    exit 1
  fi

  remote_dir="${ROSA_REPO_DIR}/data/datasets/${ds}"
  if [[ "${DRY_RUN}" == "false" ]]; then
    ssh "${ROSA_SSH_HOST}" "mkdir -p '${remote_dir}'"
  fi

  echo "--- Syncing '${ds}' ---"
  rsync "${RSYNC_OPTS[@]}" "${src_dir}/" "${ROSA_SSH_HOST}:${remote_dir}/"
done

echo ""
echo "Dataset transfer finished."
