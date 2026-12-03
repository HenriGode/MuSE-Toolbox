#!/usr/bin/env bash
# ==============================================================================
# Push Precomputed Datasets from Ysera -> Remote Servers (ROSA / Nefarian / Onyxia)
# ==============================================================================
# Uses resumable rsync so only precomputed memory-mapped arrays are transferred.
# Defaults to transferring the FULL `ami` dataset (`data/datasets/ami`).
#
# Usage (on ysera):
#   bash scripts/hpc/push_data.sh --target nefarian
#   bash scripts/hpc/push_data.sh --target nefarian --target onyxia
#   bash scripts/hpc/push_data.sh --target lab --dry-run
#   bash scripts/hpc/push_data.sh --target all --all-datasets
#   bash scripts/hpc/push_data.sh --target rosa --dataset ami --dataset sanity_ami
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel)"

if [[ -f "${LOCAL_ROOT}/scripts/hpc/rosa_config.env" ]]; then
  # shellcheck source=hpc/rosa_config.env
  source "${LOCAL_ROOT}/scripts/hpc/rosa_config.env"
fi

declare -A TARGET_SSH=(
  ["rosa"]="${ROSA_SSH_HOST:-rosa}"
  ["nefarian"]="nefarian"
  ["onyxia"]="onyxia"
)

declare -A TARGET_REPO=(
  ["rosa"]="${ROSA_REPO_DIR:-/dss/work/rofo6708/MuSE-Toolbox}"
  ["nefarian"]="/data3/Henri/MuSE-Toolbox"
  ["onyxia"]="/data3/Henri/MuSE-Toolbox"
)

TARGETS=()
DATASETS=()
ALL_DATASETS="false"
DRY_RUN="false"
BWLIMIT=""

usage() {
  cat <<EOF
Usage: $(basename "$0") --target <name> [OPTIONS]

Resumable rsync push of precomputed datasets from ysera to remote servers.

Options:
  --target <name>    Destination server (repeatable, required):
                       rosa | nefarian | onyxia | lab (nefarian+onyxia) | all
  --dataset <id>     Dataset folder under data/datasets/ to push (repeatable).
                     Defaults to: ami.
  --all-datasets     Push every directory currently in data/datasets/.
  --dry-run          Preview rsync transfers without copying bytes.
  --bwlimit <KBPS>   Optional rsync bandwidth cap in KB/s.
  -h, --help         Show this help message.
EOF
}

add_target() {
  local t="$1"
  case "${t}" in
    rosa|nefarian|onyxia)
      TARGETS+=("${t}")
      ;;
    lab)
      TARGETS+=("nefarian" "onyxia")
      ;;
    all)
      TARGETS+=("rosa" "nefarian" "onyxia")
      ;;
    *)
      echo "ERROR: Unknown target '${t}' (expected: rosa, nefarian, onyxia, lab, all)" >&2
      exit 1
      ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target|-t)
      add_target "$2"
      shift 2
      ;;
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

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
  echo "ERROR: At least one --target is required." >&2
  echo "" >&2
  usage >&2
  exit 1
fi

# Deduplicate targets while preserving order
UNIQUE_TARGETS=()
declare -A SEEN_TARGETS=()
for t in "${TARGETS[@]}"; do
  if [[ -z "${SEEN_TARGETS[$t]:-}" ]]; then
    UNIQUE_TARGETS+=("$t")
    SEEN_TARGETS["$t"]=1
  fi
done

if [[ "${ALL_DATASETS}" == "true" ]]; then
  for d in "${LOCAL_ROOT}/data/datasets"/*; do
    [[ -d "${d}" ]] && DATASETS+=("$(basename "${d}")")
  done
elif [[ "${#DATASETS[@]}" -eq 0 ]]; then
  DATASETS=("ami")
fi

# Validate all local datasets before starting transfers
for ds in "${DATASETS[@]}"; do
  if [[ ! -d "${LOCAL_ROOT}/data/datasets/${ds}" ]]; then
    echo "ERROR: Local precomputed dataset directory not found: ${LOCAL_ROOT}/data/datasets/${ds}" >&2
    exit 1
  fi
done

RSYNC_OPTS=(-avh --partial --info=progress2)
[[ "${DRY_RUN}" == "true" ]] && RSYNC_OPTS+=(--dry-run)
[[ -n "${BWLIMIT}" ]] && RSYNC_OPTS+=(--bwlimit="${BWLIMIT}")

echo "=== Pushing Precomputed Datasets ==="
echo "  Local root:  ${LOCAL_ROOT}/data/datasets"
echo "  Targets:     ${UNIQUE_TARGETS[*]}"
echo "  Datasets:    ${DATASETS[*]}"
echo "  Dry run:     ${DRY_RUN}"
echo ""

FAILED=()

for target in "${UNIQUE_TARGETS[@]}"; do
  ssh_host="${TARGET_SSH[$target]}"
  repo_dir="${TARGET_REPO[$target]}"
  target_ok="true"

  echo "============================================================"
  echo "Target: ${target} (${ssh_host}:${repo_dir}/data/datasets)"
  echo "============================================================"

  for ds in "${DATASETS[@]}"; do
    src_dir="${LOCAL_ROOT}/data/datasets/${ds}"
    remote_dir="${repo_dir}/data/datasets/${ds}"

    echo "--- [${target}] Syncing '${ds}' ---"
    if [[ "${DRY_RUN}" == "false" ]]; then
      if ! ssh -o ConnectTimeout=10 "${ssh_host}" "mkdir -p '${remote_dir}'"; then
        echo "ERROR: Could not create remote directory on ${target}" >&2
        target_ok="false"
        break
      fi
    fi

    if ! rsync "${RSYNC_OPTS[@]}" "${src_dir}/" "${ssh_host}:${remote_dir}/"; then
      echo "ERROR: rsync failed for '${ds}' on ${target}" >&2
      target_ok="false"
      break
    fi
  done

  if [[ "${target_ok}" == "false" ]]; then
    FAILED+=("${target}")
  fi
  echo ""
done

if [[ "${#FAILED[@]}" -eq 0 ]]; then
  echo "Dataset transfer finished cleanly for: ${UNIQUE_TARGETS[*]}."
else
  echo "Dataset transfer failed on: ${FAILED[*]}" >&2
  exit 1
fi