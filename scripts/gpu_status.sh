#!/usr/bin/env bash
# ==============================================================================
# Multi-Machine GPU & Slurm Status Overview (ysera, nefarian, onyxia, rosa)
# ==============================================================================
# Usage:
#   bash scripts/gpu_status.sh                  # Check all 4 machines
#   bash scripts/gpu_status.sh nefarian onyxia  # Check selected machines only
# ==============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=machines.env
source "${SCRIPT_DIR}/machines.env"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,9p' "${BASH_SOURCE[0]}"
  exit 0
fi

LOCAL_PYTHON_BIN="$(resolve_python_bin "${YSERA_PYTHON_BIN:-}" "j3" || command -v python3)"
TARGETS=("$@")
if [[ "${#TARGETS[@]}" -eq 0 ]]; then
  TARGETS=("${ALL_MACHINES[@]}")
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

for target in "${TARGETS[@]}"; do
  load_machine_config "${target}" || continue
  echo "=============================================================================="
  echo "Machine: ${MACHINE_NAME} (${MACHINE_MODE})"
  echo "=============================================================================="

  if [[ "${MACHINE_MODE}" == "ssh_slurm" ]]; then
    if is_currently_on_machine "${MACHINE_NAME}"; then
      sinfo -p hfag.p,all_gpu.p -o "%P %N %G %m %c %T"
      echo ""
      squeue -u "${ROSA_USER:-${USER}}" -o "%.12i %.10P %.26j %.8T %.10M %.10l %.16R"
    else
      ssh -o BatchMode=yes -o ConnectTimeout=6 "${MACHINE_SSH_HOST}" \
        "sinfo -p hfag.p,all_gpu.p -o '%P %N %G %m %c %T' && echo '' && squeue -u '${ROSA_USER}' -o '%.12i %.10P %.26j %.8T %.10M %.10l %.16R'" 2>&1 \
        || echo "  WARN: Could not query ${MACHINE_NAME} via SSH."
    fi
    echo ""
    continue
  fi

  GPU_CSV="${TMP_DIR}/${target}_gpus.csv"
  APPS_CSV="${TMP_DIR}/${target}_apps.csv"
  TMUX_OUT=""

  if is_currently_on_machine "${MACHINE_NAME}"; then
    CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap --format=csv,noheader,nounits > "${GPU_CSV}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits > "${APPS_CSV}"
    TMUX_OUT="$(tmux ls 2>/dev/null || echo '  (no active tmux sessions)')"
  else
    if ! ssh -o BatchMode=yes -o ConnectTimeout=6 "${MACHINE_SSH_HOST}" \
      "CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap --format=csv,noheader,nounits" \
      > "${GPU_CSV}" 2>/dev/null; then
      echo "  WARN: Could not reach ${MACHINE_NAME} (${MACHINE_SSH_HOST}) via SSH."
      echo ""
      continue
    fi
    ssh -o BatchMode=yes -o ConnectTimeout=6 "${MACHINE_SSH_HOST}" \
      "CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits" \
      > "${APPS_CSV}" 2>/dev/null || true
    TMUX_OUT="$(ssh -o BatchMode=yes -o ConnectTimeout=6 "${MACHINE_SSH_HOST}" "tmux ls 2>/dev/null || echo '  (no active tmux sessions)'" 2>/dev/null || true)"
  fi

  "${LOCAL_PYTHON_BIN}" "${REPO_ROOT}/scripts/resolve_launch_plan.py" \
    --mode print-gpus \
    --gpu-csv "${GPU_CSV}" \
    --apps-csv "${APPS_CSV}" \
    --min-compute-cap "${MACHINE_MIN_COMPUTE_CAP}"
  echo ""
  echo "Active tmux sessions:"
  echo "${TMUX_OUT}" | sed 's/^/  /'
  echo ""
done
