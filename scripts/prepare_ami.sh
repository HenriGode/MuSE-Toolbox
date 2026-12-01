#!/usr/bin/env bash
# ==============================================================================
# Portable AMI Precomputation Script (Local / Tmux / Rosa SLURM)
# ==============================================================================
# Precomputes continuous AMI recordings, sample-level SAD arrays, metadata, and
# single_speaker_index_16000Hz_chunk<N>_hop<H>.npy into data/datasets/ami/ via AMIDataModule.
#
# Usage:
#   bash scripts/prepare_ami.sh                 # Foreground (all 4/8/10-ch arrays)
#   bash scripts/prepare_ami.sh --tmux          # Detached local tmux session
#   bash scripts/prepare_ami.sh --slurm         # Submit CPU-only SLURM job on Rosa
#   bash scripts/prepare_ami.sh --only-8ch      # Restrict precomputation to 8-ch circular arrays
#   bash scripts/prepare_ami.sh --reset         # Delete existing data/datasets/ami first
#   bash scripts/prepare_ami.sh --tmux -- dataset.sampling_frequency=16000
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-j3}"
TMUX_SESSION="${TMUX_SESSION:-ami_prep}"

# Rosa SLURM defaults (override via env vars if needed)
SLURM_PARTITION="${SLURM_PARTITION:-hfag.p}"
SLURM_CPUS="${SLURM_CPUS:-4}"
SLURM_MEM="${SLURM_MEM:-32G}"
SLURM_TIME="${SLURM_TIME:-12:00:00}"
MODULE_SETUP="${MODULE_SETUP:-module load Miniconda3/23.5.2-0}"

MODE="local"
ONLY_8CH="false"
RESET="false"
EXTRA_OVERRIDES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tmux)
      MODE="tmux"
      shift
      ;;
    --slurm)
      MODE="slurm"
      shift
      ;;
    --only-8ch)
      ONLY_8CH="true"
      shift
      ;;
    --reset)
      RESET="true"
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    --)
      shift
      EXTRA_OVERRIDES+=("$@")
      break
      ;;
    *)
      EXTRA_OVERRIDES+=("$1")
      shift
      ;;
  esac
done

resolve_python_cmd() {
  if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
    echo "\"${PYTHON_BIN}\""
  elif [[ -x "/home/henrig/.conda/envs/${CONDA_ENV}/bin/python" ]]; then
    echo "\"/home/henrig/.conda/envs/${CONDA_ENV}/bin/python\""
  elif command -v conda >/dev/null 2>&1; then
    echo "conda run --no-capture-output -n \"${CONDA_ENV}\" python"
  else
    echo "python"
  fi
}

# Build Hydra override list safely as Python string literals
OVERRIDES_PY="[\"dataset=ami\", \"dataset.only_8ch_circular=${ONLY_8CH}\", \"dataset.reset=${RESET}\""
if [[ ${#EXTRA_OVERRIDES[@]} -gt 0 ]]; then
  for ov in "${EXTRA_OVERRIDES[@]}"; do
    ov_escaped="${ov//\\/\\\\}"
    ov_escaped="${ov_escaped//\"/\\\"}"
    OVERRIDES_PY+=", \"${ov_escaped}\""
  done
fi
OVERRIDES_PY+="]"

if [[ ! -d "${PROJECT_ROOT}/data/databases/ami" ]]; then
  echo "ERROR: Raw AMI database not found at ${PROJECT_ROOT}/data/databases/ami" >&2
  exit 1
fi

run_prep() {
  local py_cmd
  py_cmd="$(resolve_python_cmd)"
  cd "${PROJECT_ROOT}"
  export PROJECT_ROOT="${PROJECT_ROOT}"
  eval "${py_cmd}" - <<PYEOF
import os
from pathlib import Path
import hydra
from hydra import compose, initialize_config_dir
from muse_toolbox.utils.format_utils import register_hydra_resolvers

os.environ["PROJECT_ROOT"] = "${PROJECT_ROOT}"
register_hydra_resolvers()

with initialize_config_dir(version_base=None, config_dir=str(Path("${PROJECT_ROOT}") / "configs")):
    cfg = compose(config_name="default", overrides=${OVERRIDES_PY})
    print(f"Preparing AMI dataset: id={cfg.dataset.id}, fs={cfg.dataset.sampling_frequency} Hz, only_8ch_circular={cfg.dataset.only_8ch_circular}, reset={cfg.dataset.reset}")
    dm = hydra.utils.instantiate(cfg.dataset)
    dm.prepare_data()
print("AMI precomputation completed successfully.")
PYEOF
}

case "${MODE}" in
  local)
    echo "Running AMI precomputation locally in foreground..."
    echo "  PROJECT_ROOT:     ${PROJECT_ROOT}"
    echo "  only_8ch_circular: ${ONLY_8CH}"
    echo "  reset:            ${RESET}"
    run_prep
    ;;

  tmux)
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
      echo "ERROR: tmux session '${TMUX_SESSION}' already exists. Attach ('tmux attach -t ${TMUX_SESSION}') or kill it first." >&2
      exit 1
    fi
    RE_ARGS=()
    [[ "${ONLY_8CH}" == "true" ]] && RE_ARGS+=("--only-8ch")
    [[ "${RESET}" == "true" ]] && RE_ARGS+=("--reset")
    if [[ ${#EXTRA_OVERRIDES[@]} -gt 0 ]]; then
      RE_ARGS+=("--" "${EXTRA_OVERRIDES[@]}")
    fi
    RE_ARGS_STR="${RE_ARGS[*]:-}"
    tmux new-session -d -s "${TMUX_SESSION}" "cd \"${PROJECT_ROOT}\" && bash scripts/prepare_ami.sh ${RE_ARGS_STR}; exec bash"
    echo "Started AMI precomputation in detached tmux session '${TMUX_SESSION}'."
    echo "  Attach: tmux attach -t ${TMUX_SESSION}"
    echo "  Detach: Ctrl+B, then D"
    ;;

  slurm)
    if ! command -v sbatch >/dev/null 2>&1; then
      echo "ERROR: 'sbatch' not found. Are you on the SLURM login node?" >&2
      exit 1
    fi
    mkdir -p "${PROJECT_ROOT}/outputs"
    RE_ARGS=()
    [[ "${ONLY_8CH}" == "true" ]] && RE_ARGS+=("--only-8ch")
    [[ "${RESET}" == "true" ]] && RE_ARGS+=("--reset")
    if [[ ${#EXTRA_OVERRIDES[@]} -gt 0 ]]; then
      RE_ARGS+=("--" "${EXTRA_OVERRIDES[@]}")
    fi
    RE_ARGS_STR="${RE_ARGS[*]:-}"
    sbatch \
      --job-name="AMI_Prep" \
      --partition="${SLURM_PARTITION}" \
      --cpus-per-task="${SLURM_CPUS}" \
      --mem="${SLURM_MEM}" \
      --time="${SLURM_TIME}" \
      --output="${PROJECT_ROOT}/outputs/ami_prep_%j.log" \
      --wrap="cd \"${PROJECT_ROOT}\" && ${MODULE_SETUP} && conda run --no-capture-output -n \"${CONDA_ENV}\" bash scripts/prepare_ami.sh ${RE_ARGS_STR}"
    echo "Submitted SLURM job 'AMI_Prep' to partition '${SLURM_PARTITION}'."
    echo "  Check queue: squeue -u \$USER"
    echo "  Logs:        ${PROJECT_ROOT}/outputs/ami_prep_<jobid>.log"
    ;;
esac
