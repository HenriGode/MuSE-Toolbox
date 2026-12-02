#!/usr/bin/env bash
# ==============================================================================
# One-Time / Idempotent ROSA Environment & Repository Setup Script
# ==============================================================================
# Bootstraps MuSE-Toolbox on UOL ROSA inside $WORK (/dss/work/$USER) so heavy
# Conda packages, caches, datasets, and outputs never fill $HOME quotas.
#
# Can be executed either:
#   1. From ysera (even before cloning on ROSA):
#        ssh rosa 'bash -s' < scripts/hpc/setup_rosa_env.sh
#   2. Directly on the ROSA login node (hpcl001/hpcl002):
#        bash scripts/hpc/setup_rosa_env.sh
# ==============================================================================

set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]:-}"
if [[ -n "${SCRIPT_PATH}" && -f "$(dirname "${SCRIPT_PATH}")/rosa_config.env" ]]; then
  # shellcheck source=rosa_config.env
  source "$(dirname "${SCRIPT_PATH}")/rosa_config.env"
fi

ROSA_USER="${ROSA_USER:-${USER:-rofo6708}}"
ROSA_WORK_DIR="${ROSA_WORK_DIR:-${WORK:-/dss/work/${ROSA_USER}}}"
ROSA_REPO_DIR="${ROSA_REPO_DIR:-${ROSA_WORK_DIR}/MuSE-Toolbox}"
ROSA_CONDA_ENV_PREFIX="${ROSA_CONDA_ENV_PREFIX:-${ROSA_WORK_DIR}/conda_envs/j3}"
ROSA_CACHE_DIR="${ROSA_CACHE_DIR:-${ROSA_WORK_DIR}/.cache}"
ROSA_CONDA_MODULE="${ROSA_CONDA_MODULE:-Anaconda3/2023.09-0}"
ROSA_GIT_URL="${ROSA_GIT_URL:-https://github.com/HenriGode/MuSE-Toolbox.git}"
BRANCH="${BRANCH:-main}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,14p' "${SCRIPT_PATH:-$0}"
  exit 0
fi

echo "=== ROSA Bootstrap ==="
echo "  Host:        $(hostname)"
echo "  User:        ${ROSA_USER} (groups: $(id -Gn))"
echo "  HOME:        ${HOME}"
echo "  WORK:        ${ROSA_WORK_DIR}"
echo "  Repo Dir:    ${ROSA_REPO_DIR}"
echo "  Conda Env:   ${ROSA_CONDA_ENV_PREFIX}"
echo "  Cache Dir:   ${ROSA_CACHE_DIR}"
echo ""

# Create persistent storage & caches on $WORK
mkdir -p \
  "${ROSA_WORK_DIR}/conda_envs" \
  "${ROSA_CACHE_DIR}/conda_pkgs" \
  "${ROSA_CACHE_DIR}/pip" \
  "${ROSA_CACHE_DIR}/torch" \
  "${ROSA_CACHE_DIR}/wandb"

export CONDA_PKGS_DIRS="${ROSA_CACHE_DIR}/conda_pkgs"
export PIP_CACHE_DIR="${ROSA_CACHE_DIR}/pip"
export TORCH_HOME="${ROSA_CACHE_DIR}/torch"
export WANDB_CACHE_DIR="${ROSA_CACHE_DIR}/wandb"

# Clone or fast-forward update MuSE-Toolbox on $WORK
if [[ -d "${ROSA_REPO_DIR}/.git" ]]; then
  echo "[1/4] Updating existing MuSE-Toolbox clone in ${ROSA_REPO_DIR}..."
  git -C "${ROSA_REPO_DIR}" fetch origin
  git -C "${ROSA_REPO_DIR}" checkout "${BRANCH}"
  git -C "${ROSA_REPO_DIR}" pull --ff-only origin "${BRANCH}"
else
  echo "[1/4] Cloning MuSE-Toolbox (${BRANCH}) into ${ROSA_REPO_DIR}..."
  git clone --branch "${BRANCH}" "${ROSA_GIT_URL}" "${ROSA_REPO_DIR}"
fi

mkdir -p "${ROSA_REPO_DIR}/data/datasets" "${ROSA_REPO_DIR}/outputs/slurm_logs"

if [[ ! -e "${HOME}/MuSE-Toolbox" ]]; then
  ln -s "${ROSA_REPO_DIR}" "${HOME}/MuSE-Toolbox"
  echo "Created convenience symlink: ${HOME}/MuSE-Toolbox -> ${ROSA_REPO_DIR}"
fi

# Load module system if non-interactive shell does not define `module`
if ! type module >/dev/null 2>&1; then
  [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
  [[ -f /etc/profile.d/lmod.sh ]] && source /etc/profile.d/lmod.sh
fi

if type module >/dev/null 2>&1; then
  echo "[2/4] Loading module ${ROSA_CONDA_MODULE}..."
  module load "${ROSA_CONDA_MODULE}"
else
  echo "WARNING: Environment module command unavailable; expecting conda in PATH." >&2
fi

if [[ ! -x "${ROSA_CONDA_ENV_PREFIX}/bin/python" ]]; then
  echo "[3/4] Creating Conda env at ${ROSA_CONDA_ENV_PREFIX}..."
  conda create -y -p "${ROSA_CONDA_ENV_PREFIX}" -c conda-forge python=3.12 ffmpeg libsndfile
else
  echo "[3/4] Existing Conda env found at ${ROSA_CONDA_ENV_PREFIX}; updating Python packages..."
fi

PYTHON_BIN="${ROSA_CONDA_ENV_PREFIX}/bin/python"
echo "[4/4] Installing requirements_hpc.txt and muse_toolbox (editable)..."
"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install -r "${ROSA_REPO_DIR}/requirements_hpc.txt"
"${PYTHON_BIN}" -m pip install --no-deps -e "${ROSA_REPO_DIR}"

echo ""
echo "=== Verifying Imports ==="
"${PYTHON_BIN}" -c "import torch, torchaudio, lightning, hydra, wandb, muse_toolbox; print('torch:', torch.__version__, 'cuda build:', torch.version.cuda, 'lightning:', lightning.__version__, 'muse_toolbox OK')"

if [[ ! -f "${HOME}/.netrc" ]] || ! grep -q "api.wandb.ai" "${HOME}/.netrc" 2>/dev/null; then
  echo ""
  echo "NOTE: WandB API key not found in ${HOME}/.netrc."
  echo "      Run once on ROSA login node if you want online WandB logging:"
  echo "        ${ROSA_CONDA_ENV_PREFIX}/bin/wandb login"
fi

echo ""
echo "ROSA setup complete."
