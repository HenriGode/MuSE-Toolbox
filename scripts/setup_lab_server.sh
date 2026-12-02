#!/usr/bin/env bash
# ==============================================================================
# One-Time / Idempotent Lab Server Environment & Repository Setup Script
# ==============================================================================
# Bootstraps MuSE-Toolbox on non-Slurm GPU servers (e.g., nefarian, onyxia).
# Places the repo, datasets, outputs, and caches in /data2/Henri, while
# installing `j3` as a standard named Conda environment.
#
# Usage:
#   1. From ysera (even before cloning on the target server):
#        ssh nefarian 'bash -s' < scripts/hpc/setup_lab_env.sh
#        ssh onyxia   'bash -s' < scripts/hpc/setup_lab_env.sh
#   2. Directly on nefarian / onyxia:
#        bash scripts/hpc/setup_lab_env.sh
#   3. Override defaults if needed:
#        ssh onyxia 'DATA_DIR=/data/Henri bash -s' < scripts/hpc/setup_lab_env.sh
# ==============================================================================

set -euo pipefail

DATA_DIR="${DATA_DIR:-/data2/Henri}"
REPO_DIR="${REPO_DIR:-${DATA_DIR}/MuSE-Toolbox}"
CACHE_DIR="${CACHE_DIR:-${DATA_DIR}/.cache}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-j3}"
GIT_URL="${GIT_URL:-https://github.com/HenriGode/MuSE-Toolbox.git}"
BRANCH="${BRANCH:-main}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,18p' "${BASH_SOURCE[0]:-$0}"
  exit 0
fi

echo "=== Lab Server Bootstrap ==="
echo "  Host:        $(hostname)"
echo "  User:        ${USER}"
echo "  HOME:        ${HOME}"
echo "  Data Dir:    ${DATA_DIR}"
echo "  Repo Dir:    ${REPO_DIR}"
echo "  Conda Env:   ${CONDA_ENV_NAME}"
echo "  Cache Dir:   ${CACHE_DIR}"
echo ""

# Create persistent storage & caches on /data2
mkdir -p \
  "${DATA_DIR}" \
  "${CACHE_DIR}/conda_pkgs" \
  "${CACHE_DIR}/pip" \
  "${CACHE_DIR}/torch" \
  "${CACHE_DIR}/wandb"

export CONDA_PKGS_DIRS="${CACHE_DIR}/conda_pkgs"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export TORCH_HOME="${CACHE_DIR}/torch"
export WANDB_CACHE_DIR="${CACHE_DIR}/wandb"

# [1/4] Clone or fast-forward update MuSE-Toolbox
if [[ -d "${REPO_DIR}/.git" ]]; then
  echo "[1/4] Updating existing MuSE-Toolbox clone in ${REPO_DIR}..."
  git -C "${REPO_DIR}" fetch origin
  git -C "${REPO_DIR}" checkout "${BRANCH}"
  git -C "${REPO_DIR}" pull --ff-only origin "${BRANCH}"
else
  echo "[1/4] Cloning MuSE-Toolbox (${BRANCH}) into ${REPO_DIR}..."
  git clone --branch "${BRANCH}" "${GIT_URL}" "${REPO_DIR}"
fi

mkdir -p "${REPO_DIR}/data/datasets" "${REPO_DIR}/outputs"

if [[ ! -e "${HOME}/MuSE-Toolbox" ]]; then
  ln -s "${REPO_DIR}" "${HOME}/MuSE-Toolbox"
  echo "Created convenience symlink: ${HOME}/MuSE-Toolbox -> ${REPO_DIR}"
fi

# [2/4] Locate and initialize Conda (needed for non-interactive SSH shells)
echo "[2/4] Initializing Conda..."
CONDA_SH=""
for candidate in \
  "${HOME}/miniforge3/etc/profile.d/conda.sh" \
  "${HOME}/mambaforge/etc/profile.d/conda.sh" \
  "${HOME}/miniconda3/etc/profile.d/conda.sh" \
  "${HOME}/anaconda3/etc/profile.d/conda.sh" \
  "/opt/conda/etc/profile.d/conda.sh" \
  "/opt/miniconda3/etc/profile.d/conda.sh" \
  "/opt/anaconda3/etc/profile.d/conda.sh"; do
  if [[ -f "${candidate}" ]]; then
    CONDA_SH="${candidate}"
    break
  fi
done

if [[ -n "${CONDA_SH}" ]]; then
  # shellcheck source=/dev/null
  source "${CONDA_SH}"
elif ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: Conda not found in PATH or standard directories." >&2
  echo "       Install Miniforge/Miniconda on $(hostname) first, then re-run." >&2
  exit 1
fi

# [3/4] Create or reuse standard named Conda environment
if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV_NAME}"; then
  echo "[3/4] Creating Conda env '${CONDA_ENV_NAME}'..."
  conda create -y -n "${CONDA_ENV_NAME}" -c conda-forge python=3.12 ffmpeg libsndfile
else
  echo "[3/4] Existing Conda env '${CONDA_ENV_NAME}' found; updating Python packages..."
fi

ENV_PREFIX="$(conda run -n "${CONDA_ENV_NAME}" python -c 'import sys; print(sys.prefix)')"
PYTHON_BIN="${ENV_PREFIX}/bin/python"

# [4/4] Install requirements and muse_toolbox (editable)
echo "[4/4] Installing requirements_hpc.txt and muse_toolbox (editable)..."
"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install -r "${REPO_DIR}/requirements_hpc.txt"
"${PYTHON_BIN}" -m pip install --no-deps -e "${REPO_DIR}"

echo ""
echo "=== Verifying Imports & GPUs ==="
"${PYTHON_BIN}" -c "
import torch, torchaudio, lightning, hydra, wandb, muse_toolbox
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('torch:', torch.__version__, '| cuda build:', torch.version.cuda, '| cuda available:', torch.cuda.is_available())
print('GPUs:', gpus)
print('lightning:', lightning.__version__, '| wandb:', wandb.__version__, '| muse_toolbox OK')
"

if [[ ! -f "${HOME}/.netrc" ]] || ! grep -q "api.wandb.ai" "${HOME}/.netrc" 2>/dev/null; then
  echo ""
  echo "NOTE: WandB API key not found in ${HOME}/.netrc."
  echo "      Either copy it from ysera (scp ~/.netrc $(hostname):~/.netrc) or run:"
  echo "        ${ENV_PREFIX}/bin/wandb login"
fi

echo ""
echo "$(hostname) setup complete."