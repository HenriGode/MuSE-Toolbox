#!/usr/bin/env bash
# DEPRECATED: Use 'bash scripts/launch.sh nefarian experiments/source_counting/journal3_transformer/cornells_baselines/<run>.yaml' instead.
# ==============================================================================
# Direct GPU / tmux Launcher on Nefarian — Journal 3 Transformer Experiments
# ==============================================================================
# Runs Hydra jobs on a non-Slurm multi-GPU server (nefarian) inside a detached
# tmux session, distributing tasks round-robin across the selected GPUs.
#
# Usage on nefarian (after `git pull` & dataset sync):
#   bash experiments/source_counting/journal3_transformer/run_nefarian.sh --gpus 0,1
#   bash experiments/source_counting/journal3_transformer/run_nefarian.sh --gpus 1 --smoke
#
# Remote one-step launch directly from ysera (pulls latest Git SHA & launches tmux):
#   bash experiments/source_counting/journal3_transformer/run_nefarian.sh --remote --gpus 0,1
#   bash experiments/source_counting/journal3_transformer/run_nefarian.sh --remote --gpus 0 --dry-run
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel)"

# Target server defaults (override via env vars to reuse on onyxia if desired)
TARGET_HOST="${TARGET_HOST:-nefarian}"
TARGET_DATA_DIR="${TARGET_DATA_DIR:-/data3/Henri}"
TARGET_REPO_DIR="${TARGET_REPO_DIR:-${TARGET_DATA_DIR}/MuSE-Toolbox}"
TARGET_CACHE_DIR="${TARGET_CACHE_DIR:-${TARGET_DATA_DIR}/.cache}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-j3}"

# >>> Verify this matches the Python invocation in scripts/hpc/rosa_job_array.sbatch <<<
TRAIN_SCRIPT="${TRAIN_SCRIPT:-scripts/main.py}"

PRESET="furthest4"
MANIFEST_ARG=""
GPUS="0"
NUM_WORKERS="4"
EXP_NAME="J3_cornell_ami_baselines"
WANDB_POLICY="auto"
TMUX_SESSION=""
USE_TMUX="true"
SMOKE="false"
REMOTE="false"
DRY_RUN="false"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Direct GPU / tmux launcher for Journal 3 Transformer runs on ${TARGET_HOST}.

Options:
  --preset <name>          Built-in task preset (default: furthest4):
                             furthest4        : Early + Late FiLM with mode=furthest, num_pairs=4 (2 jobs)
                             all28            : LogMel + Early + Late FiLM with all 28 pairs (3 jobs)
                             causal_furthest4 : Causal 7s/2s Early + Late FiLM with num_pairs=4 (2 jobs)
  --manifest <path>        Custom manifest file (relative to repo root or absolute). Overrides --preset.
  --gpus <id[,id...]>      Comma-separated GPU indices to use, e.g. 0 or 0,1 (default: 0).
                           Check free GPUs first with: ssh ${TARGET_HOST} nvidia-smi
  --num-workers <int>      DataLoader worker processes per job (default: 4).
  --exp <name>             Experiment / WandB project name (default: J3_cornell_ami_baselines).
  --wandb <policy>         WandB mode: auto | online | offline (default: auto).
  --conda-env <name>       Conda environment name (default: ${CONDA_ENV_NAME}).
  --train-script <path>    Training script relative to repo root (default: ${TRAIN_SCRIPT}).
  --tmux-session <name>    Custom tmux session name (default: j3_<preset>_<timestamp>).
  --no-tmux                Run directly in the current shell instead of spawning a detached tmux session.
  --smoke                  2-epoch / 8-batch smoke test (~5 min).
  --remote                 Run from ysera: git pull on ${TARGET_HOST} via SSH and launch remotely.
  --dry-run                Print manifest and GPU assignment without running.
  -h, --help               Show this help message.
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --manifest) MANIFEST_ARG="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --exp) EXP_NAME="$2"; shift 2 ;;
    --wandb) WANDB_POLICY="$2"; shift 2 ;;
    --conda-env) CONDA_ENV_NAME="$2"; shift 2 ;;
    --train-script) TRAIN_SCRIPT="$2"; shift 2 ;;
    --tmux-session) TMUX_SESSION="$2"; shift 2 ;;
    --no-tmux) USE_TMUX="false"; shift ;;
    --smoke) SMOKE="true"; shift ;;
    --remote) REMOTE="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

# If invoked from ysera with --remote, forward to nefarian via SSH
if [[ "${REMOTE}" == "true" ]]; then
  FORWARD_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do
    [[ "${a}" != "--remote" ]] && FORWARD_ARGS+=("$a")
  done
  REMOTE_CMD="cd '${TARGET_REPO_DIR}' && git pull --ff-only && bash experiments/source_counting/journal3_transformer/run_nefarian.sh"
  for a in "${FORWARD_ARGS[@]}"; do
    REMOTE_CMD+=" $(printf '%q' "$a")"
  done
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[remote dry-run] ssh ${TARGET_HOST} $(printf '%q' "${REMOTE_CMD}")"
    exit 0
  fi
  echo "Forwarding launch to ${TARGET_HOST}..."
  exec ssh "${TARGET_HOST}" "${REMOTE_CMD}"
fi

if [[ "${SMOKE}" == "true" ]]; then
  EXP_NAME="J3_${TARGET_HOST}_smoke_test"
fi

# Build task lines (from custom manifest or built-in preset)
TASK_LINES=()
if [[ -n "${MANIFEST_ARG}" ]]; then
  MANIFEST_PATH="${MANIFEST_ARG}"
  [[ "${MANIFEST_PATH}" != /* ]] && MANIFEST_PATH="${REPO_ROOT}/${MANIFEST_PATH}"
  if [[ ! -f "${MANIFEST_PATH}" ]]; then
    echo "ERROR: Manifest file not found: ${MANIFEST_PATH}" >&2
    exit 1
  fi
  mapfile -t TASK_LINES < <(grep -vE '^\s*(#|$)' "${MANIFEST_PATH}")
else
  COMMON_AMI="experiment_name=${EXP_NAME} logger.project=${EXP_NAME} dataset=ami dataset.only_8ch_circular=true dataset.num_workers=${NUM_WORKERS}"
  case "${PRESET}" in
    furthest4)
      TASK_LINES=(
        "${COMMON_AMI} model=osc_fusion model.source_count_estimator.fusion_mode=early model.source_count_estimator.causal=false model.cond_feature_extractor.mode=furthest model.cond_feature_extractor.num_pairs=4"
        "${COMMON_AMI} model=osc_fusion model.source_count_estimator.fusion_mode=film model.source_count_estimator.causal=false model.cond_feature_extractor.mode=furthest model.cond_feature_extractor.num_pairs=4"
      )
      ;;
    all28)
      TASK_LINES=(
        "${COMMON_AMI} model=osc model.source_count_estimator.causal=false"
        "${COMMON_AMI} model=osc_fusion model.source_count_estimator.fusion_mode=early model.source_count_estimator.causal=false model.cond_feature_extractor.mode=all"
        "${COMMON_AMI} model=osc_fusion model.source_count_estimator.fusion_mode=film model.source_count_estimator.causal=false model.cond_feature_extractor.mode=all"
      )
      ;;
    causal_furthest4)
      COMMON_CAUSAL="${COMMON_AMI} dataset.chunk_length_s=7.0 dataset.min_context_s=2.0 dataset.eval_chunk_length_s=7.0 dataset.eval_min_context_s=2.0"
      TASK_LINES=(
        "${COMMON_CAUSAL} model=osc_fusion model.source_count_estimator.fusion_mode=early model.source_count_estimator.causal=true model.cond_feature_extractor.mode=furthest model.cond_feature_extractor.num_pairs=4"
        "${COMMON_CAUSAL} model=osc_fusion model.source_count_estimator.fusion_mode=film model.source_count_estimator.causal=true model.cond_feature_extractor.mode=furthest model.cond_feature_extractor.num_pairs=4"
      )
      ;;
    *)
      echo "ERROR: Unknown preset '${PRESET}' (expected furthest4, all28, or causal_furthest4)." >&2
      exit 1
      ;;
  esac
fi

NUM_TASKS="${#TASK_LINES[@]}"
if [[ "${NUM_TASKS}" -lt 1 ]]; then
  echo "ERROR: Manifest contains zero tasks." >&2
  exit 1
fi

if [[ "${SMOKE}" == "true" ]]; then
  SMOKE_SUFFIX="++trainer.max_epochs=2 ++trainer.limit_train_batches=8 ++trainer.limit_val_batches=4 ++trainer.limit_test_batches=32"
  for idx in "${!TASK_LINES[@]}"; do
    TASK_LINES[$idx]="${TASK_LINES[$idx]} ${SMOKE_SUFFIX}"
  done
fi

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_GPUS="${#GPU_LIST[@]}"
if [[ "${NUM_GPUS}" -lt 1 ]]; then
  echo "ERROR: --gpus must specify at least one GPU index." >&2
  exit 1
fi

RUN_TAG="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="${REPO_ROOT}/outputs/${TARGET_HOST}_logs"
GENERATED_MANIFEST="${LOG_DIR}/manifest_${PRESET}_${RUN_TAG}.txt"
RUNNER_SCRIPT="${LOG_DIR}/runner_${PRESET}_${RUN_TAG}.sh"
TMUX_SESSION="${TMUX_SESSION:-j3_${PRESET}_${RUN_TAG}}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "=== DRY RUN (Not Launched) ==="
  echo "Host:         $(hostname) | GPUs: ${GPUS} | Conda Env: ${CONDA_ENV_NAME} | WandB: ${WANDB_POLICY}"
  echo "Train script: ${TRAIN_SCRIPT} | tmux: ${USE_TMUX} (session: ${TMUX_SESSION})"
  echo "Tasks (${NUM_TASKS}):"
  for idx in "${!TASK_LINES[@]}"; do
    assigned_gpu="${GPU_LIST[$((idx % NUM_GPUS))]}"
    echo "  [${idx} -> GPU ${assigned_gpu}] ${TASK_LINES[$idx]}"
  done
  exit 0
fi

# Locate Conda & resolve Python binary (works in non-interactive SSH shells)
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
[[ -n "${CONDA_SH}" ]] && source "${CONDA_SH}"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' not found. Run setup_lab_env.sh on ${TARGET_HOST} first." >&2
  exit 1
fi

ENV_PREFIX="$(conda run -n "${CONDA_ENV_NAME}" python -c 'import sys; print(sys.prefix)')"
PYTHON_BIN="${ENV_PREFIX}/bin/python"

# Pre-flight checks
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python not found in Conda env '${CONDA_ENV_NAME}' (${PYTHON_BIN})." >&2
  exit 1
fi
if [[ ! -f "${REPO_ROOT}/${TRAIN_SCRIPT}" ]]; then
  echo "ERROR: Training script not found: ${REPO_ROOT}/${TRAIN_SCRIPT}" >&2
  echo "       Pass --train-script <path> or update TRAIN_SCRIPT in $(basename "$0")." >&2
  exit 1
fi
if [[ ! -d "${REPO_ROOT}/data/datasets/ami/train" ]]; then
  echo "ERROR: Precomputed AMI dataset not found at ${REPO_ROOT}/data/datasets/ami/train. Push it from ysera first." >&2
  exit 1
fi
if [[ "${USE_TMUX}" == "true" ]] && ! command -v tmux >/dev/null 2>&1; then
  echo "ERROR: 'tmux' not found on $(hostname). Install tmux or pass --no-tmux." >&2
  exit 1
fi

# Resolve WANDB_MODE
case "${WANDB_POLICY}" in
  online|offline) WANDB_MODE_RESOLVED="${WANDB_POLICY}" ;;
  auto)
    if [[ -n "${WANDB_API_KEY:-}" ]] || grep -q "api.wandb.ai" "${HOME}/.netrc" 2>/dev/null; then
      WANDB_MODE_RESOLVED="online"
    else
      WANDB_MODE_RESOLVED="offline"
    fi
    ;;
  *)
    echo "ERROR: Unknown --wandb policy '${WANDB_POLICY}' (expected: auto, online, offline)." >&2
    exit 1
    ;;
esac

mkdir -p "${LOG_DIR}" "${TARGET_CACHE_DIR}/torch" "${TARGET_CACHE_DIR}/wandb"

# Write manifest
{
  echo "# Generated ${RUN_TAG} | host=$(hostname) | preset=${PRESET} | gpus=${GPUS}"
  for line in "${TASK_LINES[@]}"; do
    echo "${line}"
  done
} > "${GENERATED_MANIFEST}"

# Generate self-contained worker runner script
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
cat > "${RUNNER_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -uo pipefail

cd '${REPO_ROOT}'
export PROJECT_ROOT='${REPO_ROOT}'
export DISPLAY=""
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_HOME='${TARGET_CACHE_DIR}/torch'
export WANDB_CACHE_DIR='${TARGET_CACHE_DIR}/wandb'
export WANDB_DIR='${REPO_ROOT}/outputs'
export MPLCONFIGDIR="/tmp/mpl_\$\$"
export WANDB_MODE='${WANDB_MODE_RESOLVED}'
export HYDRA_FULL_ERROR=1
mkdir -p "\${MPLCONFIGDIR}"

# Raise soft open-file limit to hard limit (avoids EMFILE on large mmap datasets)
HARD_NOFILE="\$(ulimit -Hn 2>/dev/null || echo '')"
if [[ -n "\${HARD_NOFILE}" && "\${HARD_NOFILE}" != "unlimited" ]]; then
  ulimit -n "\${HARD_NOFILE}" 2>/dev/null || true
elif [[ "\${HARD_NOFILE}" == "unlimited" ]]; then
  ulimit -n 65536 2>/dev/null || true
fi

PYTHON_BIN='${PYTHON_BIN}'
TRAIN_SCRIPT='${TRAIN_SCRIPT}'
LOG_DIR='${LOG_DIR}'
RUN_TAG='${RUN_TAG}'

mapfile -t TASKS < <(grep -vE '^\s*(#|$)' '${GENERATED_MANIFEST}')
GPU_LIST=(${GPU_LIST[*]})
NUM_GPUS=\${#GPU_LIST[@]}

echo "=============================================================================="
echo "Host:        \$(hostname)"
echo "Git SHA:     ${GIT_SHA}"
echo "Python:      \${PYTHON_BIN}"
echo "WANDB_MODE:  \${WANDB_MODE}"
echo "GPUs:        \${GPU_LIST[*]}"
echo "Manifest:    ${GENERATED_MANIFEST}"
echo "=============================================================================="

run_gpu_worker() {
  local worker_idx="\$1"
  local gpu_id="\${GPU_LIST[\$worker_idx]}"
  local worker_rc=0

  for ((idx = worker_idx; idx < \${#TASKS[@]}; idx += NUM_GPUS)); do
    local overrides="\${TASKS[\$idx]}"
    local log_file="\${LOG_DIR}/run_\${RUN_TAG}_task\${idx}_gpu\${gpu_id}.log"

    echo "[\$(date +%H:%M:%S)] [GPU \${gpu_id}] Starting task \${idx} -> \${log_file}"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="\${gpu_id}" "\${PYTHON_BIN}" "\${TRAIN_SCRIPT}" \${overrides} trainer.devices=[0] >"\${log_file}" 2>&1
    local rc=\$?
    if [[ \${rc} -eq 0 ]]; then
      echo "[\$(date +%H:%M:%S)] [GPU \${gpu_id}] Task \${idx} FINISHED (exit 0)"
    else
      echo "[\$(date +%H:%M:%S)] [GPU \${gpu_id}] Task \${idx} FAILED (exit \${rc}) — see \${log_file}" >&2
      worker_rc=1
    fi
  done
  return \${worker_rc}
}

PIDS=()
for ((w = 0; w < NUM_GPUS; w++)); do
  if ((w < \${#TASKS[@]})); then
    run_gpu_worker "\${w}" &
    PIDS+=(\$!)
  fi
done

OVERALL_RC=0
for pid in "\${PIDS[@]}"; do
  wait "\${pid}" || OVERALL_RC=1
done

echo ""
echo "[\$(date +%H:%M:%S)] All workers finished (exit code: \${OVERALL_RC})."
exit \${OVERALL_RC}
EOF
chmod +x "${RUNNER_SCRIPT}"

if [[ "${USE_TMUX}" == "true" ]]; then
  tmux new-session -d -s "${TMUX_SESSION}" "bash '${RUNNER_SCRIPT}'; exec bash"
  echo "Launched ${NUM_TASKS} tasks (${PRESET}) on $(hostname) GPUs [${GPUS}] in tmux session '${TMUX_SESSION}'."
  echo "  Manifest: ${GENERATED_MANIFEST}"
  echo "  Logs:     ${LOG_DIR}/run_${RUN_TAG}_task*.log"
  echo ""
  echo "Monitor with:"
  echo "  ssh ${TARGET_HOST} -t 'tmux attach -t ${TMUX_SESSION}'"
  echo "  ssh ${TARGET_HOST} 'tail -f ${LOG_DIR}/run_${RUN_TAG}_task*.log'"
else
  exec bash "${RUNNER_SCRIPT}"
fi