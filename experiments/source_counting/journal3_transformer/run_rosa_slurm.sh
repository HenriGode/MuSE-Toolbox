#!/usr/bin/env bash
# DEPRECATED: Use 'bash scripts/launch.sh rosa experiments/source_counting/journal3_transformer/cornells_baselines/<run>.yaml' instead.
# ==============================================================================
# Native Slurm Launcher on ROSA — Journal 3 Transformer Experiments
# ==============================================================================
# Submits Hydra jobs cleanly via Slurm job arrays (`sbatch --array=...`), with
# NO persistent login-node tmux or submitit processes. Defaults to submitting
# the two non-causal Cornell fusion baselines with `mode="furthest", num_pairs=4`
# (`ami_8ch_logmel+csipd_fur4_transformer_{early,film}_noncausal`).
#
# Usage on ROSA (after `git pull` & precomputed dataset sync):
#   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh
#   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --partition hfag.p
#   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --smoke
#
# Remote one-step launch directly from ysera (pulls latest Git SHA on ROSA & submits):
#   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --remote
#   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --remote --dry-run
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../../scripts/hpc/rosa_config.env
source "${REPO_ROOT}/scripts/hpc/rosa_config.env"

PRESET="furthest4"
MANIFEST_ARG=""
PARTITION="${ROSA_DEFAULT_PARTITION}"
TIME_LIMIT=""
CPUS=""
MEM=""
GRES="gpu:1"
ARRAY_PARALLELISM=""
NUM_WORKERS="4"
EXP_NAME="J3_cornell_ami_baselines"
WANDB_POLICY="auto"
SMOKE="false"
REMOTE="false"
DRY_RUN="false"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Native Slurm launcher for Journal 3 Transformer runs on ROSA.

Options:
  --preset <name>          Built-in task preset (default: furthest4):
                             furthest4        : Early + Late FiLM with mode=furthest, num_pairs=4 (2 jobs)
                             all28            : LogMel + Early + Late FiLM with all 28 pairs (3 jobs)
                             causal_furthest4 : Causal 7s/2s Early + Late FiLM with num_pairs=4 (2 jobs)
  --manifest <path>        Custom manifest file (relative to repo root or absolute). Overrides --preset.
  --partition <name>       Slurm partition(s), e.g. all_gpu.p, hfag.p, or hfag.p,all_gpu.p (default: ${ROSA_DEFAULT_PARTITION}).
  --time <HH:MM:SS>        Slurm wall-time override (auto: 24:00:00 if all_gpu.p is in --partition, else 72:00:00).
  --cpus <int>             CPUs per task (auto: 16 for all_gpu.p, 12 for hfag.p).
  --mem <size>             Memory per task (auto: 64G for all_gpu.p, 128G for hfag.p).
  --gres <spec>            GPU GRES spec (default: gpu:1).
  --array-parallelism <n>  Optional Slurm max concurrent array tasks (%n).
  --num-workers <int>      DataLoader worker processes per job (default: 4).
  --exp <name>             Experiment / WandB project name (default: J3_cornell_ami_baselines).
  --wandb <policy>         WandB mode: auto | online | offline (default: auto).
  --smoke                  2-epoch / 8-batch smoke test (~5 min, wall-time 00:30:00).
  --remote                 Run from ysera: git pull on ROSA via SSH and submit remotely.
  --dry-run                Print manifest and sbatch command without submitting.
  -h, --help               Show this help message.
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --manifest) MANIFEST_ARG="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --time) TIME_LIMIT="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --gres) GRES="$2"; shift 2 ;;
    --array-parallelism) ARRAY_PARALLELISM="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --exp) EXP_NAME="$2"; shift 2 ;;
    --wandb) WANDB_POLICY="$2"; shift 2 ;;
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

# If invoked from ysera with --remote, forward to ROSA via SSH
if [[ "${REMOTE}" == "true" ]]; then
  FORWARD_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do
    [[ "${a}" != "--remote" ]] && FORWARD_ARGS+=("$a")
  done
  REMOTE_CMD="cd '${ROSA_REPO_DIR}' && git pull --ff-only && bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh"
  for a in "${FORWARD_ARGS[@]}"; do
    REMOTE_CMD+=" $(printf '%q' "$a")"
  done
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[remote dry-run] ssh ${ROSA_SSH_HOST} $(printf '%q' "${REMOTE_CMD}")"
    exit 0
  fi
  echo "Forwarding launch to ${ROSA_SSH_HOST}..."
  exec ssh "${ROSA_SSH_HOST}" "${REMOTE_CMD}"
fi

# Partition-aware Slurm defaults
if [[ -z "${TIME_LIMIT}" ]]; then
  if [[ "${PARTITION}" == *"all_gpu.p"* ]]; then
    TIME_LIMIT="24:00:00"
  else
    TIME_LIMIT="72:00:00"
  fi
fi
if [[ -z "${CPUS}" ]]; then
  if [[ "${PARTITION}" == "hfag.p" ]]; then
    CPUS="12"
  else
    CPUS="16"
  fi
fi
if [[ -z "${MEM}" ]]; then
  if [[ "${PARTITION}" == "hfag.p" ]]; then
    MEM="128G"
  else
    MEM="64G"
  fi
fi

if [[ "${SMOKE}" == "true" ]]; then
  EXP_NAME="J3_rosa_smoke_test"
  TIME_LIMIT="00:30:00"
  CPUS="8"
  MEM="32G"
fi

# Build task lines (from custom manifest or built-in preset)
TASK_LINES=()
if [[ -n "${MANIFEST_ARG}" ]]; then
  if [[ ! -f "${MANIFEST_ARG}" ]]; then
    echo "ERROR: Manifest file not found: ${MANIFEST_ARG}" >&2
    exit 1
  fi
  mapfile -t TASK_LINES < <(grep -vE '^\s*(#|$)' "${MANIFEST_ARG}")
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

ARRAY_SPEC="0-$((NUM_TASKS - 1))"
[[ -n "${ARRAY_PARALLELISM}" ]] && ARRAY_SPEC="${ARRAY_SPEC}%${ARRAY_PARALLELISM}"

RUN_TAG="$(date +%Y-%m-%d_%H-%M-%S)"
SLURM_LOG_DIR="${REPO_ROOT}/outputs/slurm_logs"
GENERATED_MANIFEST="${SLURM_LOG_DIR}/manifest_${PRESET}_${RUN_TAG}.txt"
SBATCH_SCRIPT="${REPO_ROOT}/scripts/hpc/rosa_job_array.sbatch"

SBATCH_ARGS=(
  --job-name="j3_${PRESET}"
  --account="${ROSA_ACCOUNT}"
  --partition="${PARTITION}"
  --nodes=1
  --ntasks=1
  --cpus-per-task="${CPUS}"
  --mem="${MEM}"
  --gres="${GRES}"
  --time="${TIME_LIMIT}"
  --array="${ARRAY_SPEC}"
  --output="${SLURM_LOG_DIR}/slurm-%A_%a.out"
  --error="${SLURM_LOG_DIR}/slurm-%A_%a.err"
  --export="ALL,MANIFEST_FILE=${GENERATED_MANIFEST},ROSA_REPO_DIR=${REPO_ROOT},ROSA_CONDA_ENV_PREFIX=${ROSA_CONDA_ENV_PREFIX},ROSA_CACHE_DIR=${ROSA_CACHE_DIR},ROSA_CONDA_MODULE=${ROSA_CONDA_MODULE},WANDB_MODE_POLICY=${WANDB_POLICY}"
)

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "=== DRY RUN (Not Submitted) ==="
  echo "Partition:    ${PARTITION} | Time: ${TIME_LIMIT} | CPUs: ${CPUS} | Mem: ${MEM} | GRES: ${GRES}"
  echo "Tasks (${NUM_TASKS}):"
  for idx in "${!TASK_LINES[@]}"; do
    echo "  [${idx}] ${TASK_LINES[$idx]}"
  done
  echo ""
  echo "Command:"
  echo "  sbatch ${SBATCH_ARGS[*]} ${SBATCH_SCRIPT}"
  exit 0
fi

# Pre-flight checks on ROSA before submitting
if ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: 'sbatch' not found. Run this script on ROSA (or pass --remote from ysera, or --dry-run)." >&2
  exit 1
fi
if [[ ! -x "${ROSA_CONDA_ENV_PREFIX}/bin/python" ]]; then
  echo "ERROR: Conda env Python not found at ${ROSA_CONDA_ENV_PREFIX}/bin/python. Run setup_rosa_env.sh first." >&2
  exit 1
fi
if [[ ! -d "${REPO_ROOT}/data/datasets/ami/train" ]]; then
  echo "ERROR: Precomputed AMI dataset not found at ${REPO_ROOT}/data/datasets/ami/train. Push it from ysera first." >&2
  exit 1
fi

mkdir -p "${SLURM_LOG_DIR}"
{
  echo "# Generated ${RUN_TAG} | preset=${PRESET} | partition=${PARTITION}"
  for line in "${TASK_LINES[@]}"; do
    echo "${line}"
  done
} > "${GENERATED_MANIFEST}"

echo "Submitting ${NUM_TASKS} tasks (${PRESET}) to ROSA partition '${PARTITION}'..."
echo "  Manifest: ${GENERATED_MANIFEST}"
JOB_OUT="$(sbatch "${SBATCH_ARGS[@]}" "${SBATCH_SCRIPT}")"
echo "  ${JOB_OUT}"
echo ""
echo "Monitor with:"
echo "  squeue -u ${USER}"
echo "  tail -f ${SLURM_LOG_DIR}/slurm-*.out"
