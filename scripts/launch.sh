#!/usr/bin/env bash
# ==============================================================================
# Unified Multi-Machine Experiment Launcher for MuSE-Toolbox
# ==============================================================================
# Executes one or more machine-independent Hydra experiment YAMLs on ysera,
# nefarian, onyxia, or rosa with automatic VRAM-aware GPU selection, overflow
# queuing on compatible GPUs, remote Git safety checks, and Slurm dispatch.
#
# Usage:
#   bash scripts/launch.sh <machine> <yaml_or_dir...> [OPTIONS]
#
# Examples:
#   bash scripts/launch.sh ysera experiments/source_counting/journal3_transformer/cornells_baselines/05_*.yaml
#   bash scripts/launch.sh nefarian experiments/source_counting/journal3_transformer/cornells_baselines/04_*.yaml \
#     experiments/source_counting/journal3_transformer/cornells_baselines/05_*.yaml
#   bash scripts/launch.sh rosa experiments/source_counting/journal3_transformer/cornells_baselines/*.yaml --partition hfag.p
#   bash scripts/launch.sh onyxia experiments/.../01_*.yaml --dry-run
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=machines.env
source "${SCRIPT_DIR}/machines.env"

usage() {
  cat <<'EOF'
Usage: bash scripts/launch.sh <machine> <yaml_or_dir...> [OPTIONS]

Machines:
  ysera | nefarian | onyxia | rosa

Options:
  --gpus <id[,id...]>       Manual GPU index list (bypasses auto-selection).
  --prefer-fastest          Pick highest-VRAM free GPU instead of smallest fit.
  --no-queue                Fail instead of queuing overflow runs onto compatible GPUs.
  --ignore-vram             Bypass min_vram_gb checks (compute_cap check stays active).
  --num-workers <int>       Override machine default dataset.num_workers.
  --override <arg>          Extra Hydra override passed to every run (repeatable).
  --smoke                   2-epoch / small-batch smoke test overrides.
  --wandb <policy>          WandB mode: auto | online | offline (default: auto).
  --tmux-session <name>     Custom tmux session name.
  --no-tmux                 Run directly in foreground instead of detached tmux.
  --partition <name>        [rosa] Slurm partition(s), e.g. all_gpu.p or hfag.p.
  --exclude <nodelist>      [rosa] Slurm nodes to exclude (default: ROSA_EXCLUDE_NODES; 'none' to clear).
  --time <HH:MM:SS>          [rosa] Slurm wall-time limit override.
  --cpus <int>              [rosa] CPUs per array task override.
  --mem <size>              [rosa] Memory per array task override (e.g. 64G).
  --gres <spec>             [rosa] GPU GRES spec (default: gpu:1).
  --array-parallelism <n>   [rosa] Max concurrent array tasks (%n).
  --skip-git-sync           Skip Git clean/push checks and remote git pull.
  --dry-run                 Validate configs & print live GPU/Slurm plan without launching.
  -h, --help                Show this help message.
EOF
}

POSITIONAL=()
GPUS_ARG=""
PREFER_FASTEST="false"
NO_QUEUE="false"
IGNORE_VRAM="false"
NUM_WORKERS=""
EXTRA_OVERRIDES=()
SMOKE="false"
WANDB_POLICY="auto"
TMUX_SESSION=""
USE_TMUX="true"
PARTITION=""
EXCLUDE_NODES=""
TIME_LIMIT=""
CPUS=""
MEM=""
GRES="gpu:1"
ARRAY_PARALLELISM=""
SKIP_GIT_SYNC="false"
DRY_RUN="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS_ARG="$2"; shift 2 ;;
    --prefer-fastest) PREFER_FASTEST="true"; shift ;;
    --no-queue) NO_QUEUE="true"; shift ;;
    --ignore-vram) IGNORE_VRAM="true"; shift ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --override) EXTRA_OVERRIDES+=("$2"); shift 2 ;;
    --smoke) SMOKE="true"; shift ;;
    --wandb) WANDB_POLICY="$2"; shift 2 ;;
    --tmux-session) TMUX_SESSION="$2"; shift 2 ;;
    --no-tmux) USE_TMUX="false"; shift ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --exclude) EXCLUDE_NODES="$2"; shift 2 ;;
    --time) TIME_LIMIT="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --gres) GRES="$2"; shift 2 ;;
    --array-parallelism) ARRAY_PARALLELISM="$2"; shift 2 ;;
    --skip-git-sync) SKIP_GIT_SYNC="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; POSITIONAL+=("$@"); break ;;
    -*)
      echo "ERROR: Unknown option '$1'" >&2
      usage
      exit 1
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ "${#POSITIONAL[@]}" -lt 2 ]]; then
  echo "ERROR: Expected <machine> and at least one <yaml_or_dir>." >&2
  usage
  exit 1
fi

TARGET_MACHINE="${POSITIONAL[0]}"
RAW_INPUTS=("${POSITIONAL[@]:1}")

load_machine_config "${TARGET_MACHINE}"
NUM_WORKERS="${NUM_WORKERS:-${MACHINE_DEFAULT_WORKERS}}"
PARTITION="${PARTITION:-${ROSA_DEFAULT_PARTITION:-all_gpu.p}}"
if [[ -z "${EXCLUDE_NODES}" ]]; then
  EXCLUDE_NODES="${ROSA_EXCLUDE_NODES:-}"
elif [[ "${EXCLUDE_NODES}" == "none" ]]; then
  EXCLUDE_NODES=""
fi

LOCAL_PYTHON_BIN="$(resolve_python_bin "${MACHINE_PYTHON_HINT}" "${MACHINE_CONDA_ENV}" || true)"
if [[ -z "${LOCAL_PYTHON_BIN}" ]]; then
  # Fall back to ysera's or current PATH's python for local validation
  LOCAL_PYTHON_BIN="$(resolve_python_bin "${YSERA_PYTHON_BIN:-}" "${MACHINE_CONDA_ENV}" || command -v python3)"
fi

if [[ -z "${LOCAL_PYTHON_BIN}" || ! -x "${LOCAL_PYTHON_BIN}" ]]; then
  echo "ERROR: Could not locate a usable Python interpreter." >&2
  exit 1
fi

SMOKE_EXP_NAME="J3_${MACHINE_NAME}_smoke_test"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
VALIDATED_JSON="${TMP_DIR}/validated.json"

VALIDATE_CMD=(
  "${LOCAL_PYTHON_BIN}" "${REPO_ROOT}/scripts/resolve_launch_plan.py"
  --mode validate
  --project-root "${REPO_ROOT}"
  --smoke-exp "${SMOKE_EXP_NAME}"
  --output-json "${VALIDATED_JSON}"
  --inputs "${RAW_INPUTS[@]}"
)
[[ "${SMOKE}" == "true" ]] && VALIDATE_CMD+=(--smoke)
for ov in "${EXTRA_OVERRIDES[@]}"; do
  VALIDATE_CMD+=(--override "${ov}")
done

"${VALIDATE_CMD[@]}"

# Extract relative YAML paths and dataset checks via Python
mapfile -t REL_YAMLS < <("${LOCAL_PYTHON_BIN}" -c "import json; d=json.load(open('${VALIDATED_JSON}')); print('\n'.join(r['yaml_rel_path'] for r in d['runs']))")
mapfile -t DATASET_IDS < <("${LOCAL_PYTHON_BIN}" -c "import json; d=json.load(open('${VALIDATED_JSON}')); print('\n'.join(sorted({r['dataset_dir_name'] for r in d['runs']})))")

check_git_sync_clean() {
  local dirty_files
  local check_targets=("experiments/" "configs/default.yaml" "scripts/" "src/muse_toolbox/utils/launch_utils.py")
  dirty_files="$(git -C "${REPO_ROOT}" status --porcelain -- "${check_targets[@]}" 2>/dev/null || true)"
  local unpushed
  unpushed="$(git -C "${REPO_ROOT}" rev-list --count '@{u}..HEAD' 2>/dev/null || echo 0)"

  if [[ -n "${dirty_files}" || "${unpushed}" -gt 0 ]]; then
    if [[ "${DRY_RUN}" == "true" ]]; then
      echo "WARNING: Local repository has uncommitted or unpushed launcher/experiment changes:" >&2
      [[ -n "${dirty_files}" ]] && echo "${dirty_files}" | sed 's/^/  /' >&2
      [[ "${unpushed}" -gt 0 ]] && echo "  Unpushed commits ahead of upstream: ${unpushed}" >&2
      echo "  Commit and push before doing a real remote launch on ${MACHINE_NAME}." >&2
      echo ""
    else
      echo "ERROR: Refusing remote launch while local experiment/launcher files have uncommitted or unpushed changes:" >&2
      [[ -n "${dirty_files}" ]] && echo "${dirty_files}" | sed 's/^/  /' >&2
      [[ "${unpushed}" -gt 0 ]] && echo "  Unpushed commits ahead of upstream: ${unpushed}" >&2
      echo "  Fix: git add ... && git commit ... && git push  (or pass --skip-git-sync to override)." >&2
      exit 1
    fi
  fi
}

forward_args_array() {
  local -n _out_ref="$1"
  _out_ref=()
  [[ -n "${GPUS_ARG}" ]] && _out_ref+=(--gpus "${GPUS_ARG}")
  [[ "${PREFER_FASTEST}" == "true" ]] && _out_ref+=(--prefer-fastest)
  [[ "${NO_QUEUE}" == "true" ]] && _out_ref+=(--no-queue)
  [[ "${IGNORE_VRAM}" == "true" ]] && _out_ref+=(--ignore-vram)
  _out_ref+=(--num-workers "${NUM_WORKERS}")
  for ov in "${EXTRA_OVERRIDES[@]}"; do
    _out_ref+=(--override "${ov}")
  done
  [[ "${SMOKE}" == "true" ]] && _out_ref+=(--smoke)
  _out_ref+=(--wandb "${WANDB_POLICY}")
  [[ -n "${TMUX_SESSION}" ]] && _out_ref+=(--tmux-session "${TMUX_SESSION}")
  [[ "${USE_TMUX}" == "false" ]] && _out_ref+=(--no-tmux)
  [[ -n "${PARTITION}" ]] && _out_ref+=(--partition "${PARTITION}")
  if [[ -n "${EXCLUDE_NODES}" ]]; then
    _out_ref+=(--exclude "${EXCLUDE_NODES}")
  else
    _out_ref+=(--exclude "none")
  fi
  [[ -n "${TIME_LIMIT}" ]] && _out_ref+=(--time "${TIME_LIMIT}")
  [[ -n "${CPUS}" ]] && _out_ref+=(--cpus "${CPUS}")
  [[ -n "${MEM}" ]] && _out_ref+=(--mem "${MEM}")
  [[ -n "${GRES}" ]] && _out_ref+=(--gres "${GRES}")
  [[ -n "${ARRAY_PARALLELISM}" ]] && _out_ref+=(--array-parallelism "${ARRAY_PARALLELISM}")
  [[ "${DRY_RUN}" == "true" ]] && _out_ref+=(--dry-run)
  _out_ref+=(--skip-git-sync)
}

# ------------------------------------------------------------------------------
# Remote Forwarding (when launched from ysera targeting nefarian / onyxia / rosa)
# ------------------------------------------------------------------------------
if ! is_currently_on_machine "${MACHINE_NAME}"; then
  if [[ "${SKIP_GIT_SYNC}" != "true" ]]; then
    check_git_sync_clean
  fi

  # For remote ssh_tmux --dry-run, fetch live nvidia-smi telemetry and compute exact plan locally
  if [[ "${MACHINE_MODE}" == "ssh_tmux" && "${DRY_RUN}" == "true" ]]; then
    GPU_CSV="${TMP_DIR}/remote_gpus.csv"
    APPS_CSV="${TMP_DIR}/remote_apps.csv"
    ssh -o BatchMode=yes -o ConnectTimeout=8 "${MACHINE_SSH_HOST}" \
      "CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap --format=csv,noheader,nounits" \
      > "${GPU_CSV}"
    ssh -o BatchMode=yes -o ConnectTimeout=8 "${MACHINE_SSH_HOST}" \
      "CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits" \
      > "${APPS_CSV}"

    PLAN_JSON="${TMP_DIR}/plan.json"
    PLAN_CMD=(
      "${LOCAL_PYTHON_BIN}" "${REPO_ROOT}/scripts/resolve_launch_plan.py"
      --mode plan-gpus
      --project-root "${REPO_ROOT}"
      --gpu-csv "${GPU_CSV}"
      --apps-csv "${APPS_CSV}"
      --min-compute-cap "${MACHINE_MIN_COMPUTE_CAP}"
      --smoke-exp "${SMOKE_EXP_NAME}"
      --output-json "${PLAN_JSON}"
      --inputs "${RAW_INPUTS[@]}"
    )
    [[ -n "${GPUS_ARG}" ]] && PLAN_CMD+=(--gpus "${GPUS_ARG}")
    [[ "${PREFER_FASTEST}" == "true" ]] && PLAN_CMD+=(--prefer-fastest)
    [[ "${NO_QUEUE}" == "true" ]] && PLAN_CMD+=(--no-queue)
    [[ "${IGNORE_VRAM}" == "true" ]] && PLAN_CMD+=(--ignore-vram)
    [[ "${SMOKE}" == "true" ]] && PLAN_CMD+=(--smoke)
    for ov in "${EXTRA_OVERRIDES[@]}"; do
      PLAN_CMD+=(--override "${ov}")
    done

    "${PLAN_CMD[@]}"
    PLAN_JSON="${PLAN_JSON}" \
    TARGET_MACHINE="${MACHINE_NAME}" \
    TARGET_SSH_HOST="${MACHINE_SSH_HOST}" \
    WORKERS="${NUM_WORKERS}" \
    ALLOW_QUEUE="$([[ "${NO_QUEUE}" == "true" ]] && echo False || echo True)" \
    "${LOCAL_PYTHON_BIN}" - <<'PY'
import json, os
plan = json.load(open(os.environ["PLAN_JSON"], encoding="utf-8"))
print(f"=== DRY RUN (Remote Live Probe: {os.environ['TARGET_MACHINE']} / {os.environ['TARGET_SSH_HOST']}) ===")
print("Live GPUs (CUDA_DEVICE_ORDER=PCI_BUS_ID):")
print(plan["gpu_table"])
print("")
print(f"Assignments ({len(plan['runs'])} run(s), num_workers={os.environ['WORKERS']}, allow_queue={os.environ['ALLOW_QUEUE']}):")
for gid, queue in plan["assignments"].items():
    for slot, r in enumerate(queue):
        mode = "queued" if slot > 0 else "immediate"
        print(f"  [GPU {gid} | slot {slot} ({mode}) | req>={r['min_vram_gb']:g}G] {r['yaml_rel_path']}")
        print(f"    -> python scripts/main.py {r['hydra_cmd_str']} dataset.num_workers={os.environ['WORKERS']} trainer.devices=[0]")
PY
    exit 0
  fi

  # For remote ssh_slurm --dry-run (ROSA), compute and display the Slurm array plan directly
  if [[ "${MACHINE_MODE}" == "ssh_slurm" && "${DRY_RUN}" == "true" ]]; then
    VALIDATED_JSON="${VALIDATED_JSON}" \
    PARTITION="${PARTITION}" \
    EXCLUDE_NODES="${EXCLUDE_NODES}" \
    SMOKE="${SMOKE}" \
    TIME_LIMIT="${TIME_LIMIT}" \
    CPUS="${CPUS}" \
    MEM="${MEM}" \
    GRES="${GRES}" \
    ARRAY_PARALLELISM="${ARRAY_PARALLELISM}" \
    WORKERS="${NUM_WORKERS}" \
    "${LOCAL_PYTHON_BIN}" - <<'PY'
import json, os
data = json.load(open(os.environ["VALIDATED_JSON"], encoding="utf-8"))
runs = data["runs"]
partition = os.environ["PARTITION"]
smoke = os.environ["SMOKE"] == "true"
time_limit = os.environ["TIME_LIMIT"]
if not time_limit:
    if smoke:
        time_limit = "00:30:00"
    else:
        times = [r["slurm_time"] for r in runs if r.get("slurm_time")]
        if times:
            time_limit = max(times)
        elif "all_gpu.p" in partition:
            time_limit = "24:00:00"
        else:
            time_limit = "72:00:00"

cpus = os.environ["CPUS"] or ("16" if "all_gpu.p" in partition else "12")
default_mem_gb = 64 if "all_gpu.p" in partition else 128
max_ram = max([default_mem_gb] + [int(round(r["min_ram_gb"])) for r in runs])
mem = os.environ["MEM"] or f"{max_ram}G"
max_vram = max(r["min_vram_gb"] for r in runs)
array_spec = f"0-{len(runs) - 1}"
if os.environ["ARRAY_PARALLELISM"]:
    array_spec += f"%{os.environ['ARRAY_PARALLELISM']}"

print("=== DRY RUN (Remote Slurm Plan: rosa) ===")
exclude_nodes = os.environ.get("EXCLUDE_NODES", "")
exclude_suffix = f" | Exclude: {exclude_nodes}" if exclude_nodes else ""
print(f"Partition: {partition}{exclude_suffix} | Time: {time_limit} | CPUs: {cpus} | Mem: {mem} | Gres: {os.environ['GRES']} | Array: {array_spec}")
if "hfag.p" in partition and "all_gpu.p" not in partition and max_vram > 48:
    print(f"WARNING: Max required VRAM ({max_vram:g} GiB) exceeds L40S 48 GiB on hfag.p; consider all_gpu.p.")
print(f"Tasks ({len(runs)}):")
for i, r in enumerate(runs):
    print(f"  [{i}] (vram>={r['min_vram_gb']:g}G, ds={r['dataset_dir_name']}) {r['yaml_rel_path']}")
    print(f"      {r['hydra_cmd_str']} dataset.num_workers={os.environ['WORKERS']}")
PY
    exit 0
  fi

  # Real remote execution via SSH
  forward_args_array FORWARD_ARGS
  REMOTE_CMD="cd '${MACHINE_REPO_DIR}'"
  if [[ "${SKIP_GIT_SYNC}" != "true" ]]; then
    REMOTE_CMD+=" && git pull --ff-only"
  fi
  REMOTE_CMD+=" && bash scripts/launch.sh $(printf '%q' "${MACHINE_NAME}")"
  for ry in "${REL_YAMLS[@]}"; do
    REMOTE_CMD+=" $(printf '%q' "${ry}")"
  done
  for fa in "${FORWARD_ARGS[@]}"; do
    REMOTE_CMD+=" $(printf '%q' "${fa}")"
  done

  echo "Forwarding launch to ${MACHINE_NAME} (${MACHINE_SSH_HOST})..."
  exec ssh "${MACHINE_SSH_HOST}" "${REMOTE_CMD}"
fi

# ------------------------------------------------------------------------------
# Local / On-Host Execution (on ysera, nefarian, onyxia, or rosa login node)
# ------------------------------------------------------------------------------
TARGET_PYTHON_BIN="$(resolve_python_bin "${MACHINE_PYTHON_HINT}" "${MACHINE_CONDA_ENV}" || true)"
if [[ -z "${TARGET_PYTHON_BIN}" || ! -x "${TARGET_PYTHON_BIN}" ]]; then
  echo "ERROR: Python binary not found for env '${MACHINE_CONDA_ENV}' on $(hostname)." >&2
  exit 1
fi

IMPORTED_PKG_PATH="$("${TARGET_PYTHON_BIN}" -c "import muse_toolbox, pathlib; print(pathlib.Path(muse_toolbox.__file__).resolve())" 2>/dev/null || true)"
if [[ -z "${IMPORTED_PKG_PATH}" || "${IMPORTED_PKG_PATH}" != "${MACHINE_REPO_DIR}/"* ]]; then
  echo "WARNING: Editable 'muse_toolbox' import on $(hostname) resolves to:" >&2
  echo "         ${IMPORTED_PKG_PATH:-<import failed>}" >&2
  echo "         Expected prefix: ${MACHINE_REPO_DIR}/" >&2
  echo "         Consider running: ${TARGET_PYTHON_BIN} -m pip install --no-deps --force-reinstall -e ${MACHINE_REPO_DIR}" >&2
fi

for ds_id in "${DATASET_IDS[@]}"; do
  if [[ "${ds_id}" != "unknown" && ! -d "${MACHINE_REPO_DIR}/data/datasets/${ds_id}/train" ]]; then
    echo "ERROR: Precomputed dataset '${ds_id}' not found at ${MACHINE_REPO_DIR}/data/datasets/${ds_id}/train on $(hostname)." >&2
    exit 1
  fi
done

RUN_TAG="$(date +%Y-%m-%d_%H-%M-%S)"

# ------------------------------------------------------------------------------
# Mode A: Slurm Submission (ROSA)
# ------------------------------------------------------------------------------
if [[ "${MACHINE_MODE}" == "ssh_slurm" ]]; then
  if ! command -v sbatch >/dev/null 2>&1; then
    echo "ERROR: 'sbatch' not found on $(hostname)." >&2
    exit 1
  fi

  SLURM_LOG_DIR="${MACHINE_REPO_DIR}/outputs/slurm_logs"
  mkdir -p "${SLURM_LOG_DIR}"
  MANIFEST_FILE="${SLURM_LOG_DIR}/manifest_launch_${RUN_TAG}.txt"

  SLURM_META_OUT="$(
    VALIDATED_JSON="${VALIDATED_JSON}" \
    PARTITION="${PARTITION}" \
    SMOKE="${SMOKE}" \
    TIME_LIMIT="${TIME_LIMIT}" \
    CPUS="${CPUS}" \
    MEM="${MEM}" \
    "${TARGET_PYTHON_BIN}" - <<'PY'
import json, os
data = json.load(open(os.environ["VALIDATED_JSON"], encoding="utf-8"))
runs = data["runs"]
partition = os.environ["PARTITION"]
smoke = os.environ["SMOKE"] == "true"
time_limit = os.environ["TIME_LIMIT"]
if not time_limit:
    if smoke:
        time_limit = "00:30:00"
    else:
        times = [r["slurm_time"] for r in runs if r.get("slurm_time")]
        if times:
            time_limit = max(times)
        elif "all_gpu.p" in partition:
            time_limit = "24:00:00"
        else:
            time_limit = "72:00:00"

cpus = os.environ["CPUS"] or ("16" if "all_gpu.p" in partition else "12")
default_mem_gb = 64 if "all_gpu.p" in partition else 128
max_ram = max([default_mem_gb] + [int(round(r["min_ram_gb"])) for r in runs])
mem = os.environ["MEM"] or f"{max_ram}G"
print(f"{time_limit}|{cpus}|{mem}|{len(runs)}")
PY
)"
  IFS='|' read -r TIME_LIMIT CPUS MEM NUM_TASKS <<< "${SLURM_META_OUT}"

  {
    echo "# Generated ${RUN_TAG} | host=$(hostname) | partition=${PARTITION}"
    "${TARGET_PYTHON_BIN}" -c "import json; d=json.load(open('${VALIDATED_JSON}')); print('\n'.join(f\"{r['hydra_cmd_str']} dataset.num_workers=${NUM_WORKERS}\" for r in d['runs']))"
  } > "${MANIFEST_FILE}"

  ARRAY_SPEC="0-$((NUM_TASKS - 1))"
  [[ -n "${ARRAY_PARALLELISM}" ]] && ARRAY_SPEC="${ARRAY_SPEC}%${ARRAY_PARALLELISM}"

  CONDA_ENV_PREFIX="$(dirname "$(dirname "${TARGET_PYTHON_BIN}")")"
  EXPORT_VARS="ALL,MANIFEST_FILE=${MANIFEST_FILE},ROSA_REPO_DIR=${MACHINE_REPO_DIR},ROSA_CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX},ROSA_CACHE_DIR=${MACHINE_CACHE_DIR},ROSA_CONDA_MODULE=${ROSA_CONDA_MODULE:-Anaconda3/2023.09-0},WANDB_MODE_POLICY=${WANDB_POLICY}"

  SBATCH_ARGS=(
    --job-name="j3_launch"
    --account="${ROSA_ACCOUNT:-agsigproc}"
    --partition="${PARTITION}"
    --gres="${GRES}"
    --time="${TIME_LIMIT}"
    --cpus-per-task="${CPUS}"
    --mem="${MEM}"
    --array="${ARRAY_SPEC}"
    --output="${SLURM_LOG_DIR}/slurm-%A_%a.out"
    --error="${SLURM_LOG_DIR}/slurm-%A_%a.err"
    --export="${EXPORT_VARS}"
  )
  if [[ -n "${EXCLUDE_NODES}" ]]; then
    SBATCH_ARGS+=(--exclude="${EXCLUDE_NODES}")
  fi
  SBATCH_ARGS+=("${MACHINE_REPO_DIR}/scripts/hpc/rosa_job_array.sbatch")

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "=== DRY RUN (Slurm on $(hostname)) ==="
    echo "Manifest (${NUM_TASKS} tasks): ${MANIFEST_FILE}"
    echo "Command: sbatch ${SBATCH_ARGS[*]}"
    exit 0
  fi

  JOB_ID="$(sbatch --parsable "${SBATCH_ARGS[@]}")"
  echo "Submitted Slurm job array ${JOB_ID} (${ARRAY_SPEC}) on partition '${PARTITION}'."
  [[ -n "${EXCLUDE_NODES}" ]] && echo "  Exclude:  ${EXCLUDE_NODES}"
  echo "  Manifest: ${MANIFEST_FILE}"
  echo "  Logs:     ${SLURM_LOG_DIR}/slurm-${JOB_ID}_*.out"
  echo "  Monitor:  squeue -u ${USER}"
  exit 0
fi

# ------------------------------------------------------------------------------
# Mode B: Local / SSH Tmux Multi-GPU Execution (ysera, nefarian, onyxia)
# ------------------------------------------------------------------------------
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU_CSV="${TMP_DIR}/local_gpus.csv"
APPS_CSV="${TMP_DIR}/local_apps.csv"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap --format=csv,noheader,nounits > "${GPU_CSV}"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits > "${APPS_CSV}"

PLAN_JSON="${TMP_DIR}/plan.json"
PLAN_CMD=(
  "${TARGET_PYTHON_BIN}" "${MACHINE_REPO_DIR}/scripts/resolve_launch_plan.py"
  --mode plan-gpus
  --project-root "${MACHINE_REPO_DIR}"
  --gpu-csv "${GPU_CSV}"
  --apps-csv "${APPS_CSV}"
  --min-compute-cap "${MACHINE_MIN_COMPUTE_CAP}"
  --smoke-exp "${SMOKE_EXP_NAME}"
  --output-json "${PLAN_JSON}"
  --inputs "${REL_YAMLS[@]}"
)
[[ -n "${GPUS_ARG}" ]] && PLAN_CMD+=(--gpus "${GPUS_ARG}")
[[ "${PREFER_FASTEST}" == "true" ]] && PLAN_CMD+=(--prefer-fastest)
[[ "${NO_QUEUE}" == "true" ]] && PLAN_CMD+=(--no-queue)
[[ "${IGNORE_VRAM}" == "true" ]] && PLAN_CMD+=(--ignore-vram)
[[ "${SMOKE}" == "true" ]] && PLAN_CMD+=(--smoke)
for ov in "${EXTRA_OVERRIDES[@]}"; do
  PLAN_CMD+=(--override "${ov}")
done

"${PLAN_CMD[@]}"

PLAN_JSON="${PLAN_JSON}" \
TARGET_MACHINE="${MACHINE_NAME}" \
TARGET_HOSTNAME="$(hostname)" \
WORKERS="${NUM_WORKERS}" \
"${TARGET_PYTHON_BIN}" - <<'PY'
import json, os
plan = json.load(open(os.environ["PLAN_JSON"], encoding="utf-8"))
print(f"=== GPU Plan ({os.environ['TARGET_MACHINE']} / {os.environ['TARGET_HOSTNAME']}) ===")
print(plan["gpu_table"])
print("")
for gid, queue in plan["assignments"].items():
    for slot, r in enumerate(queue):
        mode = "queued" if slot > 0 else "immediate"
        print(f"  [GPU {gid} | slot {slot} ({mode}) | req>={r['min_vram_gb']:g}G] {r['yaml_rel_path']}")
        print(f"    -> python scripts/main.py {r['hydra_cmd_str']} dataset.num_workers={os.environ['WORKERS']} trainer.devices=[0]")
PY

if [[ "${DRY_RUN}" == "true" ]]; then
  echo ""
  echo "(Dry run only — nothing launched.)"
  exit 0
fi

if [[ "${USE_TMUX}" == "true" ]] && ! command -v tmux >/dev/null 2>&1; then
  echo "ERROR: 'tmux' not found on $(hostname). Pass --no-tmux to run directly." >&2
  exit 1
fi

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
    echo "ERROR: Invalid --wandb '${WANDB_POLICY}' (expected: auto, online, offline)." >&2
    exit 1
    ;;
esac

LOG_DIR="${MACHINE_REPO_DIR}/outputs/${MACHINE_NAME}_logs"
mkdir -p "${LOG_DIR}" "${MACHINE_CACHE_DIR}/torch" "${MACHINE_CACHE_DIR}/wandb"
RUNNER_SCRIPT="${LOG_DIR}/runner_launch_${RUN_TAG}.sh"
TMUX_SESSION="${TMUX_SESSION:-j3_${MACHINE_NAME}_${RUN_TAG}}"
GIT_SHA="$(git -C "${MACHINE_REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# Generate self-contained worker runner cleanly from JSON assignments
PLAN_JSON="${PLAN_JSON}" \
RUNNER_SCRIPT="${RUNNER_SCRIPT}" \
MACHINE_REPO_DIR="${MACHINE_REPO_DIR}" \
MACHINE_CACHE_DIR="${MACHINE_CACHE_DIR}" \
WANDB_MODE_RESOLVED="${WANDB_MODE_RESOLVED}" \
LOG_DIR="${LOG_DIR}" \
RUN_TAG="${RUN_TAG}" \
GIT_SHA="${GIT_SHA}" \
TARGET_PYTHON_BIN="${TARGET_PYTHON_BIN}" \
TARGET_HOSTNAME="$(hostname)" \
WORKERS="${NUM_WORKERS}" \
"${TARGET_PYTHON_BIN}" - <<'PY'
import json, os, shlex
from pathlib import Path

plan = json.load(open(os.environ["PLAN_JSON"], encoding="utf-8"))
assignments = plan["assignments"]
repo_dir = os.environ["MACHINE_REPO_DIR"]
cache_dir = os.environ["MACHINE_CACHE_DIR"]
wandb_mode = os.environ["WANDB_MODE_RESOLVED"]
log_dir = os.environ["LOG_DIR"]
run_tag = os.environ["RUN_TAG"]
git_sha = os.environ["GIT_SHA"]
python_bin = os.environ["TARGET_PYTHON_BIN"]
host = os.environ["TARGET_HOSTNAME"]
workers = os.environ["WORKERS"]

lines = [
    "#!/usr/bin/env bash",
    "set -uo pipefail",
    "",
    f"cd {shlex.quote(repo_dir)}",
    f"export PROJECT_ROOT={shlex.quote(repo_dir)}",
    "export DISPLAY=''",
    "export CUDA_DEVICE_ORDER=PCI_BUS_ID",
    "export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'",
    "export OMP_NUM_THREADS=4",
    "export MKL_NUM_THREADS=4",
    f"export TORCH_HOME={shlex.quote(cache_dir + '/torch')}",
    f"export WANDB_CACHE_DIR={shlex.quote(cache_dir + '/wandb')}",
    f"export WANDB_DIR={shlex.quote(repo_dir + '/outputs')}",
    'export MPLCONFIGDIR="/tmp/mpl_$$"',
    f"export WANDB_MODE={shlex.quote(wandb_mode)}",
    "export HYDRA_FULL_ERROR=1",
    'mkdir -p "${MPLCONFIGDIR}"',
    "",
    'HARD_NOFILE="$(ulimit -Hn 2>/dev/null || echo "")"',
    'if [[ -n "${HARD_NOFILE}" && "${HARD_NOFILE}" != "unlimited" ]]; then',
    '  ulimit -n "${HARD_NOFILE}" 2>/dev/null || true',
    'elif [[ "${HARD_NOFILE}" == "unlimited" ]]; then',
    "  ulimit -n 65536 2>/dev/null || true",
    "fi",
    "",
    "echo '=============================================================================='",
    f"echo 'Host:       {host}'",
    f"echo 'Git SHA:    {git_sha}'",
    f"echo 'Python:     {python_bin}'",
    f"echo 'WANDB_MODE: {wandb_mode}'",
    "echo 'GPUs:       " + " ".join(assignments.keys()) + "'",
    "echo '=============================================================================='",
    "",
]

for gid, queue in assignments.items():
    fn = f"run_gpu_{gid}"
    lines.append(f"{fn}() {{")
    lines.append("  local rc_sum=0")
    for slot, r in enumerate(queue):
        log_file = f"{log_dir}/run_{run_tag}_gpu{gid}_slot{slot}_{r['stem']}.log"
        cmd_str = (
            f"CUDA_VISIBLE_DEVICES={gid} {shlex.quote(python_bin)} scripts/main.py "
            f"{r['hydra_cmd_str']} dataset.num_workers={workers} trainer.devices=[0]"
        )
        lines.extend([
            f'  echo "[$(date +%H:%M:%S)] [GPU {gid} | slot {slot}] Starting {r["stem"]} -> {log_file}"',
            f"  {cmd_str} >{shlex.quote(log_file)} 2>&1",
            "  local rc=$?",
            "  if [[ ${rc} -eq 0 ]]; then",
            f'    echo "[$(date +%H:%M:%S)] [GPU {gid} | slot {slot}] FINISHED {r["stem"]} (exit 0)"',
            "  else",
            f'    echo "[$(date +%H:%M:%S)] [GPU {gid} | slot {slot}] FAILED {r["stem"]} (exit ${{rc}}) — see {log_file}" >&2',
            "    rc_sum=1",
            "  fi",
        ])
    lines.append("  return ${rc_sum}")
    lines.append("}")
    lines.append("")

lines.append("PIDS=()")
for gid in assignments.keys():
    lines.append(f"run_gpu_{gid} &")
    lines.append("PIDS+=($!)")

lines.extend([
    "",
    "OVERALL_RC=0",
    'for pid in "${PIDS[@]}"; do',
    '  wait "${pid}" || OVERALL_RC=1',
    "done",
    'echo ""',
    'echo "[$(date +%H:%M:%S)] All GPU queues finished (exit code: ${OVERALL_RC})."',
    "exit ${OVERALL_RC}",
])

Path(os.environ["RUNNER_SCRIPT"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
chmod +x "${RUNNER_SCRIPT}"

if [[ "${USE_TMUX}" == "true" ]]; then
  tmux new-session -d -s "${TMUX_SESSION}" "bash '${RUNNER_SCRIPT}'; exec bash"
  echo ""
  echo "Launched on ${MACHINE_NAME} ($(hostname)) in tmux session '${TMUX_SESSION}'."
  echo "  Runner: ${RUNNER_SCRIPT}"
  echo "  Logs:   ${LOG_DIR}/run_${RUN_TAG}_gpu*.log"
  echo ""
  echo "Monitor with:"
  if is_currently_on_machine "${MACHINE_NAME}" && [[ "${MACHINE_NAME}" == "ysera" ]]; then
    echo "  tmux attach -t ${TMUX_SESSION}"
    echo "  tail -f ${LOG_DIR}/run_${RUN_TAG}_gpu*.log"
  else
    echo "  ssh ${MACHINE_SSH_HOST} -t 'tmux attach -t ${TMUX_SESSION}'"
    echo "  ssh ${MACHINE_SSH_HOST} 'tail -f ${LOG_DIR}/run_${RUN_TAG}_gpu*.log'"
  fi
else
  exec bash "${RUNNER_SCRIPT}"
fi
