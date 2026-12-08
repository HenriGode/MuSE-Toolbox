#!/usr/bin/env bash
# ==============================================================================
# Fail-Safe Hub-and-Spoke Output Synchronizer (ysera <-> nefarian / onyxia / rosa)
# ==============================================================================
# Uses ysera as the canonical single source of truth:
#   - pull : Pull completed runs (with checkpoints) & launcher logs from remotes -> ysera
#   - push : Push completed runs (with checkpoints) from ysera -> remotes
#   - sync : Pull from all selected remotes -> ysera, then push ysera -> all selected remotes
#
# Safety guarantees:
#   - Never uses `rsync --delete` (strictly additive).
#   - Treats timestamped run directories with `test/` as write-once / immutable once archived.
#   - Skips crashed/incomplete attempts (no `test/` AND no `*.ckpt`) by default.
#   - Skips actively writing runs (recent mtime or open by a live process) by default.
#   - Preserves relative WandB symlinks (`-a`) and only runs `wandb sync` centrally on ysera.
#
# Usage (run on ysera):
#   bash scripts/sync_outputs.sh --exp J3_cornell_ami_baselines --dry-run
#   bash scripts/sync_outputs.sh --exp J3_cornell_ami_baselines
#   bash scripts/sync_outputs.sh --mode pull --target rosa --exp J3_cornell_ami_baselines --sync-wandb
#   bash scripts/sync_outputs.sh --mode push --target onyxia --exp J3_cornell_ami_baselines
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=machines.env
source "${SCRIPT_DIR}/machines.env"

MODE="sync"
TARGETS=()
TASK_NAME="source_counting"
EXPS=()
RUN_GLOB=""
COMPLETED_ONLY="true"
TEST_ONLY="false"
INCLUDE_ACTIVE="false"
ACTIVE_WINDOW_SEC="90"
INCLUDE_CHECKPOINTS="true"
INCLUDE_PREDICTIONS="true"
SYNC_LAUNCHER_LOGS="true"
SYNC_WANDB="false"
BWLIMIT=""
VERBOSE="false"
DRY_RUN="false"

usage() {
  cat <<'EOF'
Usage: bash scripts/sync_outputs.sh [OPTIONS]

Hub-and-spoke output synchronizer run from ysera across nefarian, onyxia, and rosa.

Options:
  --mode <pull|push|sync>    Sync direction relative to ysera (default: sync).
  --target <name>            Remote host(s), repeatable or comma-separated (default: all):
                               nefarian | onyxia | rosa | lab (nefarian+onyxia) | all
  --task <name>              Task subdir under outputs/ (default: source_counting; or 'all').
  --exp <name>               Experiment subdir under outputs/<task>/ (repeatable).
                             When omitted, scans all experiment dirs under outputs/<task>/.
  --run <glob>               Optional run-name glob filter (e.g. '*causal*', '*fur4*').
  --include-incomplete       Also sync crashed/aborted folders lacking both test/ and *.ckpt.
  --test-only                Only sync runs that finished testing (have a non-empty test/ dir).
  --include-active           Allow syncing runs modified within --active-window-sec or active.
  --active-window-sec <sec>  Recency window treating a run as actively writing (default: 90).
  --exclude-checkpoints      Exclude *.ckpt files (default: checkpoints INCLUDED on pull & push).
  --exclude-predictions      Exclude */predictions/*.npz frame-output caches.
  --no-launcher-logs         Skip pulling remote outputs/{slurm,nefarian,onyxia}_logs/ to ysera.
  --sync-wandb               After pulling onto ysera, run 'wandb sync' on offline-run-* dirs.
  --bwlimit <KBPS>           Optional rsync bandwidth limit in KB/s.
  --verbose                  Show per-file rsync output instead of compact progress.
  --dry-run                  Preview discovered runs, skips, and rsync transfers without writing.
  -h, --help                 Show this help message.
EOF
}

add_targets() {
  local raw="$1"
  local tok
  IFS=',' read -r -a _toks <<< "${raw}"
  for tok in "${_toks[@]}"; do
    case "${tok}" in
      nefarian|onyxia|rosa) TARGETS+=("${tok}") ;;
      lab) TARGETS+=("nefarian" "onyxia") ;;
      all) TARGETS+=("nefarian" "onyxia" "rosa") ;;
      "") ;;
      *)
        echo "ERROR: Unknown target '${tok}' (expected: nefarian, onyxia, rosa, lab, all)." >&2
        exit 1
        ;;
    esac
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --target|-t) add_targets "$2"; shift 2 ;;
    --task) TASK_NAME="$2"; shift 2 ;;
    --exp) EXPS+=("$2"); shift 2 ;;
    --run) RUN_GLOB="$2"; shift 2 ;;
    --include-incomplete) COMPLETED_ONLY="false"; shift ;;
    --test-only) TEST_ONLY="true"; shift ;;
    --include-active) INCLUDE_ACTIVE="true"; shift ;;
    --active-window-sec) ACTIVE_WINDOW_SEC="$2"; shift 2 ;;
    --exclude-checkpoints) INCLUDE_CHECKPOINTS="false"; shift ;;
    --exclude-predictions) INCLUDE_PREDICTIONS="false"; shift ;;
    --no-launcher-logs) SYNC_LAUNCHER_LOGS="false"; shift ;;
    --sync-wandb) SYNC_WANDB="true"; shift ;;
    --bwlimit) BWLIMIT="$2"; shift 2 ;;
    --verbose) VERBOSE="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

case "${MODE}" in
  pull|push|sync) ;;
  *)
    echo "ERROR: Invalid --mode '${MODE}' (expected: pull, push, or sync)." >&2
    exit 1
    ;;
esac

if ! is_currently_on_machine "ysera"; then
  echo "ERROR: scripts/sync_outputs.sh must be executed from ysera (the canonical hub)." >&2
  echo "       Current host: $(hostname)" >&2
  exit 1
fi

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
  TARGETS=("nefarian" "onyxia" "rosa")
fi

# Deduplicate targets preserving order
UNIQUE_TARGETS=()
declare -A _SEEN_T=()
for t in "${TARGETS[@]}"; do
  if [[ -z "${_SEEN_T[$t]:-}" ]]; then
    UNIQUE_TARGETS+=("${t}")
    _SEEN_T["${t}"]=1
  fi
done

LOCAL_PYTHON_BIN="$(resolve_python_bin "${YSERA_PYTHON_BIN:-}" "j3" || command -v python3)"
if [[ -z "${LOCAL_PYTHON_BIN}" || ! -x "${LOCAL_PYTHON_BIN}" ]]; then
  echo "ERROR: Could not locate a usable Python interpreter on ysera." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

# Python discovery script run locally on ysera and via stdin over SSH on each remote.
# Emits one JSON object per stdout line or a single JSON dict mapping rel_path -> metadata.
DISCOVERY_PY="${TMP_DIR}/discover_runs.py"
cat > "${DISCOVERY_PY}" <<'PY'
import fnmatch
import json
import os
from pathlib import Path
import subprocess
import sys
import time

outputs_root = Path(sys.argv[1])
task_filter = sys.argv[2]
exps_csv = sys.argv[3]
run_glob = sys.argv[4]
active_window_sec = int(sys.argv[5])
is_slurm_host = sys.argv[6] == "true"

exp_filters = {e for e in exps_csv.split(",") if e} if exps_csv else set()

# Detect active run directories via /proc on Linux lab hosts or squeue on Slurm hosts
active_proc_paths = []
slurm_running = False
if is_slurm_host:
    try:
        res = subprocess.run(
            ["squeue", "-u", os.environ.get("USER", ""), "-h", "-t", "R,CG"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        slurm_running = bool(res.stdout.strip())
    except Exception:
        slurm_running = False
else:
    # Inspect open file descriptors of our own python processes pointing inside outputs_root
    out_prefix = str(outputs_root.resolve()) + os.sep
    my_uid = os.getuid()
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid != my_uid:
                    continue
                comm = (entry / "comm").read_text(errors="ignore").strip()
                if "python" not in comm:
                    continue
                fd_dir = entry / "fd"
                for fd in fd_dir.iterdir():
                    try:
                        target = os.readlink(fd)
                    except OSError:
                        continue
                    if target.startswith(out_prefix):
                        active_proc_paths.append(target)
            except OSError:
                continue


def is_run_dir(path: Path) -> bool:
    return (
        (path / "logging" / ".hydra").is_dir()
        or (path / "main.log").is_file()
        or (path / "checkpoints").is_dir()
        or (path / "test").is_dir()
    )


def has_non_empty_dir(target_dir: Path) -> bool:
    if not target_dir.is_dir():
        return False
    for _, _, files in os.walk(target_dir):
        if files:
            return True
    return False


def has_non_empty_test(run_dir: Path) -> bool:
    return has_non_empty_dir(run_dir / "test")


def has_confusion_matrix(res_dir: Path, prefix: str) -> bool:
    if not res_dir.is_dir():
        return False
    return any(
        p.is_file() and p.name.startswith(prefix) and p.suffix == ".npy"
        for p in res_dir.iterdir()
    )


def count_checkpoints(run_dir: Path) -> int:
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return 0
    return sum(1 for p in ckpt_dir.iterdir() if p.is_file() and p.suffix == ".ckpt")


def max_recent_mtime(run_dir: Path) -> float:
    latest = 0.0
    try:
        latest = max(latest, run_dir.stat().st_mtime)
    except OSError:
        pass
    for sub in (
        run_dir,
        run_dir / "checkpoints",
        run_dir / "logging",
        run_dir / "test",
        run_dir / "test" / "results",
        run_dir / "test" / "predictions",
        run_dir / "val",
        run_dir / "val" / "results",
        run_dir / "val" / "predictions",
    ):
        if not sub.is_dir():
            continue
        try:
            latest = max(latest, sub.stat().st_mtime)
            for item in sub.iterdir():
                try:
                    latest = max(latest, item.stat().st_mtime)
                except OSError:
                    pass
        except OSError:
            pass
    return latest


now = time.time()
runs = {}

if outputs_root.is_dir():
    if task_filter == "all":
        task_dirs = sorted(
            [
                p
                for p in outputs_root.iterdir()
                if p.is_dir() and not p.name.endswith("_logs")
            ]
        )
    else:
        td = outputs_root / task_filter
        task_dirs = [td] if td.is_dir() else []

    for task_dir in task_dirs:
        for exp_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            if exp_filters and exp_dir.name not in exp_filters:
                continue
            for run_name_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
                if run_glob and not fnmatch.fnmatch(run_name_dir.name, run_glob):
                    continue
                for ts_dir in sorted(p for p in run_name_dir.iterdir() if p.is_dir()):
                    if not is_run_dir(ts_dir):
                        continue
                    rel = ts_dir.relative_to(outputs_root).as_posix()
                    abs_prefix = str(ts_dir.resolve()) + os.sep
                    has_test = has_non_empty_test(ts_dir)
                    ckpts = count_checkpoints(ts_dir)
                    latest_mtime = max_recent_mtime(ts_dir)
                    age_sec = max(0.0, now - latest_mtime) if latest_mtime > 0 else 1e9
                    open_by_proc = any(p.startswith(abs_prefix) for p in active_proc_paths)
                    is_active = (
                        open_by_proc
                        or (age_sec < active_window_sec)
                        or (slurm_running and not has_test and age_sec < 600)
                    )
                    runs[rel] = {
                        "rel_path": rel,
                        "has_test": has_test,
                        "has_val_results": has_non_empty_dir(ts_dir / "val" / "results"),
                        "has_val_preds": has_non_empty_dir(ts_dir / "val" / "predictions"),
                        "has_test_preds": has_non_empty_dir(ts_dir / "test" / "predictions"),
                        "has_test_cm": has_confusion_matrix(
                            ts_dir / "test" / "results", "test_confusion_matrix"
                        ),
                        "ckpt_count": ckpts,
                        "age_sec": round(age_sec, 1),
                        "open_by_proc": open_by_proc,
                        "is_active": is_active,
                    }

print(json.dumps({"runs": runs}))
PY

EXPS_CSV=""
if [[ "${#EXPS[@]}" -gt 0 ]]; then
  EXPS_CSV="$(IFS=,; echo "${EXPS[*]}")"
fi

discover_local_runs() {
  local out_json="$1"
  "${LOCAL_PYTHON_BIN}" "${DISCOVERY_PY}" \
    "${REPO_ROOT}/outputs" \
    "${TASK_NAME}" \
    "${EXPS_CSV}" \
    "${RUN_GLOB}" \
    "${ACTIVE_WINDOW_SEC}" \
    "false" > "${out_json}"
}

discover_remote_runs() {
  local host="$1"
  local remote_repo="$2"
  local is_slurm="$3"
  local out_json="$4"
  ssh -o BatchMode=yes -o ConnectTimeout=8 "${host}" \
    "python3 - $(printf '%q' "${remote_repo}/outputs") $(printf '%q' "${TASK_NAME}") $(printf '%q' "${EXPS_CSV}") $(printf '%q' "${RUN_GLOB}") $(printf '%q' "${ACTIVE_WINDOW_SEC}") $(printf '%q' "${is_slurm}")" \
    < "${DISCOVERY_PY}" > "${out_json}"
}

RSYNC_BASE=(-ah --partial --info=progress2)
[[ "${VERBOSE}" == "true" ]] && RSYNC_BASE+=(-v)
[[ "${INCLUDE_CHECKPOINTS}" == "false" ]] && RSYNC_BASE+=(--exclude='*.ckpt')
[[ "${INCLUDE_PREDICTIONS}" == "false" ]] && RSYNC_BASE+=(--exclude='*/predictions/')
[[ -n "${BWLIMIT}" ]] && RSYNC_BASE+=(--bwlimit="${BWLIMIT}")
[[ "${DRY_RUN}" == "true" ]] && RSYNC_BASE+=(--dry-run)

echo "=============================================================================="
echo "MuSE-Toolbox Output Sync (Hub: ysera)"
echo "=============================================================================="
echo "  Mode:                 ${MODE}"
echo "  Targets:              ${UNIQUE_TARGETS[*]}"
echo "  Task:                 ${TASK_NAME}"
echo "  Experiment filter:    ${EXPS_CSV:-<all>}"
echo "  Run glob filter:      ${RUN_GLOB:-<all>}"
echo "  Filter incomplete:    ${COMPLETED_ONLY} (test-only: ${TEST_ONLY})"
echo "  Skip active runs:     $([[ "${INCLUDE_ACTIVE}" == "true" ]] && echo false || echo true) (window: ${ACTIVE_WINDOW_SEC}s)"
echo "  Include checkpoints:  ${INCLUDE_CHECKPOINTS}"
echo "  Include predictions:  ${INCLUDE_PREDICTIONS}"
echo "  Pull launcher logs:   ${SYNC_LAUNCHER_LOGS}"
echo "  Sync offline WandB:   ${SYNC_WANDB}"
echo "  Dry run:              ${DRY_RUN}"
echo "=============================================================================="
echo ""

# Pre-flight reachability & remote discovery cache
REACHABLE_TARGETS=()
UNREACHABLE_TARGETS=()
declare -A REMOTE_JSONS=()
declare -A REMOTE_REPOS=()
declare -A REMOTE_SSH=()
declare -A REMOTE_IS_SLURM=()

for target in "${UNIQUE_TARGETS[@]}"; do
  load_machine_config "${target}"
  REMOTE_REPOS["${target}"]="${MACHINE_REPO_DIR}"
  REMOTE_SSH["${target}"]="${MACHINE_SSH_HOST}"
  if [[ "${MACHINE_MODE}" == "ssh_slurm" ]]; then
    REMOTE_IS_SLURM["${target}"]="true"
  else
    REMOTE_IS_SLURM["${target}"]="false"
  fi

  rjson="${TMP_DIR}/runs_${target}.json"
  echo "--- Scanning ${target} (${MACHINE_SSH_HOST}:${MACHINE_REPO_DIR}/outputs) ---"
  if discover_remote_runs "${MACHINE_SSH_HOST}" "${MACHINE_REPO_DIR}" "${REMOTE_IS_SLURM[$target]}" "${rjson}" 2>"${TMP_DIR}/err_${target}.log"; then
    REACHABLE_TARGETS+=("${target}")
    REMOTE_JSONS["${target}"]="${rjson}"
    avail_info="$(ssh -o BatchMode=yes -o ConnectTimeout=6 "${MACHINE_SSH_HOST}" "df -h '${MACHINE_REPO_DIR}' | tail -n 1 | awk '{print \$4 \" free (\" \$5 \" used)\"}'" 2>/dev/null || echo 'unknown')"
    echo "  Connected | Storage: ${avail_info}"
  else
    UNREACHABLE_TARGETS+=("${target}")
    echo "  WARNING: Could not reach or scan ${target}:" >&2
    sed 's/^/    /' "${TMP_DIR}/err_${target}.log" >&2
  fi
done
echo ""

if [[ "${#REACHABLE_TARGETS[@]}" -eq 0 ]]; then
  echo "ERROR: None of the requested remote targets were reachable." >&2
  exit 1
fi

LOCAL_JSON="${TMP_DIR}/runs_ysera.json"
discover_local_runs "${LOCAL_JSON}"

declare -A STAT_PULLED=()
declare -A STAT_PUSHED=()
declare -A STAT_SKIP_ARCHIVED=()
declare -A STAT_SKIP_INCOMPLETE=()
declare -A STAT_SKIP_ACTIVE=()
declare -A STAT_ERRORS=()
for target in "${REACHABLE_TARGETS[@]}"; do
  STAT_PULLED["${target}"]=0
  STAT_PUSHED["${target}"]=0
  STAT_SKIP_ARCHIVED["${target}"]=0
  STAT_SKIP_INCOMPLETE["${target}"]=0
  STAT_SKIP_ACTIVE["${target}"]=0
  STAT_ERRORS["${target}"]=0
done

# ------------------------------------------------------------------------------
# PHASE 1: PULL (remotes -> ysera)
# ------------------------------------------------------------------------------
if [[ "${MODE}" == "pull" || "${MODE}" == "sync" ]]; then
  echo "=============================================================================="
  echo "PHASE 1: PULL (remotes -> ysera)"
  echo "=============================================================================="

  for target in "${REACHABLE_TARGETS[@]}"; do
    ssh_host="${REMOTE_SSH[$target]}"
    remote_repo="${REMOTE_REPOS[$target]}"
    rjson="${REMOTE_JSONS[$target]}"

    echo ""
    echo ">>> [${target} -> ysera]"

    # Compute pull actions cleanly in Python
    PULL_PLAN_TSV="${TMP_DIR}/pull_plan_${target}.tsv"
    SRC_JSON="${rjson}" \
    DST_JSON="${LOCAL_JSON}" \
    COMPLETED_ONLY="${COMPLETED_ONLY}" \
    TEST_ONLY="${TEST_ONLY}" \
    INCLUDE_ACTIVE="${INCLUDE_ACTIVE}" \
    INCLUDE_CHECKPOINTS="${INCLUDE_CHECKPOINTS}" \
    INCLUDE_PREDICTIONS="${INCLUDE_PREDICTIONS}" \
    "${LOCAL_PYTHON_BIN}" - <<'PY' > "${PULL_PLAN_TSV}"
import json, os

src = json.load(open(os.environ["SRC_JSON"], encoding="utf-8"))["runs"]
dst = json.load(open(os.environ["DST_JSON"], encoding="utf-8"))["runs"]
completed_only = os.environ["COMPLETED_ONLY"] == "true"
test_only = os.environ["TEST_ONLY"] == "true"
include_active = os.environ["INCLUDE_ACTIVE"] == "true"
include_ckpts = os.environ["INCLUDE_CHECKPOINTS"] == "true"
include_preds = os.environ["INCLUDE_PREDICTIONS"] == "true"

for rel, sinfo in sorted(src.items()):
    if sinfo["is_active"] and not include_active:
        print(f"SKIP_ACTIVE\t{rel}\tage={sinfo['age_sec']}s")
        continue
    if test_only and not sinfo["has_test"]:
        print(f"SKIP_INCOMPLETE\t{rel}\tno_test")
        continue
    if completed_only and (not sinfo["has_test"] and sinfo["ckpt_count"] == 0):
        print(f"SKIP_INCOMPLETE\t{rel}\tno_test_no_ckpt")
        continue

    dinfo = dst.get(rel)
    if dinfo is not None:
        if dinfo["is_active"] and not include_active:
            print(f"SKIP_ACTIVE\t{rel}\tactive_on_ysera")
            continue
        # Write-once immutability: once archived on ysera with test/, only allow strictly additive backfill (--ignore-existing)
        ckpts_ok = (not include_ckpts) or (dinfo["ckpt_count"] >= sinfo["ckpt_count"])
        if dinfo["has_test"] and ckpts_ok:
            missing = []
            if sinfo.get("has_val_results") and not dinfo.get("has_val_results"):
                missing.append("val_results")
            if sinfo.get("has_test_cm") and not dinfo.get("has_test_cm"):
                missing.append("test_cm")
            if include_preds:
                if sinfo.get("has_val_preds") and not dinfo.get("has_val_preds"):
                    missing.append("val_preds")
                if sinfo.get("has_test_preds") and not dinfo.get("has_test_preds"):
                    missing.append("test_preds")
            if missing:
                print(f"PULL_BACKFILL\t{rel}\tadd_{'+'.join(missing)}")
                continue
            print(f"SKIP_ARCHIVED\t{rel}\talready_finalized_on_ysera")
            continue
        # Existing partial dir on ysera -> complete missing/newer files without deleting
        print(f"PULL_UPDATE\t{rel}\tcomplete_partial")
    else:
        print(f"PULL_NEW\t{rel}\tnew_run")
PY

    while IFS=$'\t' read -r action rel reason; do
      [[ -z "${action}" ]] && continue
      case "${action}" in
        SKIP_ACTIVE)
          echo "  [SKIP active]     ${rel} (${reason})"
          STAT_SKIP_ACTIVE["${target}"]=$((STAT_SKIP_ACTIVE["${target}"] + 1))
          ;;
        SKIP_INCOMPLETE)
          echo "  [SKIP incomplete] ${rel} (${reason})"
          STAT_SKIP_INCOMPLETE["${target}"]=$((STAT_SKIP_INCOMPLETE["${target}"] + 1))
          ;;
        SKIP_ARCHIVED)
          echo "  [SKIP archived]   ${rel} (${reason})"
          STAT_SKIP_ARCHIVED["${target}"]=$((STAT_SKIP_ARCHIVED["${target}"] + 1))
          ;;
        PULL_NEW|PULL_UPDATE|PULL_BACKFILL)
          local_dst="${REPO_ROOT}/outputs/${rel}"
          remote_src="${ssh_host}:${remote_repo}/outputs/${rel}/"
          echo "  [${action}]        ${rel} (${reason})"
          [[ "${DRY_RUN}" == "false" ]] && mkdir -p "${local_dst}"
          RSYNC_PULL=("${RSYNC_BASE[@]}")
          [[ "${action}" == "PULL_UPDATE" ]] && RSYNC_PULL+=(--update)
          [[ "${action}" == "PULL_BACKFILL" ]] && RSYNC_PULL+=(--ignore-existing)
          if rsync "${RSYNC_PULL[@]}" "${remote_src}" "${local_dst}/"; then
            STAT_PULLED["${target}"]=$((STAT_PULLED["${target}"] + 1))
          else
            echo "  ERROR: rsync pull failed for ${target}:${rel}" >&2
            STAT_ERRORS["${target}"]=$((STAT_ERRORS["${target}"] + 1))
          fi
          ;;
      esac
    done < "${PULL_PLAN_TSV}"

    # Pull machine-specific launcher logs (slurm_logs on rosa, <target>_logs on lab servers)
    if [[ "${SYNC_LAUNCHER_LOGS}" == "true" ]]; then
      log_subdir="${target}_logs"
      [[ "${target}" == "rosa" ]] && log_subdir="slurm_logs"
      if ssh -o BatchMode=yes -o ConnectTimeout=6 "${ssh_host}" "test -d '${remote_repo}/outputs/${log_subdir}'" 2>/dev/null; then
        echo "  [PULL logs]       outputs/${log_subdir}/"
        [[ "${DRY_RUN}" == "false" ]] && mkdir -p "${REPO_ROOT}/outputs/${log_subdir}"
        rsync "${RSYNC_BASE[@]}" --update "${ssh_host}:${remote_repo}/outputs/${log_subdir}/" "${REPO_ROOT}/outputs/${log_subdir}/" \
          || { echo "  WARNING: failed to pull outputs/${log_subdir}/ from ${target}" >&2; STAT_ERRORS["${target}"]=$((STAT_ERRORS["${target}"] + 1)); }
      fi
    fi
  done

  # Refresh ysera's run inventory after pull (so Phase 2 push sees newly pulled runs)
  if [[ "${DRY_RUN}" == "false" ]]; then
    discover_local_runs "${LOCAL_JSON}"
  else
    # In dry-run sync mode, simulate union on ysera so Phase 2 preview reflects what would be pushed
    LOCAL_JSON_SIM="${TMP_DIR}/runs_ysera_sim.json"
    "${LOCAL_PYTHON_BIN}" - "${LOCAL_JSON}" "${LOCAL_JSON_SIM}" "${COMPLETED_ONLY}" "${TEST_ONLY}" "${INCLUDE_ACTIVE}" "${REACHABLE_TARGETS[@]}" <<'PY'
import json, sys
from pathlib import Path

local_path = Path(sys.argv[1])
sim_path = Path(sys.argv[2])
completed_only = sys.argv[3] == "true"
test_only = sys.argv[4] == "true"
include_active = sys.argv[5] == "true"
targets = sys.argv[6:]
tmp_dir = local_path.parent

merged = json.load(open(local_path, encoding="utf-8"))["runs"]
for t in targets:
    rjson = tmp_dir / f"runs_{t}.json"
    if not rjson.is_file():
        continue
    for rel, sinfo in json.load(open(rjson, encoding="utf-8"))["runs"].items():
        if sinfo["is_active"] and not include_active:
            continue
        if test_only and not sinfo["has_test"]:
            continue
        if completed_only and (not sinfo["has_test"] and sinfo["ckpt_count"] == 0):
            continue
        if rel not in merged or (sinfo["has_test"] and not merged[rel]["has_test"]):
            merged[rel] = dict(sinfo)
        else:
            for bf_key in ("has_val_results", "has_val_preds", "has_test_preds", "has_test_cm"):
                merged[rel][bf_key] = bool(merged[rel].get(bf_key) or sinfo.get(bf_key))
sim_path.write_text(json.dumps({"runs": merged}), encoding="utf-8")
PY
    LOCAL_JSON="${LOCAL_JSON_SIM}"
  fi

  # Optional offline WandB sync (strictly executed ONLY on ysera after pull)
  if [[ "${SYNC_WANDB}" == "true" ]]; then
    echo ""
    echo "--- Checking for offline WandB runs on ysera ---"
    WANDB_BIN="${YSERA_WANDB_BIN:-/home/henrig/.conda/envs/j3/bin/wandb}"
    if [[ ! -x "${WANDB_BIN}" ]]; then
      echo "  WARNING: wandb binary not found at ${WANDB_BIN}; skipping --sync-wandb." >&2
    else
      SEARCH_ROOTS=()
      if [[ "${TASK_NAME}" == "all" ]]; then
        SEARCH_ROOTS=("${REPO_ROOT}/outputs")
      elif [[ "${#EXPS[@]}" -gt 0 ]]; then
        for e in "${EXPS[@]}"; do
          [[ -d "${REPO_ROOT}/outputs/${TASK_NAME}/${e}" ]] && SEARCH_ROOTS+=("${REPO_ROOT}/outputs/${TASK_NAME}/${e}")
        done
      else
        [[ -d "${REPO_ROOT}/outputs/${TASK_NAME}" ]] && SEARCH_ROOTS=("${REPO_ROOT}/outputs/${TASK_NAME}")
      fi

      if [[ "${#SEARCH_ROOTS[@]}" -gt 0 ]]; then
        mapfile -t OFFLINE_RUNS < <(find "${SEARCH_ROOTS[@]}" -type d -name "offline-run-*" 2>/dev/null | sort)
        if [[ "${#OFFLINE_RUNS[@]}" -eq 0 ]]; then
          echo "  No offline-run-* directories found (all runs already synced online)."
        else
          for rdir in "${OFFLINE_RUNS[@]}"; do
            if [[ "${DRY_RUN}" == "true" ]]; then
              echo "  [DRY-RUN wandb sync] ${rdir}"
            else
              echo "  [wandb sync] ${rdir}"
              "${WANDB_BIN}" sync "${rdir}"
            fi
          done
        fi
      fi
    fi
  fi
fi

# ------------------------------------------------------------------------------
# PHASE 2: PUSH (ysera -> remotes)
# ------------------------------------------------------------------------------
if [[ "${MODE}" == "push" || "${MODE}" == "sync" ]]; then
  echo ""
  echo "=============================================================================="
  echo "PHASE 2: PUSH (ysera -> remotes)"
  echo "=============================================================================="

  for target in "${REACHABLE_TARGETS[@]}"; do
    ssh_host="${REMOTE_SSH[$target]}"
    remote_repo="${REMOTE_REPOS[$target]}"
    rjson="${REMOTE_JSONS[$target]}"

    echo ""
    echo ">>> [ysera -> ${target}]"

    PUSH_PLAN_TSV="${TMP_DIR}/push_plan_${target}.tsv"
    SRC_JSON="${LOCAL_JSON}" \
    DST_JSON="${rjson}" \
    COMPLETED_ONLY="${COMPLETED_ONLY}" \
    TEST_ONLY="${TEST_ONLY}" \
    INCLUDE_ACTIVE="${INCLUDE_ACTIVE}" \
    INCLUDE_CHECKPOINTS="${INCLUDE_CHECKPOINTS}" \
    INCLUDE_PREDICTIONS="${INCLUDE_PREDICTIONS}" \
    "${LOCAL_PYTHON_BIN}" - <<'PY' > "${PUSH_PLAN_TSV}"
import json, os

src = json.load(open(os.environ["SRC_JSON"], encoding="utf-8"))["runs"]
dst = json.load(open(os.environ["DST_JSON"], encoding="utf-8"))["runs"]
completed_only = os.environ["COMPLETED_ONLY"] == "true"
test_only = os.environ["TEST_ONLY"] == "true"
include_active = os.environ["INCLUDE_ACTIVE"] == "true"
include_ckpts = os.environ["INCLUDE_CHECKPOINTS"] == "true"
include_preds = os.environ["INCLUDE_PREDICTIONS"] == "true"

for rel, sinfo in sorted(src.items()):
    if sinfo["is_active"] and not include_active:
        print(f"SKIP_ACTIVE\t{rel}\tactive_on_ysera")
        continue
    if test_only and not sinfo["has_test"]:
        print(f"SKIP_INCOMPLETE\t{rel}\tno_test")
        continue
    if completed_only and (not sinfo["has_test"] and sinfo["ckpt_count"] == 0):
        print(f"SKIP_INCOMPLETE\t{rel}\tno_test_no_ckpt")
        continue

    dinfo = dst.get(rel)
    if dinfo is not None:
        if dinfo["is_active"] and not include_active:
            print(f"SKIP_ACTIVE\t{rel}\tactive_on_remote")
            continue
        ckpts_ok = (not include_ckpts) or (dinfo["ckpt_count"] >= sinfo["ckpt_count"])
        if dinfo["has_test"] and ckpts_ok:
            missing = []
            if sinfo.get("has_val_results") and not dinfo.get("has_val_results"):
                missing.append("val_results")
            if sinfo.get("has_test_cm") and not dinfo.get("has_test_cm"):
                missing.append("test_cm")
            if include_preds:
                if sinfo.get("has_val_preds") and not dinfo.get("has_val_preds"):
                    missing.append("val_preds")
                if sinfo.get("has_test_preds") and not dinfo.get("has_test_preds"):
                    missing.append("test_preds")
            if missing:
                print(f"PUSH_BACKFILL\t{rel}\tadd_{'+'.join(missing)}")
                continue
            print(f"SKIP_ARCHIVED\t{rel}\talready_present_on_remote")
            continue
        print(f"PUSH_UPDATE\t{rel}\tcomplete_partial")
    else:
        print(f"PUSH_NEW\t{rel}\tnew_run")
PY

    while IFS=$'\t' read -r action rel reason; do
      [[ -z "${action}" ]] && continue
      case "${action}" in
        SKIP_ACTIVE)
          echo "  [SKIP active]     ${rel} (${reason})"
          STAT_SKIP_ACTIVE["${target}"]=$((STAT_SKIP_ACTIVE["${target}"] + 1))
          ;;
        SKIP_INCOMPLETE)
          echo "  [SKIP incomplete] ${rel} (${reason})"
          STAT_SKIP_INCOMPLETE["${target}"]=$((STAT_SKIP_INCOMPLETE["${target}"] + 1))
          ;;
        SKIP_ARCHIVED)
          echo "  [SKIP archived]   ${rel} (${reason})"
          STAT_SKIP_ARCHIVED["${target}"]=$((STAT_SKIP_ARCHIVED["${target}"] + 1))
          ;;
        PUSH_NEW|PUSH_UPDATE|PUSH_BACKFILL)
          local_src="${REPO_ROOT}/outputs/${rel}/"
          remote_dst_dir="${remote_repo}/outputs/${rel}"
          echo "  [${action}]        ${rel} (${reason})"
          if [[ "${DRY_RUN}" == "true" ]]; then
            if [[ -d "${REPO_ROOT}/outputs/${rel}" ]]; then
              local_sz="$(du -sh "${REPO_ROOT}/outputs/${rel}" | awk '{print $1}')"
              echo "    (dry-run: would push ${local_sz} -> ${ssh_host}:${remote_dst_dir}/)"
            else
              echo "    (dry-run: would push after Phase 1 pull onto ysera -> ${ssh_host}:${remote_dst_dir}/)"
            fi
            STAT_PUSHED["${target}"]=$((STAT_PUSHED["${target}"] + 1))
          else
            RSYNC_PUSH=("${RSYNC_BASE[@]}" --rsync-path="mkdir -p '${remote_dst_dir}' && rsync")
            [[ "${action}" == "PUSH_UPDATE" ]] && RSYNC_PUSH+=(--update)
            [[ "${action}" == "PUSH_BACKFILL" ]] && RSYNC_PUSH+=(--ignore-existing)
            if rsync "${RSYNC_PUSH[@]}" "${local_src}" "${ssh_host}:${remote_dst_dir}/"; then
              STAT_PUSHED["${target}"]=$((STAT_PUSHED["${target}"] + 1))
            else
              echo "  ERROR: rsync push failed for ${target}:${rel}" >&2
              STAT_ERRORS["${target}"]=$((STAT_ERRORS["${target}"] + 1))
            fi
          fi
          ;;
      esac
    done < "${PUSH_PLAN_TSV}"
  done
fi

# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------
echo ""
echo "=============================================================================="
echo "Sync Summary ($([[ "${DRY_RUN}" == "true" ]] && echo "DRY RUN" || echo "EXECUTED"))"
echo "=============================================================================="
TOTAL_ERRORS=0
for target in "${REACHABLE_TARGETS[@]}"; do
  printf "  %-10s | pulled=%-3d pushed=%-3d skip_archived=%-3d skip_incomplete=%-3d skip_active=%-3d errors=%-3d\n" \
    "${target}" \
    "${STAT_PULLED[$target]}" \
    "${STAT_PUSHED[$target]}" \
    "${STAT_SKIP_ARCHIVED[$target]}" \
    "${STAT_SKIP_INCOMPLETE[$target]}" \
    "${STAT_SKIP_ACTIVE[$target]}" \
    "${STAT_ERRORS[$target]}"
  TOTAL_ERRORS=$((TOTAL_ERRORS + STAT_ERRORS["${target}"]))
done
if [[ "${#UNREACHABLE_TARGETS[@]}" -gt 0 ]]; then
  echo "  Unreachable targets: ${UNREACHABLE_TARGETS[*]}"
  TOTAL_ERRORS=$((TOTAL_ERRORS + ${#UNREACHABLE_TARGETS[@]}))
fi

if [[ "${TOTAL_ERRORS}" -gt 0 ]]; then
  echo ""
  echo "Completed with ${TOTAL_ERRORS} error(s)." >&2
  exit 1
fi
echo ""
echo "All requested output sync operations completed cleanly."
