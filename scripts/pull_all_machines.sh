#!/usr/bin/env bash
# ==============================================================================
# Pull MuSE-Toolbox across ysera (local), rosa, nefarian, and onyxia
# ==============================================================================
# Usage:
#   bash scripts/hpc/pull_all_machines.sh            # pulls current branch (default: main)
#   bash scripts/hpc/pull_all_machines.sh dev        # pulls a specific branch
# ==============================================================================

set -uo pipefail

BRANCH="${1:-main}"

# Local repo path on ysera (auto-detected if script lives in scripts/hpc/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_REPO="${LOCAL_REPO:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel)}"

# Remote hosts and their repo paths
declare -A REMOTES=(
  ["rosa"]="/dss/work/rofo6708/MuSE-Toolbox"
  ["nefarian"]="/data3/Henri/MuSE-Toolbox"
  ["onyxia"]="/data3/Henri/MuSE-Toolbox"
)
REMOTE_ORDER=("rosa" "nefarian" "onyxia")

FAILED=()

echo "=== Syncing MuSE-Toolbox (branch: ${BRANCH}) ==="
echo ""

# 1. Local pull on ysera
echo "--- [ysera (local)] ${LOCAL_REPO} ---"
if git -C "${LOCAL_REPO}" fetch origin \
  && git -C "${LOCAL_REPO}" checkout "${BRANCH}" \
  && git -C "${LOCAL_REPO}" pull --ff-only origin "${BRANCH}"; then
  echo "  HEAD: $(git -C "${LOCAL_REPO}" log -1 --oneline)"
else
  echo "  ERROR: Failed on ysera" >&2
  FAILED+=("ysera")
fi
echo ""

# 2. Remote pulls via SSH
for host in "${REMOTE_ORDER[@]}"; do
  repo="${REMOTES[$host]}"
  echo "--- [${host}] ${repo} ---"
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "${host}" \
    "set -e
     cd '${repo}'
     git fetch origin
     git checkout '${BRANCH}'
     git pull --ff-only origin '${BRANCH}'
     echo \"  HEAD: \$(git log -1 --oneline)\""; then
    :
  else
    echo "  ERROR: Failed on ${host}" >&2
    FAILED+=("${host}")
  fi
  echo ""
done

# 3. Summary
if [[ "${#FAILED[@]}" -eq 0 ]]; then
  echo "All 4 machines synced cleanly to ${BRANCH}."
else
  echo "Sync finished with errors on: ${FAILED[*]}" >&2
  exit 1
fi