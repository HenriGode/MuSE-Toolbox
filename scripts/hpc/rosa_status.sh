#!/usr/bin/env bash
# ==============================================================================
# Quick Remote Status & GPU Availability Check on ROSA (Run from Ysera)
# ==============================================================================
# Usage:
#   bash scripts/hpc/rosa_status.sh
#   bash scripts/hpc/rosa_status.sh --logs [tail_lines]
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=rosa_config.env
source "${SCRIPT_DIR}/rosa_config.env"

SHOW_LOGS="false"
TAIL_LINES="40"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --logs)
      SHOW_LOGS="true"
      if [[ -n "${2:-}" && "${2:-}" =~ ^[0-9]+$ ]]; then
        TAIL_LINES="$2"
        shift 2
      else
        shift
      fi
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option '$1'" >&2
      exit 1
      ;;
  esac
done

ssh "${ROSA_SSH_HOST}" bash -s -- "${ROSA_USER}" "${ROSA_REPO_DIR}" "${SHOW_LOGS}" "${TAIL_LINES}" <<'EOF'
set -euo pipefail
U="$1"
REPO="$2"
LOGS="$3"
NLINES="$4"

echo "=== Active/Queued Jobs (${U}) ==="
squeue -u "${U}" -o "%.12i %.10P %.22j %.2t %.10M %.10L %.6D %R %b" || true
echo ""
echo "=== Recent Jobs (Last 3 Days) ==="
sacct -u "${U}" -S "$(date -d '3 days ago' +%Y-%m-%d)" -X --format="JobID,JobName%24,Partition,State,Elapsed,AllocTRES%24" || true
echo ""
echo "=== GPU Nodes Overview (all_gpu.p & hfag.p) ==="
sinfo -p hfag.p,all_gpu.p -N -o "%10N %10P %8t %5c %8m %22G" || true

if [[ "${LOGS}" == "true" ]]; then
  echo ""
  echo "=== Latest Slurm Logs (${REPO}/outputs/slurm_logs) ==="
  for f in $(ls -t "${REPO}/outputs/slurm_logs"/slurm-*.out 2>/dev/null | head -n 4); do
    echo "--- ${f} ---"
    tail -n "${NLINES}" "${f}" || true
  done
fi
EOF
