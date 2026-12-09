#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/outputs/iti96_win_20261209"
py="${TDMR_PYTHON:-$HOME/work/TDMR_TSHI/.venv/bin/python}"
if [[ ! -x "$py" ]]; then py=python3; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-status}" in
  check) exec "$py" "$here/run.py" check ;;
  start) mkdir -p "$out"; exec "$py" "$here/run.py" run --output "$out" >>"$out/run.log" 2>&1 ;;
  status) exec "$py" "$here/report.py" "$out" ;;
  *) printf 'Use check | start | status\n' >&2; exit 2 ;;
esac
