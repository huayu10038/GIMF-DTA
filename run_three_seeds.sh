#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${GIMF_PYTHON:-python}" -u run_three_seeds.py "$@"
