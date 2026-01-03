#!/usr/bin/env sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
python "$ROOT/scripts/compare_coverage.py"

echo "Selected tests in build/selected_tests.json"
