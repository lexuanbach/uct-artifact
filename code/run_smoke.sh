#!/usr/bin/env bash
# Fast smoke run (~30 s): a reduced sweep that exercises the whole pipeline and
# writes results/main_smoke.json (does NOT overwrite the archived results/main.json).
set -euo pipefail
cd "$(dirname "$0")"
echo "[smoke] running reduced UCT pipeline ..."
python3 run_main.py --smoke
echo "[smoke] rendering tables from the archived full results ..."
python3 scripts/make_tables.py
echo "[smoke] done. See results/main_smoke.json and results/rendered_tables/."
