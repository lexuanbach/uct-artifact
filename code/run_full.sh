#!/usr/bin/env bash
# Full reproduction (~5-8 min on a laptop CPU): regenerates results/main.json,
# results/conformal.json and results/extra.json over 8 seeds, re-renders every table and
# figure the paper's numbers depend on, runs the unit tests, and verifies tables == JSON.
set -euo pipefail
cd "$(dirname "$0")"
echo "[full] main pipeline (8 seeds) ..."
python3 run_main.py
echo "[full] conformal coverage ..."
python3 run_conformal.py
echo "[full] revision experiments (scaling, sensitivity, DC-SBM, multilayer, conformal-leak, decomposition) ..."
python3 run_extra.py
echo "[full] rendering all manuscript tables and figures ..."
python3 scripts/make_tables.py
echo "[full] unit tests ..."
python3 -m pytest tests/ -q
echo "[full] numeric consistency check (tables == JSON) ..."
python3 check_results.py
echo "[full] done. results/{main,conformal,extra}.json + results/rendered_tables/ regenerated and verified."
