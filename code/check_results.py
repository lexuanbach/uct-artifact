#!/usr/bin/env python3
"""Numeric consistency check (tables == JSON).

Regenerates every table/figure from the results JSONs (results/main.json,
results/extra.json, results/conformal.json) and confirms the shipped
results/rendered_tables/*.tex are reproduced byte-for-byte. Run this AFTER
run_full.sh to verify that every number the paper reports comes from a script and
matches the archived results. Exit 0 iff every rendered table reproduces exactly.
"""
import os
import sys
import shutil
import tempfile
import filecmp
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REND = os.path.join(HERE, "results", "rendered_tables")


def main():
    if not os.path.isdir(REND):
        print("FAIL: results/rendered_tables missing; run run_full.sh first")
        return 1
    tex = [f for f in os.listdir(REND) if f.endswith(".tex")]
    if not tex:
        print("FAIL: no rendered tables found")
        return 1
    snap = tempfile.mkdtemp()
    for f in tex:
        shutil.copy(os.path.join(REND, f), os.path.join(snap, f))
    # regenerate in place from the results JSONs
    subprocess.run([sys.executable, os.path.join(HERE, "scripts", "make_tables.py")],
                   check=True, cwd=HERE, stdout=subprocess.DEVNULL)
    bad = []
    for f in tex:
        a, b = os.path.join(snap, f), os.path.join(REND, f)
        if not os.path.exists(b) or not filecmp.cmp(a, b, shallow=False):
            bad.append(f)
    shutil.rmtree(snap, ignore_errors=True)
    if bad:
        print("FAIL: rendered tables differ from a fresh regeneration "
              "(manuscript != results JSON):", ", ".join(sorted(bad)))
        return 1
    print(f"OK: all {len(tex)} rendered tables reproduce from the results JSONs "
          "(tables == JSON).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
