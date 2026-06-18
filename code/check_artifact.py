#!/usr/bin/env python3
"""Validate the self-contained UCT artifact: required package, driver, scripts, tests,
SocioPatterns data, and result manifest present; no manuscript LaTeX/PDF build files
leaked in (results/ and __pycache__ skipped).
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FORBIDDEN_SUFFIXES = {".tex", ".bbl", ".blg", ".aux", ".fls", ".fdb_latexmk",
                      ".synctex.gz", ".out", ".pdf"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache",
             ".mypy_cache", ".ruff_cache", "results", "figures", "cache"}

REQUIRED = [
    "README.md", "REPRODUCE.md", "Dockerfile", "pyproject.toml",
    "requirements.lock", "check_artifact.py", "run_smoke.sh", "run_full.sh",
    "run_main.py",
    "uct", "uct/__init__.py", "uct/data.py", "uct/embed.py", "uct/uncertainty.py",
    "uct/tracker.py", "uct/changepoint.py", "uct/baselines.py", "uct/metrics.py",
    "scripts", "scripts/make_tables.py", "tests", "tests/test_uct.py",
    "data", "data/sociopatterns", "results",
]


def main() -> int:
    errors: list[str] = []
    for rel in REQUIRED:
        if not (ROOT / rel).exists():
            errors.append(f"missing required artifact path: {rel}")
    if not (ROOT / "results" / "main.json").exists():
        errors.append("missing result JSON: results/main.json")
    for net in ("hypertext", "infectious"):
        p = ROOT / "data" / "sociopatterns" / f"sociopatterns-{net}" / f"out.sociopatterns-{net}"
        if not p.exists():
            errors.append(f"missing bundled SocioPatterns network: {p.relative_to(ROOT)}")
    for path in ROOT.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.name.endswith(".synctex.gz") or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden manuscript/build file in artifact: {rel}")
    if errors:
        print("artifact check: fail", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("artifact check: pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
