# Reproducing UCT on Code Ocean

Capsule for **"Calibrated Per-Node Uncertainty for Spectral Community Tracking in
Temporal Networks"** (submitted to IEEE Transactions on Network Science and
Engineering, T-NSE).

## Capsule layout
```
code/         all source: uct/ package, run_*.py drivers, scripts/, tests/, check_results.py,
              the bundled data/ (code/data/sociopatterns), and the `run` entry point
data/         README for the optional Code Ocean data-asset workflow (the data is bundled
              in code/data/ so the capsule is self-contained either way)
environment/  Dockerfile (Code Ocean Python base + numpy/scipy/scikit-learn/networkx/pytest)
results/      reference outputs: main.json, conformal.json, extra.json, PROVENANCE.json,
              and rendered_tables/ (every manuscript table/figure); a run refreshes these
metadata/     capsule metadata
```

## How the reproducible run works
Code Ocean executes `code/run`. It:
1. bridges the data — uses the bundled `code/data/sociopatterns`, or an attached
   `/data` asset if you prefer the data-asset workflow;
2. runs the pipeline (pure-Python, CPU-only: numpy / scipy / scikit-learn / networkx);
3. renders every LaTeX table and figure from the result JSONs into
   `results/rendered_tables/`, and (in full mode) verifies **tables == JSON** with
   `check_results.py` — the single-source-of-truth guarantee;
4. copies everything under `code/results` to `/results` for Code Ocean to capture.

### Run modes (set the `UCT_MODE` environment variable)
- `UCT_MODE=smoke` — ~30 s: reduced pipeline (`run_main.py --smoke`), table rendering
  from the archived results, and the unit tests. Use this to confirm the environment.
- `UCT_MODE=full` *(default)* — ~5–8 min on a laptop CPU: regenerates every
  `results/*.json` behind the paper's tables and figures over 8 seeds
  (`run_main.py`, `run_conformal.py`, `run_extra.py`), re-renders all tables/figures,
  runs the unit tests, and runs `check_results.py`.

## What the artifact establishes (and what it does not)
- The per-node uncertainty is a **one-sided** Davis–Kahan stability score — a small
  score means a stable assignment. It is **not** a per-node misclassification
  probability.
- "Calibrated" here is the **ranking** sense: the score's AUROC for
  "uncertain ⇒ wrong" rises with block separation. This is measured on the **synthetic
  DSBM**, where ground-truth communities exist.
- A **separate** split-conformal layer (`run_conformal.py`) provides the finite-sample,
  distribution-free **coverage** statement; it is distinct from the DK radius.
- The two real **SocioPatterns** networks are a **qualitative external-validity**
  demonstration. They have no ground-truth communities, so they do **not** test
  calibration.

## Headline numbers to check (synthetic DSBM, 8 seeds; see `results/main.json`)
- Tracking NMI, UCT vs per-snapshot spectral: **0.761** vs 0.499 at r=3, **0.972** vs
  0.888 at r=4 (both p<0.01 paired).
- Calibration AUROC (DK, uncertain ⇒ wrong): **0.653 → 0.978** from r=3 to r=6; degrades
  to ~chance (≈0.52) below the detectability threshold (r ≤ 2.5).
- Uncertainty-guided abstention beats random (e.g. 0.056 vs 0.068 retained error at r=3).
- Change-point detection F1 = **1.00** once ≥20% of nodes move; DK bound holds on
  **100%** of snapshots/seeds.

## Operating boundary (reported, not hidden)
Below the SBM detectability threshold (r ≤ 2.5) no method recovers the partition and the
uncertainty degrades to chance; at that boundary a more aggressively smoothing baseline
can beat UCT on *raw* NMI. UCT is a principled spectral tracker with calibrated
uncertainty for the recoverable-but-noisy regime, not a universal tracker.

## Determinism
All randomness flows from `numpy.random.default_rng` seeded by integers; string keys are
hashed with `hashlib.md5` (never Python `hash()`). Eigenvector signs use a deterministic
convention. Re-running in a fresh process reproduces identical numbers; the result JSONs
are byte-stable. See `results/PROVENANCE.json`.

## Running locally (outside Code Ocean)
```bash
cd code
pip install numpy scipy scikit-learn networkx pytest
UCT_MODE=smoke bash run        # or UCT_MODE=full bash run
```
The drivers also run directly (`bash run_full.sh`, `bash run_smoke.sh`); they find the
bundled `code/data/sociopatterns` via the package-relative path.
