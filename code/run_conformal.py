#!/usr/bin/env python3
"""Conformal coverage (Paper 15 -> TKDE): split-conformal community prediction sets give a
finite-sample MARGINAL COVERAGE guarantee on top of the one-sided Davis-Kahan radius (closing the
"no finite-sample coverage" reviewer concern). Mirrors run_main.sweep_noise's DSBM separation sweep
(K=3, n=120, T=8, p_out=0.06, change-pts (3,6), frac 0.3) across alpha in {0.05,0.10,0.20}, 5 seeds.
Shows (i) empirical coverage tracks nominal 1-alpha at EVERY separation (distribution-free), and
(ii) the conformal SET SIZE grows as the SBM nears its detectability threshold -- a calibrated
ambiguity readout -- while coverage stays valid. Emits results/conformal.json. CPU-only, deterministic.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from uct import data as D, conformal as C

_d = os.path.dirname(__file__)
RES = os.path.join(_d, "results") if os.path.isdir(os.path.join(_d, "results")) else os.path.join(_d, "..", "results")
K, N, T, P_OUT = 3, 120, 8, 0.06
SEPS = [2.0, 2.5, 3.0, 4.0, 6.0]
ALPHAS = [0.05, 0.10, 0.20]
SEEDS = [0, 1, 2, 3, 4]


def mean_ci(xs):
    a = np.asarray(xs, float); m = float(a.mean())
    h = float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return [m, h]


def main():
    smoke = "--smoke" in sys.argv
    seps = [2.0, 6.0] if smoke else SEPS
    alphas = [0.10] if smoke else ALPHAS
    seeds = [0, 1] if smoke else SEEDS
    out = {"config": {"K": K, "n": N, "T": T, "p_out": P_OUT, "seps": seps, "alphas": alphas, "seeds": seeds}, "sweep": []}
    t0 = time.time()
    for r in seps:
        p_in = round(r * P_OUT, 4)
        row = {"sep": r, "p_in": p_in, "p_out": P_OUT, "by_alpha": {}}
        for alpha in alphas:
            cov, sz = [], []
            for s in seeds:
                dn = D.make_dsbm(n=N, K=K, T=T, p_in=p_in, p_out=P_OUT, change_points=(3, 6), frac=0.3, seed=s)
                res = C.conformal_coverage(dn.adj, dn.labels, K=K, alpha=alpha, seed=s)
                cov.append(res["coverage"]); sz.append(res["set_size"])
            row["by_alpha"][str(alpha)] = {"target": round(1 - alpha, 3), "coverage": mean_ci(cov), "set_size": mean_ci(sz)}
        out["sweep"].append(row)
        a = row["by_alpha"][str(alphas[0] if 0.1 not in alphas else 0.1)]
        print(f"[sep={r}] p_in={p_in}: cov@{1-(0.1 if 0.1 in alphas else alphas[0]):.2f}={a['coverage'][0]:.3f} set_size={a['set_size'][0]:.2f}", flush=True)
    out["secs"] = time.time() - t0
    os.makedirs(RES, exist_ok=True)
    fn = os.path.join(RES, "conformal_smoke.json" if smoke else "conformal.json")
    json.dump(out, open(fn, "w"), indent=2)
    print(f"wrote {fn} in {out['secs']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
