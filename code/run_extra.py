#!/usr/bin/env python3
"""Revision experiments for the Stanford-1 review (real, measured, deterministic).

Beyond run_main.py / run_conformal.py:
  scaling        : per-snapshot wall-clock of the dense vs sparse leading-K embedding
                   as n grows on SPARSE (fixed-degree) graphs (Q4 scalability/"fast").
  omega_sens     : tracking NMI vs the smoothing strength omega at a fixed noisy
                   separation (Q3 sensitivity).
  k_sens         : change-point F1 vs the MAD threshold k (Q3 sensitivity).
  dcsbm          : DK-uncertainty calibration AUROC on a degree-corrected SBM (Q7).
  multilayer     : tracking NMI of UnCert vs a multilayer-modularity baseline (Q6).
  conformal_leak : split-conformal coverage with TRAIN-ONLY centroids (Q2 leakage).
  real_decomp    : real-data uncertainty decomposed into radius R and margin m (Q8).

Run: python3 run_extra.py [--smoke]
"""
import os
import sys
import json
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from uct import data as D, tracker as TR, metrics as M, embed as E
from uct import extra as X
from uct import conformal as C
from uct.changepoint import detect_change_points, cp_detection_metrics
from sklearn.metrics import roc_auc_score

_d = os.path.dirname(__file__)
RES = os.path.join(_d, "results") if os.path.isdir(os.path.join(_d, "results")) \
    else os.path.join(_d, "..", "results")
K = 3


def _sparse_dsbm(n, K, T, r, avg_deg, seed, change_points=(), frac=0.0):
    """DSBM at fixed expected degree avg_deg (so the graph stays SPARSE as n grows)."""
    p_out = avg_deg * K / (n * (r + K - 1))
    p_in = r * p_out
    return D.make_dsbm(n=n, K=K, T=T, p_in=round(p_in, 6), p_out=round(p_out, 6),
                       change_points=change_points, frac=frac, seed=seed)


def scaling(seeds, smoke):
    ns = [120, 300, 600] if smoke else [120, 300, 600, 1200, 2400]
    T, avg_deg, r = 6, 12.0, 4.0
    rows = {}
    for n in ns:
        td, ts = [], []
        for s in seeds:
            dn = _sparse_dsbm(n, K, T, r, avg_deg, s)
            t0 = time.perf_counter()
            for A in dn.adj:
                E.spectral_basis(A, K)
            td.append((time.perf_counter() - t0) / T * 1000.0)
            t0 = time.perf_counter()
            for A in dn.adj:
                X.sparse_spectral_basis(A, K)
            ts.append((time.perf_counter() - t0) / T * 1000.0)
        rows[f"n{n}"] = {"n": n, "avg_deg": avg_deg,
                         "dense_ms": M.mean_ci(td), "sparse_ms": M.mean_ci(ts),
                         "speedup": float(np.mean(td) / max(np.mean(ts), 1e-9))}
        print(f"   n={n}: dense {np.mean(td):.1f}ms sparse {np.mean(ts):.1f}ms "
              f"(x{np.mean(td)/max(np.mean(ts),1e-9):.1f})", flush=True)
    return rows


def omega_sens(seeds, smoke):
    omegas = [0.0, 1.0, 4.0] if smoke else [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    r, p_out, n, T = 3.0, 0.06, 120, 8
    p_in = round(r * p_out, 4)
    rows = {}
    for om in omegas:
        nmis = []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            res = TR.track(dn.adj, K, omega=om, B=0, seed=s)
            nmi, _ = M.tracking_accuracy(res["labels"], dn.labels)
            nmis.append(nmi)
        rows[f"om{om}"] = {"omega": om, "nmi": M.mean_ci(nmis)}
        print(f"   omega={om}: NMI {np.mean(nmis):.3f}", flush=True)
    return rows


def k_sens(seeds, smoke):
    ks = [2.0, 3.0] if smoke else [2.0, 2.5, 3.0, 3.5, 4.0]
    p_in, p_out, n, T, frac = 0.20, 0.06, 120, 10, 0.3
    rows = {}
    tracked = []
    for s in seeds:
        dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                         change_points=(3, 6), frac=frac, seed=s)
        res = TR.track(dn.adj, K, omega=1.0, B=0, seed=s)
        tracked.append((res["labels"], dn.change_points, dn.T))
    for kk in ks:
        f1s = []
        for labels, true_cps, T_ in tracked:
            _, cps = detect_change_points(labels, k_mad=kk)
            m = cp_detection_metrics(cps, true_cps, T_, tol=1)
            f1s.append(m["f1"])
        rows[f"k{kk}"] = {"k": kk, "f1": M.mean_ci(f1s)}
        print(f"   k={kk}: CPD F1 {np.mean(f1s):.3f}", flush=True)
    return rows


def dcsbm(seeds, smoke):
    seps = [2.0, 4.0] if smoke else [2.0, 3.0, 4.0, 6.0]
    p_out, n, T = 0.06, 120, 8
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        aurocs, nmis = [], []
        for s in seeds:
            dn = X.make_dc_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                                change_points=(3, 6), frac=0.3, seed=s)
            res = TR.track(dn.adj, K, omega=1.0, B=0, seed=s)
            au, _, npos, _ = M.calibration_auroc(res["unc_dk"], res["labels"], dn.labels, K)
            nmi, _ = M.tracking_accuracy(res["labels"], dn.labels)
            if au == au:
                aurocs.append(au)
            nmis.append(nmi)
        rows[f"r{r}"] = {"sep": r, "auroc_dk": M.mean_ci(aurocs) if aurocs else [float("nan")] * 3,
                         "nmi": M.mean_ci(nmis)}
        print(f"   DC-SBM r={r}: AUROC(DK) {np.mean(aurocs) if aurocs else float('nan'):.3f} "
              f"NMI {np.mean(nmis):.3f}", flush=True)
    return rows


def multilayer(seeds, smoke):
    seps = [2.0, 3.0] if smoke else [2.0, 2.5, 3.0, 4.0, 6.0]
    p_out, n, T = 0.06, 120, 8
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        uct, ml, gammas = [], [], []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            res = TR.track(dn.adj, K, omega=1.0, B=0, seed=s)
            un, _ = M.tracking_accuracy(res["labels"], dn.labels)
            mlab, gamma = X.multilayer_modularity(dn.adj, K, omega_inter=1.0, seed=s)
            mn, _ = M.tracking_accuracy(mlab, dn.labels)
            uct.append(un); ml.append(mn); gammas.append(gamma)
        _, p, delta = M.paired_test(uct, ml)
        rows[f"r{r}"] = {"sep": r, "nmi_uct": M.mean_ci(uct),
                         "nmi_multilayer": M.mean_ci(ml), "p": p, "delta": delta,
                         "gamma": float(np.mean(gammas))}
        print(f"   r={r}: UnCert {np.mean(uct):.3f} vs Multilayer {np.mean(ml):.3f} "
              f"(p={p:.3f})", flush=True)
    return rows


def conformal_leak(seeds, smoke):
    seps = [2.0, 6.0] if smoke else [2.0, 2.5, 3.0, 4.0, 6.0]
    p_out, n, T, alpha = 0.06, 120, 8, 0.10
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        cov, sz = [], []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            res = X.conformal_3way(dn.adj, dn.labels, K=K, alpha=alpha, seed=s)
            cov.append(res["coverage"]); sz.append(res["set_size"])
        rows[f"r{r}"] = {"sep": r, "alpha": alpha, "target": round(1 - alpha, 3),
                         "coverage": M.mean_ci(cov), "set_size": M.mean_ci(sz)}
        print(f"   r={r}: train-only-centroid coverage {np.mean(cov):.3f} "
              f"size {np.mean(sz):.2f}", flush=True)
    return rows


def estimator_sens(seeds, smoke):
    """Q1: bias of the plug-in radius. ||E||_est (from clustered labels) vs ||E||_oracle
    (from true labels) across separations -- largest near the detectability boundary."""
    seps = [2.0, 4.0] if smoke else [2.0, 2.5, 3.0, 4.0, 6.0]
    p_out, n, T = 0.06, 120, 8
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        ratios = []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            ratios.append(X.estimator_bias(dn.adj, dn.labels, K))
        rows[f"r{r}"] = {"sep": r, "ratio": M.mean_ci(ratios)}
        print(f"   r={r}: ||E||_est/||E||_oracle = {np.mean(ratios):.3f}", flush=True)
    return rows


def k_misspec(seeds, smoke):
    """Q2: tracking + calibration when the number of communities K is mis-set. True K=3."""
    Ks = [2, 3, 4] if smoke else [2, 3, 4, 5]
    p_in, p_out, n, T = 0.18, 0.06, 120, 8   # r=3, recoverable-but-noisy
    rows = {}
    for ku in Ks:
        nmis, aurocs = [], []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=3, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            res = TR.track(dn.adj, ku, omega=1.0, B=0, seed=s)
            nmi, _ = M.tracking_accuracy(res["labels"], dn.labels)
            u, e = [], []
            for t in range(dn.T):
                u.append(res["unc_dk"][t]); e.append(X.majority_error(res["labels"][t], dn.labels[t]))
            u = np.concatenate(u); e = np.concatenate(e)
            if 0 < e.sum() < len(e):
                aurocs.append(float(roc_auc_score(e, u)))
            nmis.append(nmi)
        rows[f"K{ku}"] = {"K": ku, "true_K": 3, "nmi": M.mean_ci(nmis),
                          "auroc": M.mean_ci(aurocs) if aurocs else [float("nan")] * 3}
        print(f"   K={ku} (true 3): NMI {np.mean(nmis):.3f}  AUROC "
              f"{np.mean(aurocs) if aurocs else float('nan'):.3f}", flush=True)
    return rows


def conformal_dcsbm(seeds, smoke):
    """Q4: split-conformal COVERAGE (not just AUROC) on a degree-corrected SBM."""
    seps = [2.0, 6.0] if smoke else [2.0, 2.5, 3.0, 4.0, 6.0]
    p_out, n, T, alpha = 0.06, 120, 8, 0.10
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        cov, sz = [], []
        for s in seeds:
            dn = X.make_dc_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                                change_points=(3, 6), frac=0.3, seed=s)
            res = C.conformal_coverage(dn.adj, dn.labels, K=K, alpha=alpha, seed=s)
            cov.append(res["coverage"]); sz.append(res["set_size"])
        rows[f"r{r}"] = {"sep": r, "alpha": alpha, "target": round(1 - alpha, 3),
                         "coverage": M.mean_ci(cov), "set_size": M.mean_ci(sz)}
        print(f"   DC-SBM r={r}: coverage {np.mean(cov):.3f} size {np.mean(sz):.2f}",
              flush=True)
    return rows


def calibration_scale(seeds, smoke):
    """Q8: calibration (AUROC) + tracking (NMI) on larger, sparse graphs (fixed degree)."""
    ns = [300, 600] if smoke else [300, 600, 1200, 2400]
    T, avg_deg, r = 8, 14.0, 4.0
    rows = {}
    for n in ns:
        aurocs, nmis = [], []
        for s in seeds:
            dn = _sparse_dsbm(n, K, T, r, avg_deg, s, change_points=(3, 6), frac=0.3)
            res = TR.track(dn.adj, K, omega=1.0, B=0, seed=s)
            au, _, npos, _ = M.calibration_auroc(res["unc_dk"], res["labels"], dn.labels, K)
            nmi, _ = M.tracking_accuracy(res["labels"], dn.labels)
            if au == au:
                aurocs.append(au)
            nmis.append(nmi)
        rows[f"n{n}"] = {"n": n, "avg_deg": avg_deg,
                         "auroc": M.mean_ci(aurocs) if aurocs else [float("nan")] * 3,
                         "nmi": M.mean_ci(nmis)}
        print(f"   n={n} (deg~{avg_deg:.0f}): AUROC {np.mean(aurocs) if aurocs else float('nan'):.3f} "
              f"NMI {np.mean(nmis):.3f}", flush=True)
    return rows


def uase(seeds, smoke):
    """Q3/baselines: tracking NMI of UnCert vs the UASE dynamic spectral embedding."""
    seps = [2.0, 3.0] if smoke else [2.0, 2.5, 3.0, 4.0, 6.0]
    p_out, n, T = 0.06, 120, 8
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        uct, ua = [], []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            res = TR.track(dn.adj, K, omega=1.0, B=0, seed=s)
            un, _ = M.tracking_accuracy(res["labels"], dn.labels)
            ul, _ = M.tracking_accuracy(X.uase_track(dn.adj, K, seed=s), dn.labels)
            uct.append(un); ua.append(ul)
        _, p, delta = M.paired_test(uct, ua)
        rows[f"r{r}"] = {"sep": r, "nmi_uct": M.mean_ci(uct),
                         "nmi_uase": M.mean_ci(ua), "p": p, "delta": delta}
        print(f"   r={r}: UnCert {np.mean(uct):.3f} vs UASE {np.mean(ua):.3f} (p={p:.3f})",
              flush=True)
    return rows


def smoothing_gap(seeds, smoke):
    """Corroborate the smoothing-bridge proposition: mean relative ||Y_t-U_t|| (the
    additive term V_t) at a noisy-recoverable r=3 and a clean r=6, omega=1."""
    p_out, n, T = 0.06, 120, 8
    rows = {}
    for r in [3.0, 6.0]:
        p_in = round(r * p_out, 4)
        gs = []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            gs.append(X.smoothing_gap(dn.adj, K, omega=1.0))
        rows[f"r{r}"] = {"sep": r, "V": M.mean_ci(gs)}
        print(f"   r={r}: mean relative ||Y-U|| = {np.mean(gs):.3f}", flush=True)
    return rows


def real_decomp(smoke):
    nets = ["hypertext"] if smoke else ["hypertext", "infectious"]
    name_map = {"hypertext": "Hypertext'09", "infectious": "Infectious"}
    rows = {}
    for net in nets:
        dn = D.load_sociopatterns(name=net, n_snapshots=12, weight_threshold=1)
        ds = [X.uncertainty_decomposition(A, K) for A in dn.adj]
        med = lambda key: float(np.nanmedian([d[key] for d in ds]))
        mean = lambda key: float(np.nanmean([d[key] for d in ds]))
        rows[net] = {"name": name_map.get(net, net), "n": dn.n, "T": dn.T,
                     "mean_unc": mean("mean_unc"), "med_radius": med("radius"),
                     "mean_margin": mean("mean_margin"), "med_eigengap": med("eigengap"),
                     "mean_pert": mean("pert_norm")}
        print(f"   {name_map.get(net,net)}: u={rows[net]['mean_unc']:.3f} "
              f"medR={rows[net]['med_radius']:.2f} m={rows[net]['mean_margin']:.3f} "
              f"medgap={rows[net]['med_eigengap']:.3f} ||E||={rows[net]['mean_pert']:.2f}",
              flush=True)
    return rows


def main():
    os.makedirs(RES, exist_ok=True)
    smoke = "--smoke" in sys.argv
    seeds = list(range(2)) if smoke else list(range(8))
    sc_seeds = list(range(2)) if smoke else list(range(3))  # scaling: fewer seeds (timing)
    t0 = time.time()
    print(f"[run_extra] smoke={smoke} seeds={seeds}", flush=True)
    out = {"config": {"K": K, "seeds": seeds, "smoke": smoke}}
    print("[1/7] scalability (dense vs sparse eigensolver) ...", flush=True)
    out["scaling"] = scaling(sc_seeds, smoke)
    print("[2/7] omega sensitivity ...", flush=True)
    out["omega_sens"] = omega_sens(seeds, smoke)
    print("[3/7] change-point k sensitivity ...", flush=True)
    out["k_sens"] = k_sens(seeds, smoke)
    print("[4/7] degree-corrected SBM calibration ...", flush=True)
    out["dcsbm"] = dcsbm(seeds, smoke)
    print("[5/7] multilayer-modularity baseline ...", flush=True)
    out["multilayer"] = multilayer(seeds, smoke)
    print("[6/7] leakage-controlled conformal ...", flush=True)
    out["conformal_leak"] = conformal_leak(seeds, smoke)
    print("[7/13] real-data uncertainty decomposition ...", flush=True)
    out["real_decomp"] = real_decomp(smoke)
    print("[8/13] smoothing-bridge corroboration ...", flush=True)
    out["smoothing_gap"] = smoothing_gap(seeds, smoke)
    print("[9/13] estimator bias (||E||_est vs oracle) ...", flush=True)
    out["estimator_sens"] = estimator_sens(seeds, smoke)
    print("[10/13] K misspecification ...", flush=True)
    out["k_misspec"] = k_misspec(seeds, smoke)
    print("[11/13] conformal coverage on degree-corrected SBM ...", flush=True)
    out["conformal_dcsbm"] = conformal_dcsbm(seeds, smoke)
    print("[12/13] calibration at scale (larger sparse graphs) ...", flush=True)
    out["calibration_scale"] = calibration_scale(sc_seeds, smoke)
    print("[13/13] UASE dynamic spectral baseline ...", flush=True)
    out["uase"] = uase(seeds, smoke)
    fn = "extra_smoke.json" if smoke else "extra.json"
    json.dump(out, open(os.path.join(RES, fn), "w"), indent=2)
    print(f"[done] {(time.time()-t0)/60:.1f} min -> results/{fn}", flush=True)


if __name__ == "__main__":
    main()
