#!/usr/bin/env python3
"""Uncertainty-Aware Community Tracking (UCT) experiments.

Synthetic dynamic SBM is the controlled object (known communities + change-points)
for measuring tracking accuracy, change-point detection, and -- the key claim --
whether the per-node membership uncertainty is CALIBRATED.  SocioPatterns contact
data gives real-network external validity.

Research questions:
  RQ1 (tracking): does temporal regularization (UCT) beat per-snapshot spectral
       clustering, static Louvain, and naive smoothing on noisy DSBM snapshots?
  RQ2 (calibration): does the per-node uncertainty rank the actually-misclassified
       nodes above the correct ones (AUROC > 0.5)?  Is it higher near change-points?
  RQ3 (use): does abstaining on the most-uncertain nodes lower retained error more
       than random abstention (a dominated risk--coverage curve)?
  RQ4 (change-points): how accurately is the community-structure change-point found
       as a function of change sharpness?
  RQ5 (theory): does the empirical embedding error stay within the Davis--Kahan bound
       across the noise sweep?

Deterministic (numpy default_rng, md5 string seeds), CPU-only.
Run: python3 run_main.py [--smoke]
"""
import os
import sys
import json
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from uct import data as D, tracker as TR, baselines as BL, metrics as M
from uct import embed as E, uncertainty as U
from uct.changepoint import cp_detection_metrics

_d = os.path.dirname(__file__)
RES = os.path.join(_d, "results") if os.path.isdir(os.path.join(_d, "results")) \
    else os.path.join(_d, "..", "results")

OMEGA = 1.0
K = 3
TRACKERS = ["static_louvain", "spectral_snapshot", "naive_smoothing"]  # vs UCT


def eval_partition_seed(dn, omega, B, seed):
    """One seed: run UCT + baselines on a fixed DSBM; return per-method metrics."""
    out = {}
    res = TR.track(dn.adj, K, omega=omega, B=B, seed=seed)
    nmi, ari = M.tracking_accuracy(res["labels"], dn.labels)
    stab = M.temporal_stability(res["labels"], dn.change_points)
    out["uct"] = {"nmi": nmi, "ari": ari, "stab": stab}
    # baselines
    for name in TRACKERS:
        lab = BL.TRACKERS[name](dn.adj, K, seed=seed)
        bn, ba = M.tracking_accuracy(lab, dn.labels)
        out[name] = {"nmi": bn, "ari": ba,
                     "stab": M.temporal_stability(lab, dn.change_points)}
    # calibration of each uncertainty estimator vs TRACKED labels' errors
    cal = {}
    for uname in ["unc_boot", "unc_dk", "unc"]:
        au, rho, npos, ntot = M.calibration_auroc(res[uname], res["labels"], dn.labels, K)
        cal[uname] = {"auroc": au, "spearman": rho, "n_err": npos, "n_tot": ntot}
    out["calibration"] = cal
    # uncertainty near change-points (combined)
    near, far = M.uncertainty_near_cp(res["unc"], dn.change_points, dn.T)
    out["unc_cp"] = {"near": near, "far": far}
    # risk-coverage (selective prediction) using combined uncertainty
    out["risk_coverage"] = M.risk_coverage(res["unc"], res["labels"], dn.labels, K, seed=seed)
    # change-point detection
    cpm = cp_detection_metrics(res["change_points"], dn.change_points, dn.T, tol=1)
    out["cpd"] = cpm
    return out


def agg(seed_dicts, path):
    """Aggregate a list of per-seed metric dicts at a leaf numeric `path` (tuple)."""
    vals = []
    for sd in seed_dicts:
        x = sd
        for p in path:
            x = x[p]
        if x == x:  # not nan
            vals.append(x)
    return M.mean_ci(vals) if vals else [float("nan")] * 3


def sweep_noise(seeds, omega, B, smoke):
    """RQ1+RQ2+RQ3: separation sweep r = p_in/p_out at fixed p_out, fixed change-pts."""
    p_out = 0.06
    seps = [2.0, 3.0] if smoke else [2.0, 2.5, 3.0, 4.0, 6.0]
    n = 90 if smoke else 120
    T = 8
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        per_seed = []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=0.3, seed=s)
            per_seed.append(eval_partition_seed(dn, omega, B, s))
        methods = ["uct"] + TRACKERS
        rec = {"sep": r, "p_in": p_in, "p_out": p_out, "n": n, "T": T,
               "nmi": {m: agg(per_seed, (m, "nmi")) for m in methods},
               "ari": {m: agg(per_seed, (m, "ari")) for m in methods},
               "stab": {m: agg(per_seed, (m, "stab")) for m in methods},
               "auroc": {u: agg(per_seed, ("calibration", u, "auroc"))
                         for u in ["unc_boot", "unc_dk", "unc"]},
               "spearman_unc": agg(per_seed, ("calibration", "unc", "spearman")),
               "unc_cp": {"near": agg(per_seed, ("unc_cp", "near")),
                          "far": agg(per_seed, ("unc_cp", "far"))},
               "rc": {kk: agg(per_seed, ("risk_coverage", kk))
                      for kk in ["cov_1.00", "cov_0.90", "cov_0.80", "cov_0.70",
                                 "random_cov_0.80", "aurc"]},
               }
        # paired significance: UCT NMI vs each baseline (per-seed pairing)
        uct_nmi = [sd["uct"]["nmi"] for sd in per_seed]
        uct_stab = [sd["uct"]["stab"] for sd in per_seed]
        rec["sig"] = {}
        rec["sig_stab"] = {}
        for m in TRACKERS:
            bvals = [sd[m]["nmi"] for sd in per_seed]
            stat, p, delta = M.paired_test(uct_nmi, bvals)
            rec["sig"][m] = {"p": p, "delta": delta}
            sv = [sd[m]["stab"] for sd in per_seed]
            _, ps, ds = M.paired_test(uct_stab, sv)
            rec["sig_stab"][m] = {"p": ps, "delta": ds}
        # paired significance: uncertainty-guided vs random abstention at cov 0.80
        guided = [sd["risk_coverage"]["cov_0.80"] for sd in per_seed]
        rand = [sd["risk_coverage"]["random_cov_0.80"] for sd in per_seed]
        st, p, delta = M.paired_test(guided, rand)
        rec["rc_sig"] = {"p": p, "delta": delta}
        rows[f"r{r}"] = rec
    return rows


def sweep_changepoint(seeds, omega, B, smoke):
    """RQ4: change-point sharpness sweep (fraction of nodes reassigned)."""
    fracs = [0.15, 0.40] if smoke else [0.10, 0.20, 0.30, 0.40, 0.50]
    p_in, p_out, n, T = 0.20, 0.06, 120, 10
    rows = {}
    for fr in fracs:
        per_seed = []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=T, p_in=p_in, p_out=p_out,
                             change_points=(3, 6), frac=fr, seed=s)
            res = TR.track(dn.adj, K, omega=omega, B=B, seed=s)
            cpm = cp_detection_metrics(res["change_points"], dn.change_points, dn.T, tol=1)
            near, far = M.uncertainty_near_cp(res["unc"], dn.change_points, dn.T)
            per_seed.append({"cpd": cpm, "near": near, "far": far})
        rows[f"f{fr}"] = {
            "frac": fr,
            "f1": agg(per_seed, ("cpd", "f1")),
            "precision": agg(per_seed, ("cpd", "precision")),
            "recall": agg(per_seed, ("cpd", "recall")),
            "unc_near": agg(per_seed, ("near",)),
            "unc_far": agg(per_seed, ("far",)),
        }
    return rows


def theory_check(seeds, smoke):
    """RQ5: empirical embedding subspace error vs Davis--Kahan bound across noise.

    For a single static snapshot we measure the realized sin-Theta distance between
    the estimated K-dim leading subspace and the population (true-block) subspace, and
    compare to the bound ||E|| / gap (Theorem 1).  The bound must dominate the realized
    error on every snapshot/seed.
    """
    seps = [2.0, 4.0] if smoke else [2.0, 3.0, 4.0, 6.0, 8.0]
    p_out, n = 0.06, 150
    rows = {}
    for r in seps:
        p_in = round(r * p_out, 4)
        realized, bounds, holds = [], [], []
        for s in seeds:
            dn = D.make_dsbm(n=n, K=K, T=1, p_in=p_in, p_out=p_out,
                             change_points=(), frac=0.0, seed=s)
            A = dn.adj[0]
            z = dn.labels[0]
            # population normalized adjacency from the TRUE block model
            P = U._fit_block_probs(A, z, K)  # MLE under true labels
            Pm = P[z][:, z]
            np.fill_diagonal(Pm, 0.0)
            from uct.embed import _normalized_adjacency, spectral_basis
            An = _normalized_adjacency(A)
            d = A.sum(1); ds = np.where(d > 0, d, 1.0); di = 1 / np.sqrt(ds)
            Pn = (Pm * di[:, None]) * di[None, :]
            np.fill_diagonal(Pn, 0.0)
            # leading-K subspaces of empirical (An) and population (Pn)
            _, Uhat = spectral_basis(A, K)
            wq, Vq = np.linalg.eigh(Pn)
            Q = Vq[:, np.argsort(-wq)[:K]]
            # sin-Theta = ||(I - Q Q^T) Uhat||_2
            proj = Uhat - Q @ (Q.T @ Uhat)
            sintheta = float(np.linalg.norm(proj, 2))
            E = An - Pn
            En = float(np.linalg.norm(E, 2))
            # gap of the POPULATION operator (the quantity the bound uses)
            wq_sorted = np.sort(wq)[::-1]
            gap = float(max(wq_sorted[K - 1] - wq_sorted[K], 1e-9))
            bound = min(En / gap, 1.0 * np.sqrt(2) * K)  # sin-Theta <= sqrt(2)||E||/gap, capped at sqrt(2K)
            bound = min(np.sqrt(2) * En / gap, np.sqrt(2 * K))
            realized.append(sintheta); bounds.append(bound)
            holds.append(1.0 if sintheta <= bound + 1e-9 else 0.0)
        rows[f"r{r}"] = {
            "sep": r,
            "realized": M.mean_ci(realized),
            "bound": M.mean_ci(bounds),
            "hold_rate": float(np.mean(holds)),
            "n_seeds": len(seeds),
        }
    return rows


def real_network(name, n_snapshots, B, smoke):
    """External validity: track communities on a SocioPatterns contact network.

    No ground truth -> report modularity of the tracked partition, mean uncertainty,
    and detected change-points (qualitative).  Compares UCT vs per-snapshot spectral.
    """
    import networkx as nx
    dn = D.load_sociopatterns(name=name, n_snapshots=n_snapshots, weight_threshold=1)
    res = TR.track(dn.adj, K, omega=OMEGA, B=B, seed=0)
    snap_lab = res["snap_labels"]

    def mean_modularity(labels):
        qs = []
        for t in range(dn.T):
            G = nx.from_numpy_array(dn.adj[t])
            comms = [set(np.where(labels[t] == k)[0]) for k in range(K)]
            comms = [c for c in comms if c]
            try:
                qs.append(nx.community.modularity(G, comms))
            except Exception:
                qs.append(float("nan"))
        return float(np.nanmean(qs))

    return {
        "name": dn.name,
        "n": dn.n, "T": dn.T,
        "span_hours": dn.meta["span_hours"],
        "q_uct": mean_modularity(res["labels"]),
        "q_snapshot": mean_modularity(snap_lab),
        "mean_unc": float(res["unc"].mean()),
        "change_points": res["change_points"],
        "cp_score": [round(float(x), 4) for x in res["cp_score"]],
    }


def main():
    os.makedirs(RES, exist_ok=True)
    smoke = "--smoke" in sys.argv
    seeds = list(range(3)) if smoke else list(range(8))
    B = 20 if smoke else 60
    t0 = time.time()
    print(f"[run] smoke={smoke} seeds={seeds} B={B}", flush=True)

    out = {"config": {"K": K, "omega": OMEGA, "B": B, "seeds": seeds, "smoke": smoke}}

    print("[1/5] noise sweep ...", flush=True)
    out["noise"] = sweep_noise(seeds, OMEGA, B, smoke)
    for k, v in out["noise"].items():
        print(f"   r={v['sep']}: UCT NMI {v['nmi']['uct'][0]:.3f} "
              f"snap {v['nmi']['spectral_snapshot'][0]:.3f}  "
              f"AUROC(unc) {v['auroc']['unc'][0]:.3f}  "
              f"RC guided {v['rc']['cov_0.80'][0]:.3f} vs rand {v['rc']['random_cov_0.80'][0]:.3f}",
              flush=True)

    print("[2/5] change-point sweep ...", flush=True)
    out["cpsweep"] = sweep_changepoint(seeds, OMEGA, B, smoke)
    for k, v in out["cpsweep"].items():
        print(f"   frac={v['frac']}: CPD F1 {v['f1'][0]:.2f}  unc near {v['unc_near'][0]:.3f} "
              f"far {v['unc_far'][0]:.3f}", flush=True)

    print("[3/5] theory (Davis-Kahan) check ...", flush=True)
    out["theory"] = theory_check(seeds, smoke)
    for k, v in out["theory"].items():
        print(f"   r={v['sep']}: realized {v['realized'][0]:.3f} <= bound {v['bound'][0]:.3f}  "
              f"hold {v['hold_rate']*100:.0f}%", flush=True)

    print("[4/5] real networks ...", flush=True)
    nsnap = 8 if smoke else 12
    out["real"] = {}
    nets = ["hypertext"] if smoke else ["hypertext", "infectious"]
    for net in nets:
        out["real"][net] = real_network(net, nsnap, B, smoke)
        rv = out["real"][net]
        print(f"   {rv['name']}: n={rv['n']} T={rv['T']}  Q_uct {rv['q_uct']:.3f} "
              f"Q_snap {rv['q_snapshot']:.3f}  cps {rv['change_points']}", flush=True)

    fn = "main_smoke.json" if smoke else "main.json"
    json.dump(out, open(os.path.join(RES, fn), "w"), indent=2)
    print(f"[done] {(time.time()-t0)/60:.1f} min -> results/{fn}", flush=True)


if __name__ == "__main__":
    main()
