"""Split-conformal coverage for spectral community membership (Paper 15, the TKDE lift).

The Davis--Kahan radius (Thm 1) is a deterministic, ONE-SIDED confidence radius: it bounds how far
the embedding subspace can move but is not a coverage probability -- the residual reviewer concern
("no finite-sample coverage"). Here we turn the same per-node spectral geometry into a FINITE-SAMPLE
marginal coverage guarantee via split-conformal prediction. Per snapshot, the embedding yields K
community centroids; the nonconformity of node i to community c is the embedding distance
d(i,c)=||Un_i - cent_c||. Splitting the labelled nodes into calibration/test and thresholding at the
standard split-conformal order statistic tau (Vovk; Lei et al. 2018) gives per-node prediction sets
C(i)={c: d(i,c) <= tau} that contain the true community with probability >= 1-alpha (Prop.,
finite-sample, under within-snapshot exchangeability of nodes -- which the symmetric block model
provides). Set SIZE is a calibrated ambiguity readout that tracks the DK radius. Reuses paper 08's
split_quantile verbatim. CPU-only, deterministic.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from .embed import spectral_basis, _cluster_rows
from .uncertainty import davis_kahan_radius


def split_quantile(cal_nc, alpha):
    """Split-conformal threshold = k-th smallest calibration score, k=ceil((n+1)(1-alpha)).
    Identical order statistic to paper 08's conformal (the tight 1-alpha bracket); +inf when too
    few calibration points (set = all communities), which is what the guarantee requires."""
    nc = np.sort(np.asarray(cal_nc, float))
    n = len(nc)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(nc[k - 1]) if k <= n else np.inf


def _embed_dist(A, K):
    """(Un, cluster_ids, D[n,Kc]): L2-normalized embedding rows, k-means cluster ids, and the
    per-node distance to each cluster centroid -- the conformal nonconformity scores."""
    _, U = spectral_basis(A, K)
    lab = _cluster_rows(U, K, seed=0)
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Un = U / np.where(norms > 0, norms, 1.0)
    Kc = int(lab.max()) + 1
    cents = np.zeros((Kc, U.shape[1]))
    for k in range(Kc):
        rows = Un[lab == k]
        cents[k] = rows.mean(0) if len(rows) else 0.0
    D = np.linalg.norm(Un[:, None, :] - cents[None, :, :], axis=2)
    return Un, lab, D


def _align(lab, true, K):
    """Hungarian map cluster-id -> true-community-id (max label overlap)."""
    M = np.zeros((K, K))
    for a in range(K):
        ia = (true == a)
        for b in range(K):
            M[a, b] = np.sum(ia & (lab == b))
    row, col = linear_sum_assignment(-M)
    return {c: r for r, c in zip(row, col)}          # cluster c -> true r


def conformal_snapshot(A, true, K, alpha, rng, cal_frac=0.5):
    """One snapshot: split-conformal community sets. Returns (covered, set_size, dk_unc) over the
    held-out test nodes."""
    true = np.asarray(true)
    n = len(true)
    Un, lab, D = _embed_dist(A, K)
    Kc = D.shape[1]
    inv = {r: c for c, r in _align(lab, true, max(K, Kc)).items()}    # true-id -> cluster-id
    Da = np.full((n, K), np.inf)
    for tid in range(K):
        c = inv.get(tid)
        if c is not None and c < Kc:
            Da[:, tid] = D[:, c]
    idx = rng.permutation(n)
    ncal = max(int(cal_frac * n), 1)
    cal, test = idx[:ncal], idx[ncal:]
    cs = Da[cal, true[cal]]
    cs = cs[np.isfinite(cs)]
    tau = split_quantile(cs, alpha)
    sets = Da[test] <= tau
    covered = sets[np.arange(len(test)), true[test]].astype(float)
    sizes = sets.sum(1).astype(float)
    unc, _, _ = davis_kahan_radius(A, lab, K)
    return covered, sizes, unc[test]


def conformal_coverage(adjs, true_labels, K, alpha=0.1, cal_frac=0.5, seed=0):
    """Pooled split-conformal coverage over all snapshots of a sequence."""
    rng = np.random.default_rng(seed)
    cov, sz, dk = [], [], []
    for t, A in enumerate(adjs):
        c, s, u = conformal_snapshot(A, true_labels[t], K, alpha, rng, cal_frac)
        cov.append(c); sz.append(s); dk.append(u)
    cov = np.concatenate(cov); sz = np.concatenate(sz); dk = np.concatenate(dk)
    rho = float(spearmanr(sz, dk)[0]) if len(np.unique(sz)) > 1 else float("nan")
    return {"alpha": float(alpha), "target": float(1 - alpha),
            "coverage": float(cov.mean()), "set_size": float(sz.mean()),
            "n_test": int(len(cov)), "size_vs_dk_spearman": rho}
