"""Revision experiments (Stanford-1 review): stronger baselines, scalability with a
sparse eigensolver, hyperparameter sensitivity, degree-corrected SBM robustness, a
leakage-controlled (train-only-centroid) conformal procedure, and a real-data
decomposition of the uncertainty into its radius R and margin m parts.

Everything here reuses the deployed UnCert primitives (spectral_basis, _cluster_rows,
davis_kahan_radius, split_quantile) so the new numbers measure the SAME objects the
method computes. CPU-only, deterministic (md5 seeds via data.stable_seed).
"""
from __future__ import annotations
import time
import numpy as np
import networkx as nx
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linear_sum_assignment

from .data import stable_seed, DynamicNetwork
from .embed import (spectral_basis, _cluster_rows, _fix_signs,
                    _normalized_adjacency, _align_labels_across_time)
from .uncertainty import davis_kahan_radius, estimate_perturbation_norm, eigengap
from .conformal import split_quantile, _embed_dist, _align


# --------------------------------------------------------------------------- #
# Degree-corrected dynamic SBM (Q7: degree heterogeneity)                       #
# --------------------------------------------------------------------------- #
def make_dc_dsbm(n=120, K=3, T=8, p_in=0.30, p_out=0.06, change_points=(3, 6),
                 frac=0.3, theta_low=0.4, theta_high=1.0, seed=0) -> DynamicNetwork:
    """Dynamic SBM with per-node degree parameters theta_i (degree-corrected).

    Edge prob between i,j in snapshot t is min(1, theta_i*theta_j * b_{z_i z_j}) with
    block affinity b_in=p_in, b_out=p_out, so the separation r=p_in/p_out is preserved
    in expectation while node degrees vary by theta. theta_i are drawn once (fixed over
    time) uniformly in [theta_low, theta_high] then rescaled so the per-block mean is 1
    (keeps the block-level connectivity at p_in/p_out). Known labels + change-points.
    """
    rng = np.random.default_rng(stable_seed("dcdsbm", n, K, T, p_in, p_out,
                                            tuple(change_points), frac,
                                            theta_low, theta_high, seed))
    theta = rng.uniform(theta_low, theta_high, size=n)
    cps = sorted(int(c) for c in change_points)
    z = np.tile(np.arange(K), n // K + 1)[:n].copy()
    rng.shuffle(z)
    # rescale theta to per-block mean 1 so block densities stay ~ p_in/p_out
    for k in range(K):
        m = theta[z == k].mean()
        if m > 0:
            theta[z == k] /= m
    labels = np.zeros((T, n), dtype=int)
    adj, cur, actual = [], z.copy(), []
    for t in range(T):
        if t in cps:
            mm = max(1, int(round(frac * n)))
            idx = rng.choice(n, size=mm, replace=False)
            for i in idx:
                cur[i] = rng.choice([k for k in range(K) if k != cur[i]])
            actual.append(t)
        labels[t] = cur.copy()
        B = np.where(cur[:, None] == cur[None, :], p_in, p_out)
        P = np.clip(theta[:, None] * theta[None, :] * B, 0.0, 1.0)
        A = (rng.random((n, n)) < P).astype(float)
        A = np.triu(A, 1); A = A + A.T; np.fill_diagonal(A, 0.0)
        adj.append(A)
    meta = {"kind": "dc-dsbm", "n": n, "K": K, "T": T, "separation": p_in / p_out,
            "theta_low": theta_low, "theta_high": theta_high, "seed": seed}
    return DynamicNetwork(adj=adj, labels=labels, change_points=actual,
                          name=f"DC-DSBM(n{n},r{p_in/p_out:.0f})", meta=meta)


# --------------------------------------------------------------------------- #
# Multilayer-modularity baseline (Q6: Mucha et al. 2010 style)                  #
# --------------------------------------------------------------------------- #
def _supra_partition(adj, gamma, omega_inter, seed):
    """Per-layer community arrays from supra-adjacency Louvain at resolution gamma."""
    T = len(adj); n = adj[0].shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(T * n))
    for t in range(T):
        iu, ju = np.where(np.triu(adj[t], 1) > 0)
        for a, b in zip(iu, ju):
            G.add_edge(t * n + int(a), t * n + int(b), weight=1.0)
    for t in range(T - 1):
        for i in range(n):
            G.add_edge(t * n + i, (t + 1) * n + i, weight=omega_inter)
    try:
        comms = nx.community.louvain_communities(G, weight="weight",
                                                 seed=seed, resolution=gamma)
    except Exception:
        comms = [set(range(T * n))]
    s = np.zeros(T * n, dtype=int)
    for ci, c in enumerate(comms):
        for v in c:
            s[v] = ci
    return [s[t * n:(t + 1) * n] for t in range(T)]


def multilayer_modularity(adj, K, omega_inter=1.0, seed=0,
                          gamma_grid=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)):
    """Supra-adjacency Louvain with ordinal interlayer coupling (Mucha 2010), returning
    (labels[T,n], chosen_gamma).

    Standard modularity at resolution 1 is resolution-limited and merges the blocks on
    moderately dense SBMs, so we give the baseline the SAME knowledge of K that UnCert
    uses: we select the resolution gamma from a grid by an UNSUPERVISED criterion --
    the gamma whose median per-layer community count is closest to K (ties -> smaller
    gamma). Per-layer labels are then mapped to K and Hungarian-aligned across time.
    """
    from .baselines import _to_K_labels
    T = len(adj); n = adj[0].shape[0]
    best = None
    for g in gamma_grid:
        lays = _supra_partition(adj, g, omega_inter, seed)
        med = float(np.median([len(np.unique(l)) for l in lays]))
        score = abs(med - K)
        if best is None or score < best[0] or (score == best[0] and g < best[1]):
            best = (score, g, lays)
    gamma = best[1]
    rng = np.random.default_rng(seed)
    labels = np.stack([_to_K_labels(best[2][t], n, K, rng) for t in range(T)])
    return _align_labels_across_time(labels), float(gamma)


# --------------------------------------------------------------------------- #
# Sparse leading-K embedding (Q4: scalability)                                  #
# --------------------------------------------------------------------------- #
def sparse_spectral_basis(A, K):
    """K leading eigenvectors of the symmetric normalized adjacency via a sparse
    Lanczos solver (scipy eigsh). Same object as embed.spectral_basis but O(|E|K)
    per iteration instead of a dense O(n^3) eigendecomposition."""
    As = sp.csr_matrix(A)
    d = np.asarray(As.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.where(d > 0, d, 1.0))
    Dinv = sp.diags(dinv)
    An = (Dinv @ As @ Dinv).tocsr()
    k = min(K, A.shape[0] - 2)
    w, V = spla.eigsh(An, k=k, which="LA")
    order = np.argsort(-w)
    return w[order], _fix_signs(V[:, order])


# --------------------------------------------------------------------------- #
# Leakage-controlled conformal (Q2: train-only centroids)                       #
# --------------------------------------------------------------------------- #
def conformal_3way_snapshot(A, true, K, alpha, rng):
    """Split nodes into TRAIN/CAL/TEST. Centroids are fit on TRAIN ONLY (no calibration
    or test node touches the nonconformity centroids), the conformal threshold is set on
    CAL, and coverage is measured on TEST. This removes the centroid-leakage the review
    flags while keeping the (inherently transductive) spectral embedding. Returns
    (covered[test], set_size[test])."""
    true = np.asarray(true); n = len(true)
    _, U = spectral_basis(A, K)
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Un = U / np.where(norms > 0, norms, 1.0)
    lab = _cluster_rows(U, K, seed=0)
    Kc = int(lab.max()) + 1
    inv = {r: c for c, r in _align(lab, true, max(K, Kc)).items()}  # true-id -> cluster-id
    idx = rng.permutation(n)
    a, b = n // 3, 2 * n // 3
    tr, cal, te = idx[:a], idx[a:b], idx[b:]
    # centroids from TRAIN rows grouped by their (aligned) cluster id
    cents = np.zeros((Kc, Un.shape[1]))
    for c in range(Kc):
        rows = Un[tr][lab[tr] == c]
        cents[c] = rows.mean(0) if len(rows) else 0.0
    D = np.linalg.norm(Un[:, None, :] - cents[None, :, :], axis=2)  # [n,Kc]
    Da = np.full((n, K), np.inf)
    for tid in range(K):
        c = inv.get(tid)
        if c is not None and c < Kc:
            Da[:, tid] = D[:, c]
    cs = Da[cal, true[cal]]; cs = cs[np.isfinite(cs)]
    tau = split_quantile(cs, alpha)
    sets = Da[te] <= tau
    covered = sets[np.arange(len(te)), true[te]].astype(float)
    sizes = sets.sum(1).astype(float)
    return covered, sizes


def conformal_3way(adjs, true_labels, K, alpha=0.1, seed=0):
    """Pooled leakage-controlled conformal coverage over a sequence."""
    rng = np.random.default_rng(seed)
    cov, sz = [], []
    for t, A in enumerate(adjs):
        c, s = conformal_3way_snapshot(A, true_labels[t], K, alpha, rng)
        cov.append(c); sz.append(s)
    cov = np.concatenate(cov); sz = np.concatenate(sz)
    return {"alpha": float(alpha), "target": float(1 - alpha),
            "coverage": float(cov.mean()), "set_size": float(sz.mean()),
            "n_test": int(len(cov))}


# --------------------------------------------------------------------------- #
# Real-data uncertainty decomposition (Q8: R vs margin)                         #
# --------------------------------------------------------------------------- #
def smoothing_gap(adj, K, omega):
    """Relative subspace drift the temporal smoother adds: mean_t ||Y_t - U_t||_2 /
    ||U_t||_2 over the (Procrustes-aligned) snapshot embeddings U_t and their smoothed
    counterparts Y_t = (I + omega L_path)^{-1} U. This is the additive term V_t in the
    smoothing-bridge proposition; small V_t means the per-snapshot DK radius carries
    over to the deployed (smoothed) embedding."""
    from .embed import _procrustes_align, temporal_smooth
    layers = [spectral_basis(adj[t], K)[1] for t in range(len(adj))]
    aligned = _procrustes_align(layers)
    Y = temporal_smooth(aligned, omega)
    gaps = [np.linalg.norm(Y[t] - aligned[t], 2) /
            max(np.linalg.norm(aligned[t], 2), 1e-12) for t in range(len(adj))]
    return float(np.mean(gaps))


def uncertainty_decomposition(A, K):
    """Return (mean_unc, radius R, mean margin m, eigengap, ||E||) for one snapshot,
    so a high mean uncertainty can be attributed to a small eigengap (large R) versus
    small margins. Uses the deployed DK estimator with the snapshot's own labels."""
    lab = _cluster_rows(spectral_basis(A, K)[1], K, seed=0)
    unc, R, margins = davis_kahan_radius(A, lab, K)
    return {"mean_unc": float(unc.mean()), "radius": float(min(R, 1e6)),
            "mean_margin": float(margins.mean()), "eigengap": float(eigengap(A, K)),
            "pert_norm": float(estimate_perturbation_norm(A, lab, K))}


# --------------------------------------------------------------------------- #
# UASE dynamic spectral baseline (Q3: Gallagher, Jones, Rubin-Delanchy 2021)    #
# --------------------------------------------------------------------------- #
def uase_track(adj, K, seed=0):
    """Unfolded Adjacency Spectral Embedding: a SINGLE rank-K SVD of the column-unfolded
    adjacency [A^(1) | ... | A^(T)] (n x nT) gives cross-time-comparable node embeddings
    without per-snapshot Procrustes alignment (its longitudinal-stability property). The
    t-th n x K block of the right factor, scaled by sqrt(singular values), embeds the n
    nodes at time t; we k-means each block. A provably stable dynamic spectral baseline."""
    T = len(adj); n = adj[0].shape[0]
    Aunf = np.concatenate([adj[t] for t in range(T)], axis=1)   # n x nT
    _, S, Vt = np.linalg.svd(Aunf, full_matrices=False)
    Sk = np.sqrt(S[:K])
    Vk = Vt[:K, :]                                                # K x nT
    labels = np.zeros((T, n), dtype=int)
    for t in range(T):
        Yt = Vk[:, t * n:(t + 1) * n].T * Sk[None, :]            # n x K
        labels[t] = _cluster_rows(Yt, K, seed)
    return _align_labels_across_time(labels)


# --------------------------------------------------------------------------- #
# Estimator bias of R = ||E||/gap from misclustering (Q1)                       #
# --------------------------------------------------------------------------- #
def estimator_bias(adj, true_labels, K):
    """Mean ratio ||E||_est / ||E||_oracle over snapshots. ||E||_est fits the block means
    from the CLUSTERED labels (the deployed estimator); ||E||_oracle fits them from the
    TRUE labels. The data-side eigengap is identical for both, so the ratio isolates how
    much misclustering biases the radius R, which is largest near the detectability
    boundary where clustering is unreliable."""
    ratios = []
    for t, A in enumerate(adj):
        lab = _cluster_rows(spectral_basis(A, K)[1], K, seed=0)
        e_est = estimate_perturbation_norm(A, lab, K)
        e_ora = estimate_perturbation_norm(A, np.asarray(true_labels[t]), K)
        if e_ora > 1e-9:
            ratios.append(e_est / e_ora)
    return float(np.mean(ratios)) if ratios else float("nan")


def majority_error(lab, true):
    """Per-node 0/1 error when the number of clusters may differ from the number of true
    communities (for K-misspecification): map each cluster to its majority true community
    and flag a node whose true community differs from that majority. Reduces to the
    optimal-assignment error when the counts match."""
    lab = np.asarray(lab); true = np.asarray(true)
    err = np.zeros(len(lab), dtype=int)
    for c in np.unique(lab):
        idx = lab == c
        maj = np.bincount(true[idx]).argmax()
        err[idx] = (true[idx] != maj).astype(int)
    return err
