"""Per-node membership UNCERTAINTY for a spectral community assignment.

Two principled estimators, both attached to the same per-snapshot spectral
embedding `embed_snapshot` (the object the Davis--Kahan theory analyzes):

1. Parametric bootstrap (`bootstrap_uncertainty`).
   Fit a block model to the observed snapshot from the current assignment, draw B
   independent Bernoulli adjacencies from the fitted probabilities, re-embed and
   re-cluster each, align to the reference partition, and report for each node the
   fraction of bootstrap replicates in which its label DISAGREES with the reference.
   This is a model-based, distribution-free-of-the-true-labels uncertainty: a node
   whose block membership is fragile under resampling gets a high score.

2. Davis--Kahan radius (`davis_kahan_radius`).
   A deterministic, per-snapshot CONFIDENCE RADIUS derived from the eigengap of the
   normalized Laplacian and an estimate of the perturbation size E = A - E[A].  By
   the Davis--Kahan sin-Theta theorem the embedding subspace moves by at most
   ||E|| / gap; we turn the per-node embedding margin (distance to the nearest rival
   centroid) versus this radius into a per-node "near the decision boundary"
   uncertainty.  This is the quantity Theorem 1 bounds.

Both return arrays in [0,1] per node, higher = less certain.
"""
from __future__ import annotations
import numpy as np
from .embed import spectral_basis, _cluster_rows, _normalized_adjacency
from .data import stable_seed


# --------------------------------------------------------------------------- #
# 1. Parametric bootstrap                                                       #
# --------------------------------------------------------------------------- #
def _fit_block_probs(A: np.ndarray, z: np.ndarray, K: int):
    """MLE block-connection probabilities P[k,l] from observed A and labels z."""
    n = A.shape[0]
    P = np.zeros((K, K))
    for k in range(K):
        ik = np.where(z == k)[0]
        for l in range(k, K):
            il = np.where(z == l)[0]
            if len(ik) == 0 or len(il) == 0:
                continue
            if k == l:
                if len(ik) < 2:
                    p = 0.0
                else:
                    sub = A[np.ix_(ik, ik)]
                    p = sub.sum() / (len(ik) * (len(ik) - 1))
            else:
                p = A[np.ix_(ik, il)].mean()
            P[k, l] = P[l, k] = p
    return P


def _draw_sbm(P: np.ndarray, z: np.ndarray, rng) -> np.ndarray:
    """Draw a symmetric Bernoulli adjacency given block probs P and labels z."""
    n = len(z)
    Pm = P[z][:, z]
    U = rng.random((n, n))
    A = (U < Pm).astype(float)
    A = np.triu(A, 1)
    A = A + A.T
    np.fill_diagonal(A, 0.0)
    return A


def _match_labels(ref: np.ndarray, lab: np.ndarray, K: int) -> np.ndarray:
    """Relabel `lab` to best match `ref` (Hungarian on the confusion matrix)."""
    from scipy.optimize import linear_sum_assignment
    M = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            M[a, b] = np.sum((ref == a) & (lab == b))
    row, col = linear_sum_assignment(-M)
    mapping = {c: r for r, c in zip(row, col)}
    return np.array([mapping.get(c, c) for c in lab])


def bootstrap_uncertainty(A: np.ndarray, z_ref: np.ndarray, K: int,
                          B: int = 50, seed: int = 0):
    """Per-node bootstrap disagreement frequency in [0,1] (higher = less certain).

    z_ref is the reference assignment (typically embed_snapshot's labels).
    """
    n = A.shape[0]
    P = _fit_block_probs(A, z_ref, K)
    rng = np.random.default_rng(stable_seed("boot", seed, n, K, B))
    disagree = np.zeros(n)
    for b in range(B):
        Ab = _draw_sbm(P, z_ref, rng)
        _, Ub = spectral_basis(Ab, K)
        lab = _cluster_rows(Ub, K, seed=stable_seed("bootkm", seed, b) % (2**31))
        lab = _match_labels(z_ref, lab, K)
        disagree += (lab != z_ref).astype(float)
    return disagree / B


# --------------------------------------------------------------------------- #
# 2. Davis--Kahan confidence radius                                            #
# --------------------------------------------------------------------------- #
def estimate_perturbation_norm(A: np.ndarray, z: np.ndarray, K: int) -> float:
    """Spectral-norm estimate ||E|| of the noise E = A - P (P the fitted SBM mean).

    On the normalized Laplacian scale: we form the residual of the normalized
    adjacency around its block-mean and take its spectral norm.  This is the exact
    quantity entering the Davis--Kahan bound below.
    """
    P = _fit_block_probs(A, z, K)
    An = _normalized_adjacency(A)
    Pmean = P[z][:, z]
    # normalized version of the mean block matrix (same degree normalization)
    d = A.sum(1)
    d_safe = np.where(d > 0, d, 1.0)
    dinv = 1.0 / np.sqrt(d_safe)
    Pn = (Pmean * dinv[:, None]) * dinv[None, :]
    np.fill_diagonal(Pn, 0.0)
    E = An - Pn
    return float(np.linalg.norm(E, 2))


def eigengap(A: np.ndarray, K: int) -> float:
    """Eigengap delta_K = mu_K - mu_{K+1} of the normalized adjacency A_norm, i.e.
    the gap between the K-th and (K+1)-th LARGEST eigenvalues of A_norm.  This is the
    separation of the signal subspace (the K leading eigenvectors the embedding uses)
    from its complement; it equals lambda_{K+1}-lambda_K of L = I - A_norm.  >= 0."""
    from .embed import _normalized_adjacency
    An = _normalized_adjacency(A)
    w = np.linalg.eigvalsh(An)        # ascending
    w = np.sort(w)[::-1]              # descending
    if len(w) <= K:
        return 0.0
    return float(max(w[K - 1] - w[K], 0.0))


def davis_kahan_radius(A: np.ndarray, z: np.ndarray, K: int):
    """Per-node Davis--Kahan uncertainty in [0,1] (higher = less certain).

    Returns (unc[n], radius_scalar, margins[n]).

    radius = ||E|| / gap  (the Davis--Kahan sin-Theta subspace bound; Theorem 1).
    For each node we compute its embedding margin m_i = (distance to 2nd-nearest
    cluster centroid) - (distance to nearest), normalized by the spread.  A node is
    UNCERTAIN when its margin is small relative to the subspace radius: we map
    u_i = radius / (radius + m_i) in [0,1].  Nodes far inside their block (large
    margin) get u_i -> 0; nodes within a radius of the boundary get u_i -> 1.
    """
    _, U = spectral_basis(A, K)
    lab = _cluster_rows(U, K, seed=0)
    # centroids on L2-normalized embedding rows (same space as clustering)
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Un = U / np.where(norms > 0, norms, 1.0)
    K_eff = int(lab.max()) + 1
    cents = np.zeros((K_eff, U.shape[1]))
    for k in range(K_eff):
        rows = Un[lab == k]
        cents[k] = rows.mean(0) if len(rows) else 0.0
    margins = np.zeros(len(lab))
    for i in range(len(lab)):
        d = np.linalg.norm(Un[i][None, :] - cents, axis=1)
        ds = np.sort(d)
        margins[i] = ds[1] - ds[0] if len(ds) > 1 else ds[0]
    En = estimate_perturbation_norm(A, z, K)
    gap = eigengap(A, K)
    radius = En / gap if gap > 1e-9 else float("inf")
    r = min(radius, 1e6)
    unc = r / (r + margins + 1e-12)
    return unc, float(radius), margins
