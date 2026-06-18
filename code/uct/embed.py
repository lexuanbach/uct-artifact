"""Spectral embedding of temporal networks with temporal (supra-Laplacian) coupling.

Per snapshot t we take the K leading eigenvectors of the symmetric normalized
adjacency A_t (equivalently the K bottom eigenvectors of the normalized Laplacian),
giving a per-(node,time) embedding U_t in R^{n x K}.  The temporal tracker then
*regularizes the embedding across time*: the layer embeddings are Procrustes-aligned
(removing the orthogonal/sign ambiguity between consecutive layers) and smoothed by a
quadratic temporal penalty whose Hessian is the path-graph (supra) Laplacian on the
time axis with coupling omega:

    minimize  sum_t || Y_t - U_t ||_F^2  +  omega * sum_t || Y_t - Y_{t-1} ||_F^2

whose closed-form solution is (I + omega L_path) Y = U applied along time (a
tridiagonal solve per node-coordinate).  k-means on each smoothed layer Y_t yields
the tracked communities; labels are Hungarian-aligned across time for consistent IDs.

omega = 0 recovers per-snapshot spectral clustering (no tracking).  omega > 0 borrows
strength across time, which provably helps when each snapshot is noisy (Theorem 2).

Conventions fixed for reproducibility:
  * symmetric normalization A_norm = D^{-1/2} A D^{-1/2} (isolated nodes -> degree 1);
  * eigenpairs from dense eigh (small graphs) -> exact, deterministic;
  * deterministic sign convention: each eigenvector signed so its largest-magnitude
    entry is positive;
  * k-means with fixed n_init / random_state on L2-normalized rows.

`embed_snapshot` (single layer) is the object Theorem 1 (Davis--Kahan) analyzes;
`embed_temporal` is the tracker Theorem 2 analyzes.
"""
from __future__ import annotations
import numpy as np
from numpy.linalg import eigh
from sklearn.cluster import KMeans
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _normalized_adjacency(A: np.ndarray) -> np.ndarray:
    """Symmetric normalized adjacency D^{-1/2} A D^{-1/2} (isolated -> degree 1)."""
    d = A.sum(axis=1)
    d_safe = np.where(d > 0, d, 1.0)
    dinv = 1.0 / np.sqrt(d_safe)
    return (A * dinv[:, None]) * dinv[None, :]


def normalized_laplacian(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    return np.eye(n) - _normalized_adjacency(A)


def _fix_signs(V: np.ndarray) -> np.ndarray:
    """Sign each column so its largest-magnitude entry is positive (deterministic)."""
    V = V.copy()
    for j in range(V.shape[1]):
        i = int(np.argmax(np.abs(V[:, j])))
        if V[i, j] < 0:
            V[:, j] *= -1.0
    return V


def spectral_basis(A: np.ndarray, K: int):
    """K leading eigenpairs of A_norm (== K bottom eigenpairs of the normalized
    Laplacian).  Returns (eigvals[K] of A_norm, descending, U[n,K] sign-fixed)."""
    An = _normalized_adjacency(A)
    w, V = eigh(An)                 # ascending
    order = np.argsort(-w)          # leading eigenvalues of A_norm
    w = w[order][:K]
    U = _fix_signs(V[:, order][:, :K])
    return w, U


def _cluster_rows(X: np.ndarray, K: int, seed: int) -> np.ndarray:
    """k-means on L2-normalized rows of X (spectral clustering on the sphere)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.where(norms > 0, norms, 1.0)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed)
    return km.fit_predict(Xn)


def embed_snapshot(A: np.ndarray, K: int, seed: int = 0):
    """Static per-snapshot spectral embedding + labels (no temporal coupling).

    Returns (labels[n], U[n,K]).  This is the object Theorem 1 analyzes.
    """
    _, U = spectral_basis(A, K)
    labels = _cluster_rows(U, K, seed)
    return labels, U


def _procrustes_align(layers):
    """Right-multiply each layer by the orthogonal R aligning it to the previous one
    (closed-form Procrustes via SVD).  Fixes the K-dim rotation/sign ambiguity so the
    temporal smoothing of embeddings is well posed."""
    out = [layers[0]]
    for t in range(1, len(layers)):
        M = out[t - 1].T @ layers[t]
        Uu, _, Vt = np.linalg.svd(M)
        R = Vt.T @ Uu.T
        out.append(layers[t] @ R)
    return out


def _path_laplacian(T: int, omega: float):
    """(I + omega L_path) as a sparse tridiagonal operator on T time steps."""
    deg = np.array([1 if (i == 0 or i == T - 1) else 2 for i in range(T)], float)
    main = np.ones(T) + omega * deg
    off = -omega * np.ones(T - 1)
    return sp.diags([off, main, off], [-1, 0, 1]).tocsc()


def temporal_smooth(layers, omega: float):
    """Solve (I + omega L_path) Y = U along the time axis per node-coordinate."""
    T = len(layers)
    if T == 1 or omega <= 0:
        return [l.copy() for l in layers]
    n, K = layers[0].shape
    Y = np.stack(layers, 0)          # (T,n,K)
    op = _path_laplacian(T, omega)
    Ysm = np.empty_like(Y)
    # solve all (node,coord) columns at once: reshape time x (n*K)
    rhs = Y.reshape(T, n * K)
    sol = spla.spsolve(op, rhs)
    Ysm = np.asarray(sol).reshape(T, n, K)
    return [Ysm[t] for t in range(T)]


def embed_temporal(adj, K: int, omega: float = 1.0, seed: int = 0):
    """Temporally-regularized spectral tracker (the proposed embedding).

    Returns (labels[T,n], Y_layers list of [n,K]) where Y are the smoothed embeddings.
    omega=0 -> per-snapshot spectral clustering.
    """
    T = len(adj)
    n = adj[0].shape[0]
    layers = [spectral_basis(adj[t], K)[1] for t in range(T)]
    layers = _procrustes_align(layers)
    Y = temporal_smooth(layers, omega)
    labels = np.zeros((T, n), dtype=int)
    for t in range(T):
        labels[t] = _cluster_rows(Y[t], K, seed)
    labels = _align_labels_across_time(labels)
    return labels, Y


def _align_labels_across_time(labels: np.ndarray) -> np.ndarray:
    """Relabel each snapshot so cluster IDs track the previous snapshot (Hungarian)."""
    from scipy.optimize import linear_sum_assignment
    T, n = labels.shape
    K = int(labels.max()) + 1
    out = labels.copy()
    for t in range(1, T):
        prev, cur = out[t - 1], out[t]
        M = np.zeros((K, K))
        for a in range(K):
            for b in range(K):
                M[a, b] = np.sum((prev == a) & (cur == b))
        row, col = linear_sum_assignment(-M)   # maximize overlap
        mapping = {c: r for r, c in zip(row, col)}
        out[t] = np.array([mapping.get(c, c) for c in cur])
    return out
