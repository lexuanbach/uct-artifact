"""Baselines for community tracking.

  * static_louvain      : per-snapshot modularity (Louvain) with NO tracking and NO
                          uncertainty; relabeled across time by Hungarian for fair NMI.
  * spectral_snapshot   : per-snapshot spectral clustering, aligned across time, but
                          NO temporal coupling and NO uncertainty.
  * naive_smoothing     : exponential smoothing of the per-snapshot normalized
                          adjacency before per-snapshot spectral clustering (a simple
                          temporal smoother), aligned; NO principled uncertainty.

The proposed UCT tracker (tracker.track) is the supra-Laplacian + uncertainty + CPD.
All trackers return labels[T,n] on the SAME node index for paired comparison.
"""
from __future__ import annotations
import numpy as np
import networkx as nx
from .embed import embed_snapshot, _normalized_adjacency, _align_labels_across_time


def _to_K_labels(part, n, K, rng):
    """Map a possibly-too-many-community partition to exactly K labels by merging
    the smallest communities into the largest (deterministic)."""
    lab = np.array(part)
    uniq, counts = np.unique(lab, return_counts=True)
    order = uniq[np.argsort(-counts)]
    keep = order[:K]
    remap = {c: i for i, c in enumerate(keep)}
    out = np.empty(n, dtype=int)
    for i in range(n):
        if lab[i] in remap:
            out[i] = remap[lab[i]]
        else:
            out[i] = 0  # merge tail into the largest community
    return out


def static_louvain(adj, K, seed=0):
    """Per-snapshot Louvain modularity communities, no tracking; aligned for NMI."""
    T = len(adj)
    n = adj[0].shape[0]
    labels = np.zeros((T, n), dtype=int)
    rng = np.random.default_rng(seed)
    for t in range(T):
        G = nx.from_numpy_array(adj[t])
        try:
            comms = nx.community.louvain_communities(G, seed=seed, resolution=1.0)
        except Exception:
            comms = [set(range(n))]
        part = np.zeros(n, dtype=int)
        for ci, c in enumerate(comms):
            for v in c:
                part[v] = ci
        labels[t] = _to_K_labels(part, n, K, rng)
    return _align_labels_across_time(labels)


def spectral_snapshot(adj, K, seed=0):
    """Per-snapshot spectral clustering, aligned across time, no temporal coupling."""
    T = len(adj)
    n = adj[0].shape[0]
    labels = np.zeros((T, n), dtype=int)
    for t in range(T):
        lab, _ = embed_snapshot(adj[t], K, seed=seed)
        labels[t] = lab
    return _align_labels_across_time(labels)


def naive_smoothing(adj, K, alpha=0.5, seed=0):
    """Exponentially smooth the normalized adjacency, then per-snapshot spectral.

    S_t = alpha * Anorm_t + (1-alpha) * S_{t-1}.  A simple temporal smoother with no
    principled uncertainty; aligned across time.
    """
    T = len(adj)
    n = adj[0].shape[0]
    labels = np.zeros((T, n), dtype=int)
    S = None
    for t in range(T):
        An = _normalized_adjacency(adj[t])
        S = An if S is None else alpha * An + (1 - alpha) * S
        # cluster on the smoothed operator's leading eigenvectors
        w, V = np.linalg.eigh(S)
        order = np.argsort(-w)        # largest eigenvalues of smoothed adjacency
        U = V[:, order][:, :K]
        from .embed import _fix_signs, _cluster_rows
        U = _fix_signs(U)
        labels[t] = _cluster_rows(U, K, seed)
    return _align_labels_across_time(labels)


TRACKERS = {
    "static_louvain": static_louvain,
    "spectral_snapshot": spectral_snapshot,
    "naive_smoothing": naive_smoothing,
}
