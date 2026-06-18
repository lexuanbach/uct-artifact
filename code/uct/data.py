"""Data: synthetic dynamic SBM with KNOWN communities + change-points, and a
real temporal-contact loader (SocioPatterns / KONECT).

Synthetic generator (the controlled object for the calibration claim):
  * T snapshots, n nodes, K blocks.
  * Within-block edge prob p_in, between-block p_out; separation r = p_in/p_out.
  * A node-level label trajectory z_t in {0,...,K-1}^n that is piecewise-constant:
    at each planted change-point a fraction `frac` of nodes are reassigned to a new
    block.  The set of change-point times is KNOWN.
  * Every snapshot's adjacency is an independent Bernoulli draw given z_t, so the
    edge noise is exactly the parametric model the bootstrap and the Davis--Kahan
    bound assume.  The seed fixes both the labels and the draws.

All randomness flows from a single numpy default_rng seeded by an int; string keys
are hashed with md5 (NOT Python hash()) for cross-process determinism.
"""
from __future__ import annotations
import os
import hashlib
from dataclasses import dataclass
import numpy as np

_d = os.path.dirname(__file__)


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from arbitrary parts (md5, not Python hash())."""
    key = "|".join(str(p) for p in parts)
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


@dataclass
class DynamicNetwork:
    """A temporal network: list of T symmetric adjacency matrices (n x n, 0/1).

    labels:  (T, n) int ground-truth community labels, or None for real data.
    change_points: sorted list of snapshot indices t where the partition changed
                   (i.e. z_t != z_{t-1}); empty/None for real data.
    name: dataset id; meta: free-form provenance dict.
    """
    adj: list           # list of np.ndarray (n,n) float {0,1}, zero diagonal
    labels: object      # (T,n) ndarray or None
    change_points: object  # list[int] or None
    name: str
    meta: dict

    @property
    def T(self) -> int:
        return len(self.adj)

    @property
    def n(self) -> int:
        return self.adj[0].shape[0]


# --------------------------------------------------------------------------- #
# Synthetic dynamic SBM                                                         #
# --------------------------------------------------------------------------- #
def make_dsbm(n=120, K=3, T=12, p_in=0.30, p_out=0.05,
              change_points=(4, 8), frac=0.25, seed=0) -> DynamicNetwork:
    """Generate a dynamic SBM with planted, known communities and change-points.

    Parameters
    ----------
    n, K, T : nodes, blocks, snapshots.
    p_in, p_out : within / between block edge probabilities (separation = p_in/p_out).
    change_points : snapshot indices at which the partition is perturbed.
    frac : fraction of nodes reassigned (to a uniformly random *different* block)
           at each change-point.
    seed : master seed.
    """
    rng = np.random.default_rng(stable_seed("dsbm", n, K, T, p_in, p_out,
                                            tuple(change_points), frac, seed))
    cps = sorted(int(c) for c in change_points)
    # initial balanced labels
    z = np.tile(np.arange(K), n // K + 1)[:n].copy()
    rng.shuffle(z)
    labels = np.zeros((T, n), dtype=int)
    adj = []
    cur = z.copy()
    actual_cps = []
    for t in range(T):
        if t in cps:
            m = max(1, int(round(frac * n)))
            idx = rng.choice(n, size=m, replace=False)
            for i in idx:
                choices = [k for k in range(K) if k != cur[i]]
                cur[i] = rng.choice(choices)
            actual_cps.append(t)
        labels[t] = cur.copy()
        # Bernoulli SBM adjacency for this snapshot
        P = np.full((n, n), p_out)
        same = cur[:, None] == cur[None, :]
        P[same] = p_in
        U = rng.random((n, n))
        A = (U < P).astype(float)
        A = np.triu(A, 1)
        A = A + A.T
        np.fill_diagonal(A, 0.0)
        adj.append(A)
    meta = {"kind": "synthetic-dsbm", "n": n, "K": K, "T": T,
            "p_in": p_in, "p_out": p_out, "separation": p_in / p_out,
            "frac": frac, "seed": seed}
    return DynamicNetwork(adj=adj, labels=labels, change_points=actual_cps,
                          name=f"DSBM(n{n},K{K},r{p_in/p_out:.0f})", meta=meta)


# --------------------------------------------------------------------------- #
# Real temporal-contact loader (KONECT / SocioPatterns out.* format)           #
# --------------------------------------------------------------------------- #
def _konect_path(name: str) -> str:
    base = os.path.join(_d, "..", "data", "sociopatterns")
    if not os.path.isdir(base):  # artifact layout
        base = os.path.join(_d, "data", "sociopatterns")
    folder = os.path.join(base, f"sociopatterns-{name}")
    return os.path.join(folder, f"out.sociopatterns-{name}")


def load_sociopatterns(name="hypertext", n_snapshots=12, min_degree=1,
                       weight_threshold=1) -> DynamicNetwork:
    """Load a SocioPatterns contact network and bin it into `n_snapshots` windows.

    Each edge line is `u v weight timestamp`.  We split the [tmin,tmax] span into
    `n_snapshots` equal-time windows, accumulate contact counts per (u,v) within a
    window, and threshold at `weight_threshold` contacts to form an unweighted edge.
    Nodes present across the whole sequence (union); snapshots share a fixed node
    index.  No ground-truth labels (real-data external validity only).
    """
    fn = _konect_path(name)
    raw = []
    for line in open(fn):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        p = line.split()
        if len(p) < 4:
            continue
        u, v, w, ts = int(p[0]), int(p[1]), int(p[2]), int(p[3])
        if u == v:
            continue
        raw.append((u, v, w, ts))
    if not raw:
        raise ValueError(f"no edges parsed from {fn}")
    nodes = sorted({u for u, v, w, ts in raw} | {v for u, v, w, ts in raw})
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    tss = np.array([ts for *_, ts in raw])
    tmin, tmax = tss.min(), tss.max()
    edges = np.linspace(tmin, tmax + 1, n_snapshots + 1)
    adj = []
    for t in range(n_snapshots):
        lo, hi = edges[t], edges[t + 1]
        counts = {}
        for u, v, w, ts in raw:
            if lo <= ts < hi:
                a, b = idx[u], idx[v]
                if a > b:
                    a, b = b, a
                counts[(a, b)] = counts.get((a, b), 0) + w
        A = np.zeros((n, n))
        for (a, b), c in counts.items():
            if c >= weight_threshold:
                A[a, b] = 1.0
                A[b, a] = 1.0
        adj.append(A)
    meta = {"kind": f"sociopatterns-{name}", "n": n, "T": n_snapshots,
            "n_edges_total": len(raw), "span_hours": float((tmax - tmin) / 3600.0)}
    return DynamicNetwork(adj=adj, labels=None, change_points=None,
                          name=f"SP-{name}", meta=meta)
