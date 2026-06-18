"""UCT tracker: temporally-regularized spectral tracking + per-(node,time)
uncertainty + change-point detection.  This is the proposed method.

Two contributions are kept structurally separate so the theory matches the code:
  * TRACKING (Theorem 2): the temporally-regularized embedding (embed_temporal)
    borrows strength across time and improves point accuracy in noisy snapshots.
  * UNCERTAINTY (Theorem 1): a principled per-node membership uncertainty attached to
    each snapshot's spectral embedding -- the bootstrap disagreement frequency and the
    Davis--Kahan boundary score.  Uncertainty is computed on the per-snapshot
    embedding (the object Theorem 1 analyzes) and used to flag the deployed tracked
    assignments most likely to be wrong.

track() returns, for each snapshot:
  * labels[T,n]   : tracked (temporally smoothed) community assignment,
  * snap_labels[T,n] : per-snapshot reference assignment (no tracking),
  * unc_boot[T,n] : parametric-bootstrap membership uncertainty,
  * unc_dk[T,n]   : Davis--Kahan boundary uncertainty,
  * unc[T,n]      : primary deployed uncertainty == the Davis--Kahan boundary score
                    (the estimator Theorem 1 bounds and the empirically best-calibrated
                    one; the bootstrap is reported as a weaker model-based alternative),
  * dk_radius[T]  : per-snapshot Davis--Kahan subspace radius (Theorem 1),
  * cp_score[T], change_points : change-point detector on the tracked structure.
"""
from __future__ import annotations
import numpy as np
from .embed import embed_temporal, embed_snapshot
from .uncertainty import bootstrap_uncertainty, davis_kahan_radius
from .changepoint import detect_change_points


def _norm01(x):
    x = np.asarray(x, float)
    m = x.max()
    return x / m if m > 1e-12 else x


def track(adj, K, omega=1.0, B=50, seed=0, cp_threshold=None):
    """Run the full UCT pipeline on a temporal network `adj` (list of n x n)."""
    T = len(adj)
    n = adj[0].shape[0]
    labels, _ = embed_temporal(adj, K, omega=omega, seed=seed)
    snap_labels = np.zeros((T, n), dtype=int)
    unc_boot = np.zeros((T, n))
    unc_dk = np.zeros((T, n))
    unc = np.zeros((T, n))
    dk_radius = np.zeros(T)
    for t in range(T):
        snap_ref, _ = embed_snapshot(adj[t], K, seed=seed)
        snap_labels[t] = snap_ref
        unc_boot[t] = bootstrap_uncertainty(adj[t], snap_ref, K, B=B, seed=seed)
        u_dk, rad, _ = davis_kahan_radius(adj[t], snap_ref, K)
        unc_dk[t] = u_dk
        dk_radius[t] = rad
        # primary deployed uncertainty: the Davis--Kahan boundary score (Theorem 1),
        # the best-calibrated estimator.  Kept as a separate field so the bootstrap
        # (unc_boot) remains reported as a weaker model-based alternative.
        unc[t] = unc_dk[t]
    cp_score, cps = detect_change_points(labels, adj, K, threshold=cp_threshold)
    return {
        "labels": labels,
        "snap_labels": snap_labels,
        "unc_boot": unc_boot,
        "unc_dk": unc_dk,
        "unc": unc,
        "dk_radius": dk_radius,
        "cp_score": cp_score,
        "change_points": cps,
        "K": K, "omega": omega, "B": B, "seed": seed,
    }
