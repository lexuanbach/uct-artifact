"""Change-point detection on the community structure.

Signal: the partition-distance between consecutive snapshots.  We use 1 - ARI
between the (aligned) labels at t-1 and t as the per-step change score: a large
value means the community structure reorganized.  A change-point is flagged where
the score exceeds a data-driven threshold (mean + k*MAD of the score series), or a
caller-supplied absolute threshold.

This operates on the SAME tracked labels the rest of the pipeline computes, so the
detector and the tracker are the one object the evaluation scores.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import adjusted_rand_score


def change_scores(labels: np.ndarray) -> np.ndarray:
    """Per-step community-reorganization score s_t = 1 - ARI(z_{t-1}, z_t), s_0 = 0."""
    T = labels.shape[0]
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = 1.0 - adjusted_rand_score(labels[t - 1], labels[t])
    return s


def detect_change_points(labels, adj=None, K=None, threshold=None, k_mad=2.0):
    """Return (score[T], change_points list).

    If `threshold` is given, flag t where score_t > threshold.  Otherwise use a
    robust data-driven cutoff: median + k_mad * (1.4826 * MAD) over t>=1.
    """
    s = change_scores(labels)
    if threshold is None:
        body = s[1:]
        if len(body) == 0:
            return s, []
        med = np.median(body)
        mad = np.median(np.abs(body - med)) * 1.4826
        thr = med + k_mad * mad if mad > 1e-9 else med + 1e-9
    else:
        thr = threshold
    cps = [int(t) for t in range(1, len(s)) if s[t] > thr]
    return s, cps


def cp_detection_metrics(detected, true_cps, T, tol=1):
    """Precision/recall/F1 of detected change-points vs ground truth (within +/-tol).

    A detected point counts as a true positive if it lies within `tol` snapshots of
    an unmatched ground-truth change-point (greedy one-to-one matching).
    """
    detected = sorted(set(int(d) for d in detected))
    true_cps = sorted(set(int(c) for c in true_cps))
    matched_true = set()
    tp = 0
    for d in detected:
        best = None
        for c in true_cps:
            if c in matched_true:
                continue
            if abs(d - c) <= tol:
                if best is None or abs(d - c) < abs(d - best):
                    best = c
        if best is not None:
            matched_true.add(best)
            tp += 1
    fp = len(detected) - tp
    fn = len(true_cps) - len(matched_true)
    prec = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
