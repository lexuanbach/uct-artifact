"""Metrics: tracking accuracy (NMI/ARI), calibration, and statistics.

Tracking accuracy is averaged over snapshots against the known DSBM labels.
Calibration is the central claim: does the predicted per-node uncertainty rank the
nodes that are ACTUALLY misclassified above those that are correct?  We measure:
  * AUROC of "uncertain => wrong": treat per-node misclassification (1 if the node's
    label differs from ground truth after optimal global relabeling) as the positive
    class, and the uncertainty score as the ranker.  AUROC > 0.5 means the
    uncertainty is informative; 0.5 means it is no better than chance.
  * a reliability curve: bin nodes by predicted uncertainty, plot observed error rate
    per bin.  Calibrated if observed error increases with predicted uncertainty.
  * Spearman correlation between predicted uncertainty and realized error (pooled).
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (normalized_mutual_info_score, adjusted_rand_score,
                             roc_auc_score)
from scipy.stats import spearmanr, wilcoxon
from scipy.optimize import linear_sum_assignment


def mean_ci(vals, alpha=0.05):
    """[mean, lo, hi] with a normal 95% CI; degenerate -> mean repeated."""
    a = np.asarray(vals, float)
    m = float(a.mean())
    if len(a) < 2:
        return [m, m, m]
    se = a.std(ddof=1) / np.sqrt(len(a))
    z = 1.959963984540054
    return [m, m - z * se, m + z * se]


def best_match_errors(pred: np.ndarray, true: np.ndarray, K: int):
    """Per-node 0/1 error after the optimal global relabeling of `pred` to `true`."""
    M = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            M[a, b] = np.sum((true == a) & (pred == b))
    row, col = linear_sum_assignment(-M)
    mapping = {c: r for r, c in zip(row, col)}
    pred_m = np.array([mapping.get(c, c) for c in pred])
    return (pred_m != true).astype(int), pred_m


def tracking_accuracy(labels: np.ndarray, true: np.ndarray):
    """Mean over snapshots of NMI and ARI vs ground truth."""
    T = labels.shape[0]
    nmi = np.mean([normalized_mutual_info_score(true[t], labels[t]) for t in range(T)])
    ari = np.mean([adjusted_rand_score(true[t], labels[t]) for t in range(T)])
    return float(nmi), float(ari)


def temporal_stability(labels: np.ndarray, change_points=None):
    """Mean ARI between consecutive snapshots, excluding true change steps.

    High = the tracker keeps a stable partition within a regime (it does not flicker);
    a per-snapshot method that re-labels arbitrarily each step scores low.
    """
    cp = set(int(c) for c in (change_points or []))
    T = labels.shape[0]
    vals = [adjusted_rand_score(labels[t - 1], labels[t])
            for t in range(1, T) if t not in cp]
    return float(np.mean(vals)) if vals else float("nan")


def calibration_auroc(unc: np.ndarray, labels: np.ndarray, true: np.ndarray, K: int):
    """Pooled AUROC of 'predicted uncertainty ranks the misclassified nodes'.

    Returns (auroc, spearman, n_pos, n_total).  Pools all (node,time).
    """
    u_all, e_all = [], []
    T = labels.shape[0]
    for t in range(T):
        err, _ = best_match_errors(labels[t], true[t], K)
        u_all.append(unc[t])
        e_all.append(err)
    u = np.concatenate(u_all)
    e = np.concatenate(e_all)
    n_pos = int(e.sum())
    if n_pos == 0 or n_pos == len(e):
        return float("nan"), float("nan"), n_pos, len(e)
    auroc = float(roc_auc_score(e, u))
    rho = float(spearmanr(u, e).statistic)
    return auroc, rho, n_pos, len(e)


def reliability_curve(unc: np.ndarray, labels: np.ndarray, true: np.ndarray, K: int,
                      n_bins=5):
    """Return (bin_centers, observed_error_rate, counts) over pooled (node,time)."""
    u_all, e_all = [], []
    T = labels.shape[0]
    for t in range(T):
        err, _ = best_match_errors(labels[t], true[t], K)
        u_all.append(unc[t]); e_all.append(err)
    u = np.concatenate(u_all); e = np.concatenate(e_all)
    edges = np.linspace(0, 1, n_bins + 1)
    centers, rates, counts = [], [], []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (u >= lo) & (u < hi) if b < n_bins - 1 else (u >= lo) & (u <= hi)
        centers.append((lo + hi) / 2)
        counts.append(int(mask.sum()))
        rates.append(float(e[mask].mean()) if mask.sum() else float("nan"))
    return centers, rates, counts


def uncertainty_near_cp(unc: np.ndarray, true_cps, T):
    """Mean uncertainty at change-point snapshots vs non-change-point snapshots.

    Tests the secondary claim: uncertainty rises at reorganization times.
    """
    cp = set(int(c) for c in true_cps)
    near = [unc[t].mean() for t in range(T) if t in cp]
    far = [unc[t].mean() for t in range(T) if t not in cp]
    return (float(np.mean(near)) if near else float("nan"),
            float(np.mean(far)) if far else float("nan"))


def risk_coverage(unc: np.ndarray, labels: np.ndarray, true: np.ndarray, K: int,
                  coverages=(1.0, 0.9, 0.8, 0.7), seed=0):
    """Selective-prediction risk--coverage curve of the tracked assignment.

    Abstain on the most-uncertain nodes; report retained error at each coverage, and
    the retained error of a RANDOM abstention at coverage 0.8 as the control.  A
    calibrated uncertainty yields retained error decreasing as coverage drops and
    strictly below the random control.  Returns dict.
    """
    e_all, u_all = [], []
    T = labels.shape[0]
    for t in range(T):
        err, _ = best_match_errors(labels[t], true[t], K)
        e_all.append(err); u_all.append(unc[t])
    e = np.concatenate(e_all); u = np.concatenate(u_all)
    order = np.argsort(-u)
    out = {}
    for c in coverages:
        k = int(round((1.0 - c) * len(e)))
        keep = np.ones(len(e), bool)
        keep[order[:k]] = False
        out[f"cov_{c:.2f}"] = float(e[keep].mean()) if keep.any() else float("nan")
    rng = np.random.default_rng(seed)
    k = int(round(0.2 * len(e)))
    ridx = rng.choice(len(e), k, replace=False)
    rmask = np.ones(len(e), bool); rmask[ridx] = False
    out["random_cov_0.80"] = float(e[rmask].mean())
    # area under the risk-coverage curve (lower is better) over the given coverages
    covs = sorted(coverages)
    risks = [out[f"cov_{c:.2f}"] for c in covs]
    out["aurc"] = float(np.trapezoid(risks, covs)) if len(covs) > 1 else float("nan")
    return out


def paired_test(a, b):
    """Wilcoxon signed-rank on paired per-seed values; returns (stat, p, delta)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return float("nan"), 1.0, float(d.mean())
    try:
        stat, p = wilcoxon(a, b)
    except ValueError:
        stat, p = float("nan"), 1.0
    return float(stat), float(p), float(d.mean())
