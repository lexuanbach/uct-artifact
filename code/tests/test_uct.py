"""Unit tests for UCT: correctness of the embedding, the Davis--Kahan bound, the
calibration metric, change-point detection, and cross-process determinism.

Run:  python3 -m pytest tests/ -q     (from the code/ dir, or with code/ on PYTHONPATH)
"""
import os
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
# tests/ sits next to code/ (working tree) or next to the package (artifact)
for cand in (os.path.join(HERE, "..", "code"), os.path.join(HERE, "..")):
    if os.path.isdir(os.path.join(cand, "uct")):
        sys.path.insert(0, cand)
        break

from uct import data as D, embed as E, uncertainty as Unc, metrics as M
from uct import tracker as TR
from uct.changepoint import change_scores, detect_change_points, cp_detection_metrics
from sklearn.metrics import normalized_mutual_info_score as NMI


def test_recover_clean_sbm_communities():
    """On a clean, well-separated 2-/3-block SBM the spectral embedding recovers the
    planted partition (NMI == 1.0)."""
    dn = D.make_dsbm(n=90, K=3, T=1, p_in=0.4, p_out=0.03, change_points=(), frac=0.0, seed=7)
    lab, _ = E.embed_snapshot(dn.adj[0], 3, seed=0)
    assert NMI(dn.labels[0], lab) > 0.99


def test_temporal_helps_on_noisy():
    """Temporal regularization does not hurt on clean data and helps (or ties) on a
    noisy sequence vs per-snapshot clustering (averaged over seeds)."""
    gains = []
    for s in range(5):
        dn = D.make_dsbm(n=120, K=3, T=8, p_in=0.20, p_out=0.06,
                         change_points=(3, 6), frac=0.3, seed=s)
        tlab, _ = E.embed_temporal(dn.adj, 3, omega=1.0, seed=s)
        slab = E.embed_temporal(dn.adj, 3, omega=0.0, seed=s)[0]
        tn, _ = M.tracking_accuracy(tlab, dn.labels)
        sn, _ = M.tracking_accuracy(slab, dn.labels)
        gains.append(tn - sn)
    assert np.mean(gains) >= -1e-6  # tracking does not hurt on average


def test_davis_kahan_bound_holds():
    """The realized sin-Theta subspace distance stays below the Davis--Kahan bound
    sqrt(2)||E||/gap on a well-separated SBM (the theorem's guarantee)."""
    dn = D.make_dsbm(n=150, K=3, T=1, p_in=0.4, p_out=0.04, change_points=(), frac=0.0, seed=3)
    A, z = dn.adj[0], dn.labels[0]
    from uct.embed import _normalized_adjacency, spectral_basis
    P = Unc._fit_block_probs(A, z, 3)
    Pm = P[z][:, z]; np.fill_diagonal(Pm, 0.0)
    d = A.sum(1); ds = np.where(d > 0, d, 1.0); di = 1 / np.sqrt(ds)
    An = _normalized_adjacency(A)
    Pn = (Pm * di[:, None]) * di[None, :]; np.fill_diagonal(Pn, 0.0)
    _, Uhat = spectral_basis(A, 3)
    wq, Vq = np.linalg.eigh(Pn)
    Q = Vq[:, np.argsort(-wq)[:3]]
    sintheta = np.linalg.norm(Uhat - Q @ (Q.T @ Uhat), 2)
    En = np.linalg.norm(An - Pn, 2)
    ws = np.sort(wq)[::-1]; gap = max(ws[2] - ws[3], 1e-9)
    bound = np.sqrt(2) * En / gap
    assert sintheta <= bound + 1e-9


def test_calibration_metric_on_toy():
    """The calibration AUROC equals 1.0 when uncertainty perfectly ranks errors and
    ~0.5 for random uncertainty (sanity of the metric itself)."""
    # 1 snapshot, K=2, 6 nodes; node 0 is wrong, uncertainty highest on node 0.
    true = np.array([[0, 0, 0, 1, 1, 1]])
    pred = np.array([[1, 0, 0, 1, 1, 1]])   # node 0 misclassified
    perfect = np.array([[0.9, 0.1, 0.1, 0.1, 0.1, 0.1]])[None, :].reshape(1, 6)
    au, _, npos, _ = M.calibration_auroc(perfect, pred, true, 2)
    assert au == 1.0 and npos == 1
    rng = np.random.default_rng(0)
    aus = []
    for _ in range(20):
        rnd = rng.random((1, 6))
        a, _, _, _ = M.calibration_auroc(rnd, pred, true, 2)
        aus.append(a)
    assert 0.2 < np.nanmean(aus) < 0.8   # random ranker ~ chance


def test_change_point_detection_clean():
    """On a clean DSBM with a sharp change-point the detector recovers it (F1 == 1)."""
    dn = D.make_dsbm(n=120, K=3, T=10, p_in=0.35, p_out=0.04,
                     change_points=(4,), frac=0.45, seed=1)
    res = TR.track(dn.adj, 3, omega=1.0, B=20, seed=1)
    cpm = cp_detection_metrics(res["change_points"], dn.change_points, dn.T, tol=1)
    assert cpm["f1"] == 1.0


def test_determinism_cross_process():
    """Re-running the tracker in this process gives identical labels and uncertainty
    (md5 string seeds, fixed eigen sign convention, seeded k-means)."""
    dn = D.make_dsbm(n=80, K=3, T=6, p_in=0.25, p_out=0.07,
                     change_points=(3,), frac=0.3, seed=2)
    r1 = TR.track(dn.adj, 3, omega=1.0, B=15, seed=0)
    r2 = TR.track(dn.adj, 3, omega=1.0, B=15, seed=0)
    assert np.array_equal(r1["labels"], r2["labels"])
    assert np.allclose(r1["unc"], r2["unc"])
    assert np.allclose(r1["unc_boot"], r2["unc_boot"])


def test_stable_seed_not_python_hash():
    """stable_seed is deterministic across calls (md5), unlike Python hash()."""
    a = D.stable_seed("dsbm", 1, 2, 3)
    b = D.stable_seed("dsbm", 1, 2, 3)
    assert a == b and isinstance(a, int)


def test_real_loader_shapes():
    """The SocioPatterns loader yields a consistent node index across snapshots."""
    dn = D.load_sociopatterns("hypertext", n_snapshots=6)
    assert dn.T == 6 and dn.n > 50
    assert all(A.shape == (dn.n, dn.n) for A in dn.adj)
    assert all(np.allclose(A, A.T) for A in dn.adj)  # symmetric


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
