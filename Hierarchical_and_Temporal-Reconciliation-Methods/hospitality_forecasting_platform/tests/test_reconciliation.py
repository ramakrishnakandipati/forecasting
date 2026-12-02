"""Mathematical assertions: S*b = y_tilde, Rev = RN * ADR, and out-of-sample improvement."""
import numpy as np
import pytest

from src.reconciliation import hierarchy as H
from src.reconciliation.mint import METHODS, mint, mint_projection, reconcile, shrinkage_covariance
from src.reconciliation.volume_rate import coherence_audit, volume_rate


def _correlated(rng, n):
    """Incoherent but unbiased forecast errors with unequal, correlated noise."""
    a = rng.normal(size=(H.N_NODES, H.N_NODES))
    cov = a @ a.T / H.N_NODES + np.diag(rng.uniform(0.2, 4.0, H.N_NODES))
    return rng.multivariate_normal(np.zeros(H.N_NODES), cov, size=n)


def test_summing_matrix():
    assert H.S.shape == (21, 16)
    assert set(np.unique(H.S)) == {0.0, 1.0}
    assert H.S[0].sum() == 16
    assert (H.S[1:5].sum(axis=1) == 4).all()
    assert (H.S[5:] == np.eye(16)).all()


@pytest.mark.parametrize("horizon,n_open", [(1, 4), (8, 4), (9, 8), (31, 8), (32, 12), (92, 16)])
def test_open_structure(horizon, n_open):
    rows, cols, s = H.open_structure(horizon)
    assert len(cols) == n_open and s.shape == (len(rows), n_open)
    assert np.linalg.matrix_rank(s) == n_open


def test_projection_properties():
    w, _ = shrinkage_covariance(_correlated(np.random.default_rng(0), 400))
    g = mint_projection(H.S, w)
    np.testing.assert_allclose(g @ H.S, np.eye(16), atol=1e-8)          # unbiasedness
    p = H.S @ g
    np.testing.assert_allclose(p @ p, p, atol=1e-8)                      # idempotent
    coherent = H.S @ np.random.default_rng(1).uniform(1, 50, (16, 3))
    np.testing.assert_allclose(mint(coherent, H.S, w), coherent, atol=1e-8)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_is_coherent(method):
    rng = np.random.default_rng(2)
    base = rng.uniform(0, 100, (21, 5))
    w, _ = shrinkage_covariance(_correlated(rng, 300))
    out = reconcile(base, H.S, method, w=w, proportions=rng.uniform(0.1, 1, 16))
    np.testing.assert_allclose(out, H.S @ out[-16:], atol=1e-9)
    assert (out >= 0).all()


def test_revenue_identity_with_empty_cells():
    rng = np.random.default_rng(3)
    rn = rng.uniform(0, 40, (16, 10))
    rn[::3] = 0.0
    adr = rng.uniform(90, 300, (16, 10))
    all_rn, rev, rate = volume_rate(rn, rn * adr)
    audit = coherence_audit(all_rn, rev, rate)
    assert audit["coherent"], audit
    np.testing.assert_allclose(rev, all_rn * rate, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mint_lowers_out_of_sample_error(seed):
    """With unbiased base forecasts, MinT reduces expected error. Checked on unseen draws."""
    rng = np.random.default_rng(seed)
    errors = _correlated(rng, 4000)
    w, _ = shrinkage_covariance(errors[:2000])
    truth = H.S @ rng.uniform(200, 400, (16, 2000))
    base = truth + errors[2000:].T
    reconciled = mint(base, H.S, w)
    for score in (lambda f: np.sqrt(np.mean((f - truth) ** 2)),
                  lambda f: np.abs(f - truth).sum() / truth.sum()):
        assert score(reconciled) < score(base)


def test_pipeline_mint_beats_base_out_of_sample(trained):
    _, result = trained
    rows = {r["method"]: r for r in result["metrics"]["levels"]
            if r["level"] == "All nodes" and r["target"] == "room_nights"}
    assert rows["mint"]["wape"] < rows["base"]["wape"]
    assert rows["mint"]["rmse"] < rows["base"]["rmse"]


def test_pipeline_coherence(trained):
    _, result = trained
    for method in METHODS:
        assert result["metrics"]["coherence"][method]["coherent"]
    assert not result["metrics"]["coherence"]["base"]["coherent"]
