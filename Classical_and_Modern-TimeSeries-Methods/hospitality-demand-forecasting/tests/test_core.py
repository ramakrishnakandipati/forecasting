import numpy as np
import pytest

from src.config import load_config
from src.data.synthetic_pms import generate_panel
from src.data.unconstraining import EMModel, em_censored_normal
from src.features.pace_features import Frame, build_features, comp_dates
from src.models.classical_pickup import additive_pickup, multiplicative_pickup
from src.models.reconciliation import mint_reconcile, summing_matrix


@pytest.fixture(scope="module")
def panel():
    cfg = load_config()
    cfg["data"]["n_days"] = 400
    return generate_panel(cfg)


def test_em_recovers_censored_normal():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 20, (1, 5000))
    x = np.minimum(y, 110)
    mu, sigma, _ = em_censored_normal(x, y > 110, np.ones_like(y, dtype=bool))
    assert mu[0] == pytest.approx(100, abs=1.0)
    assert sigma[0] == pytest.approx(20, abs=1.0)


def test_capacity_censoring_and_unconstraining(panel):
    n_segs = len(panel.segments)
    for p, cap in enumerate(panel.capacity):
        totals = panel.otb[p * n_segs:(p + 1) * n_segs].sum(axis=0)
        assert totals[panel.full_lead[p] >= 0, 0].max() <= cap
    assert panel.censored.any()
    star = EMModel.fit(panel, np.arange(400)).unconstrain(panel)
    assert (star[..., 0] >= panel.otb[..., 0] - 1e-3).all()
    assert np.array_equal(star[~panel.censored], panel.otb[~panel.censored])


def test_comparables_completed_before_forecast_date():
    d = np.array([300, 300, 300, 450])
    t = np.array([1, 14, 90, 30])
    comps = comp_dates(d, t, 400)
    assert (comps < (d - t)[:, None]).all()
    assert (comps < 400).all()
    assert (((d[:, None] - comps) % 7) == 0).all()


def test_features_ignore_the_future(panel):
    """Changing anything not yet known at d - t must leave the features unchanged."""
    s, d, t = np.array([1]), np.array([300]), np.array([21])
    before = build_features(Frame(panel, panel.otb, 400), s, d, t, np.array([0]))
    altered = panel.copy()
    for array in (altered.otb, altered.revenue):
        array[:, 300, :21] += 999  # later snapshots of the target date
        array[:, 301:] += 999      # later stay dates
    altered.otb[:, 279:300, 0] += 999  # stay dates not completed on the forecast date
    after = build_features(Frame(altered, altered.otb, 400), s, d, t, np.array([0]))
    np.testing.assert_array_equal(before, after)


def test_pickup_math():
    comp = np.array([[40.0, 20.0, 10.0]])  # leads 0, 1, 2
    otb_now, t = np.array([15.0]), np.array([2])
    assert additive_pickup(otb_now, comp, t)[0, 0] == 45.0
    assert multiplicative_pickup(otb_now, comp, t)[0, 0] == 60.0


def test_mint_is_coherent_and_preserves_coherent_input():
    s_mat = summing_matrix(2, 3)
    rng = np.random.default_rng(1)
    base = rng.uniform(10, 100, (len(s_mat), 4))
    out = mint_reconcile(base, s_mat, np.diag(rng.uniform(1, 5, len(s_mat))))
    np.testing.assert_allclose(out, s_mat @ out[3:], rtol=1e-8)
    coherent = s_mat @ rng.uniform(10, 100, (6, 4))
    np.testing.assert_allclose(mint_reconcile(coherent, s_mat, np.eye(len(s_mat))), coherent, rtol=1e-8)
