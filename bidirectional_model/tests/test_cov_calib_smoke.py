"""Smoke tests for the v2-retrain MDN density-calibration additions (§B2 item 1).

Covers both prongs:
  - the in-training interval-coverage term (loss.coverage_calibration_loss +
    the JointLossConfig.cov_calib_weight wiring, default-off byte-identity);
  - the post-hoc variance-temperature scaler (eval_field.fit_variance_temperature
    et al.) on a synthetic known-answer mixture.

CPU-only, synthetic tensors, no pipeline artifacts touched.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bidirectional_model.eval_field import (
    _coverage_stats,
    _mc_hpd_mass,
    _scale_mdn_variance,
    fit_variance_temperature,
)
from bidirectional_model.loss import (
    JointLossConfig,
    coverage_calibration_loss,
    mdn_hpd_mass_at_truth,
)
from bidirectional_model.model import MDNParams


def _make_mixture(B: int = 256, K: int = 3, sigma: float = 0.05, seed: int = 0):
    """A synthetic (params, truths) pair with truths drawn FROM the mixture."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, K, generator=g) * 0.5
    means = (torch.rand(B, K, 2, generator=g) - 0.5) * 1.0
    tril = torch.zeros(B, K, 2, 2)
    tril[..., 0, 0] = sigma
    tril[..., 1, 1] = sigma
    params = MDNParams(logits=logits, means=means, scale_tril=tril)
    mix = torch.distributions.Categorical(logits=logits)
    comp = torch.distributions.MultivariateNormal(loc=means, scale_tril=tril)
    torch.manual_seed(seed + 1)
    truths = torch.distributions.MixtureSameFamily(mix, comp).sample()
    return params, truths


# ---------------------------------------------------------------------------
# In-training coverage term
# ---------------------------------------------------------------------------
def test_config_default_off():
    cfg = JointLossConfig()
    assert cfg.cov_calib_weight == 0.0, (
        "cov_calib_weight must default to 0 — the objective is byte-identical "
        "unless the v2 retrain enables it explicitly"
    )


def test_hpd_mass_roughly_uniform_when_calibrated():
    params, truths = _make_mixture()
    torch.manual_seed(7)
    u = mdn_hpd_mass_at_truth(params, truths, n_samples=256, logp_temp=0.0)
    assert u.shape == (truths.shape[0],)
    assert float(u.min()) >= 0.0 and float(u.max()) <= 1.0
    # calibrated => u ~ Uniform(0,1): mean near 0.5, cov@90 near 0.9
    assert abs(float(u.mean()) - 0.5) < 0.08
    assert abs(float((u <= 0.9).float().mean()) - 0.9) < 0.07


def test_coverage_loss_discriminates_overconfidence():
    params, truths = _make_mixture()
    overconf = MDNParams(
        logits=params.logits, means=params.means, scale_tril=params.scale_tril * 0.4
    )
    torch.manual_seed(11)
    l_cal = coverage_calibration_loss(params, truths, n_samples=256)
    torch.manual_seed(11)
    l_over = coverage_calibration_loss(overconf, truths, n_samples=256)
    assert l_cal is not None and l_over is not None
    assert torch.isfinite(l_cal) and torch.isfinite(l_over)
    assert float(l_over) > float(l_cal) * 2, (
        f"the coverage term must penalize an overconfident mixture much harder "
        f"than a calibrated one (calibrated {float(l_cal):.5f} vs "
        f"overconfident {float(l_over):.5f})"
    )


def test_coverage_loss_gradient_flows():
    params, truths = _make_mixture(B=64)
    raw = params.scale_tril.clone() * 0.5
    raw.requires_grad_(True)
    p = MDNParams(logits=params.logits, means=params.means, scale_tril=raw)
    torch.manual_seed(3)
    loss = coverage_calibration_loss(p, truths, n_samples=64)
    assert loss is not None
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert float(raw.grad.abs().sum()) > 0.0, "no gradient reached the mixture scales"


def test_coverage_loss_none_on_tiny_batch():
    params, truths = _make_mixture(B=4)
    assert coverage_calibration_loss(params, truths) is None


# ---------------------------------------------------------------------------
# Post-hoc variance-temperature scaler
# ---------------------------------------------------------------------------
def test_posthoc_scaler_recovers_injected_temperature():
    params, truths = _make_mixture(B=400)
    overconf = _scale_mdn_variance(params, 0.5)  # 2x too tight
    before = _coverage_stats(_mc_hpd_mass(overconf, truths, n_samples=256, seed=1))
    assert before["coverage_at_nominal_90"] < 0.8
    s, table = fit_variance_temperature(
        overconf, truths, target_level=0.9, s_min=0.5, s_max=8.0, s_steps=21,
        n_samples=256, seed=1,
    )
    assert len(table) == 21
    assert 1.4 <= s <= 3.0, f"expected s ~ 2, got {s:.3f}"
    after = _coverage_stats(
        _mc_hpd_mass(_scale_mdn_variance(overconf, s), truths, n_samples=256, seed=2)
    )
    assert abs(after["coverage_at_nominal_90"] - 0.9) < 0.06


def test_scaler_leaves_means_and_weights_untouched():
    params, _ = _make_mixture(B=32)
    scaled = _scale_mdn_variance(params, 3.0)
    assert torch.equal(scaled.logits, params.logits)
    assert torch.equal(scaled.means, params.means)
    assert torch.allclose(scaled.scale_tril, params.scale_tril * 3.0)


def test_mc_hpd_deterministic_per_seed():
    params, truths = _make_mixture(B=64)
    u1 = _mc_hpd_mass(params, truths, n_samples=128, seed=5)
    u2 = _mc_hpd_mass(params, truths, n_samples=128, seed=5)
    np.testing.assert_array_equal(u1, u2)


def test_fit_variance_temperature_rejects_bad_args():
    params, truths = _make_mixture(B=32)
    with pytest.raises(ValueError):
        fit_variance_temperature(params, truths, target_level=1.5)
    with pytest.raises(ValueError):
        fit_variance_temperature(params, truths, s_min=2.0, s_max=1.0)
