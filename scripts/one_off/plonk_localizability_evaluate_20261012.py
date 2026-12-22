"""Bounded Monte Carlo evaluation of continuous densities conditioned on Switzerland.

The density head lives in normalized R².  This evaluator explicitly conditions
it on a supplied national polygon in EPSG:2056 and reports densities per km².
No query coordinate enters the model: truth is used only for scoring and HPD.
The polygon is an integration support, never a geographic label/class.

A pilot determines each query's final sample count, but its draws are discarded.
The final count is fixed before measurement draws, avoiding optional-stopping
bias in the inside-mass estimator.  Reported errors are Monte Carlo errors only,
not predictive, parameter, acquisition or geographic-sampling uncertainty.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import shapely
import torch


DEFAULT_RADII_KM = (1.0, 5.0, 20.0, 50.0, 100.0)


def _one(params, row: int):
    return type(params)(logits=params.logits[row:row + 1],
                        means=params.means[row:row + 1],
                        scale_tril=params.scale_tril[row:row + 1])


def _numpy(tensor):
    return tensor.detach().cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor)


def _wilson(success: int, count: int, z: float = 1.959963984540054):
    if not count:
        return (float('nan'), float('nan'))
    p = success / count
    den = 1 + z * z / count
    mid = (p + z * z / (2 * count)) / den
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def _default_functions():
    from scripts.one_off.plonk_localizability_density_20261012 import log_prob, sample
    return sample, log_prob


@torch.no_grad()
def evaluate_conditioned(
    params,
    truth_normalized,
    polygon,
    xy_center,
    xy_scale,
    generator,
    *,
    pilot_samples: int = 256,
    min_samples: int = 1024,
    max_samples: int = 16384,
    min_accepted: int = 512,
    relative_z_error: float = 0.03,
    return_samples: bool = False,
    max_return_samples: int = 2048,
    radii_km=DEFAULT_RADII_KM,
    log_prob_chunk_size: int = 256,
    sample_fn: Callable | None = None,
    log_prob_fn: Callable | None = None,
):
    """Evaluate a batch with bounded per-query memory and explicit missingness.

    ``params`` is MDNParams; normalized coordinates map to LV95 metres as
    ``xy_center + xy_scale * xy``.  ``xy_scale`` is positive scalar or length 2.
    ``truth_normalized`` is [B,2], or None.  The generator must be a seeded torch
    generator on the parameter device.  For fixed-budget tuning, use
    ``pilot_samples=0, min_samples=max_samples=512, min_accepted=64``.

    A sample budget cap is computational, not evidence for or against structure.
    Too few in-polygon samples leaves conditional outputs NaN, including NLL.
    Outside-polygon truth has conditional log-density -inf and NLL +inf; it is
    not clipped to the border.  Returned sample maps are optional, independently
    subsampled for display, and never used instead of all accepted metric draws.

    HPD ranks randomize exactly tied densities.  Pair-distance probabilities use
    randomly shuffled disjoint pairs of accepted samples, requiring O(S) work.
    """
    if sample_fn is None or log_prob_fn is None:
        default_sample, default_log_prob = _default_functions()
        sample_fn = sample_fn or default_sample
        log_prob_fn = log_prob_fn or default_log_prob
    if not (0 <= pilot_samples and 1 <= min_samples <= max_samples and min_accepted >= 2):
        raise ValueError('Invalid Monte Carlo budget')
    if relative_z_error <= 0 or max_return_samples < 0 or log_prob_chunk_size < 1:
        raise ValueError('Invalid precision, map sample count or density chunk size')
    if polygon is None or polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
        raise ValueError('A nonempty valid LV95 national polygon is required')
    center = np.asarray(xy_center, dtype=np.float64)
    scale = np.broadcast_to(np.asarray(xy_scale, dtype=np.float64), (2,)).copy()
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Coordinate transform must have finite center and positive scales')
    radii = np.asarray(radii_km, dtype=np.float64)
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError('Pair-distance radii must be finite and nonnegative')
    B = len(params.logits)
    device, dtype = params.means.device, params.means.dtype
    truth = None if truth_normalized is None else torch.as_tensor(truth_normalized, dtype=dtype, device=device)
    if truth is not None and (tuple(truth.shape) != (B, 2) or not bool(torch.isfinite(truth).all())):
        raise ValueError('truth_normalized must be finite [B,2]')
    # Densities transform from normalized units to km² through this Jacobian.
    log_area_scale_km2 = float(np.log(scale).sum() - math.log(1e6))
    raw_truth = None if truth is None else _numpy(log_prob_fn(params, truth, chunk_size=log_prob_chunk_size)).astype(float)
    inside_truth = None if truth is None else np.asarray(shapely.intersects_xy(
        polygon, *(_numpy(truth).astype(np.float64) * scale + center).T), dtype=bool)
    names = ('inside_fraction', 'outside_fraction', 'inside_fraction_se',
             'log_prob_truth_raw_km2', 'log_prob_truth_conditioned_km2', 'nll_conditioned_km2',
             'entropy_nats', 'entropy_bits', 'entropy_se_nats', 'entropy_se_bits',
             'effective_area_km2', 'hpd_mass_at_truth', 'hpd_mass_se',
             'hpd_tie_mass', 'accepted_log_density_variance')
    out = {name: np.full(B, np.nan, dtype=np.float64) for name in names}
    out.update(schema='swiss-conditioned-continuous-density-mc-v1',
               status=np.full(B, 'insufficient_polygon_samples', dtype=object),
               n_draws=np.zeros(B, dtype=np.int64), n_accepted=np.zeros(B, dtype=np.int64),
               inside_fraction_interval95=np.full((B, 2), np.nan),
               pair_distance_radii_km=radii,
               pair_distance_exceedance=np.full((B, len(radii)), np.nan),
               pair_distance_exceedance_se=np.full((B, len(radii)), np.nan),
               pair_distance_exceedance_interval95=np.full((B, len(radii), 2), np.nan),
               n_independent_pairs=np.zeros(B, dtype=np.int64),
               truth_inside_polygon=inside_truth,
               polygon_area_km2=float(polygon.area / 1e6),
               coordinate_area_scale_km2=float(np.prod(scale) / 1e6),
               sample_budget=dict(pilot_samples=pilot_samples, min_samples=min_samples,
                                  max_samples=max_samples, min_accepted=min_accepted,
                                  relative_z_error=relative_z_error),
               error_meaning='Monte Carlo standard errors; independent pilot allocation; no parameter or sampling-population uncertainty',
               conditioning='q_D(s|z)=1_D(s) q(s|z)/Z_D(z), density per square kilometre',
               hpd_ties='uniform random rank within exactly equal-density mass',
               pair_rule='random disjoint pairs of accepted iid draws; strict distance exceedance')
    if return_samples:
        out['accepted_samples_lv95'] = [np.empty((0, 2), dtype=np.float64) for _ in range(B)]
    if raw_truth is not None:
        out['log_prob_truth_raw_km2'][:] = raw_truth - log_area_scale_km2
    # Bounds and coordinate tests use float64 metres; model math stays in its
    # declared normalized dtype.  intersects_xy includes polygon boundaries.
    def in_polygon(samples):
        xy = _numpy(samples).astype(np.float64) * scale + center
        keep = np.asarray(shapely.intersects_xy(polygon, xy[:, 0], xy[:, 1]), dtype=bool)
        return xy, keep

    for row in range(B):
        par = _one(params, row)
        count = min_samples
        if pilot_samples:
            pilot = sample_fn(par, pilot_samples, generator=generator)[0]
            _, pilot_keep = in_polygon(pilot)
            lower, _ = _wilson(int(pilot_keep.sum()), pilot_samples)
            if lower <= 0:
                count = max_samples
            else:
                # Conservative pilot lower bound makes undershooting the
                # desired accepted count less likely. Final draws are fresh.
                want_accept = math.ceil(min_accepted / lower)
                want_precision = math.ceil((1 - lower) / (lower * relative_z_error ** 2))
                count = min(max_samples, max(min_samples, want_accept, want_precision))
        draws = sample_fn(par, count, generator=generator)[0]
        xy, keep = in_polygon(draws)
        accepted = int(keep.sum())
        Z = accepted / count
        out['n_draws'][row] = count
        out['n_accepted'][row] = accepted
        out['inside_fraction'][row] = Z
        out['outside_fraction'][row] = 1 - Z
        out['inside_fraction_se'][row] = math.sqrt(Z * (1 - Z) / count)
        out['inside_fraction_interval95'][row] = _wilson(accepted, count)
        if accepted < min_accepted:
            continue
        accepted_xy = xy[keep]
        accepted_t = draws[torch.as_tensor(keep, device=device)]
        lp = _numpy(log_prob_fn(par, accepted_t, shared=True, chunk_size=log_prob_chunk_size))[0].astype(np.float64)
        if not np.isfinite(lp).all():
            out['status'][row] = 'nonfinite_density_on_own_samples'
            continue
        logZ = math.log(Z)
        entropy = -float(lp.mean()) + logZ + log_area_scale_km2
        lp_variance = float(lp.var(ddof=1))
        # Conditional mark values and acceptance count are uncorrelated to
        # first order under fixed sample count. Delta-method approximation.
        entropy_se = math.sqrt(lp_variance / accepted + (1 - Z) / (count * Z))
        out['status'][row] = 'ok'
        out['entropy_nats'][row] = entropy
        out['entropy_bits'][row] = entropy / math.log(2)
        out['entropy_se_nats'][row] = entropy_se
        out['entropy_se_bits'][row] = entropy_se / math.log(2)
        out['effective_area_km2'][row] = math.exp(entropy) if entropy < 709 else float('inf')
        out['accepted_log_density_variance'][row] = lp_variance
        if raw_truth is not None:
            if not inside_truth[row]:
                out['log_prob_truth_conditioned_km2'][row] = -np.inf
                out['nll_conditioned_km2'][row] = np.inf
                out['hpd_mass_at_truth'][row] = 1.0
                out['hpd_mass_se'][row] = 0.0
                out['hpd_tie_mass'][row] = 0.0
                out['status'][row] = 'truth_outside_polygon'
            else:
                log_truth = raw_truth[row] - logZ - log_area_scale_km2
                out['log_prob_truth_conditioned_km2'][row] = log_truth
                out['nll_conditioned_km2'][row] = -log_truth
                greater, tied = lp > raw_truth[row], lp == raw_truth[row]
                tie_rank = float(torch.rand((), generator=generator, device=device)) if tied.any() else 0.0
                ranks = greater.astype(float) + tie_rank * tied.astype(float)
                out['hpd_mass_at_truth'][row] = ranks.mean()
                out['hpd_mass_se'][row] = ranks.std(ddof=1) / math.sqrt(accepted)
                out['hpd_tie_mass'][row] = tied.mean()
        # Randomly permute once, then use nonoverlapping pairs: unlike reuse of
        # a small sample cloud, these pair indicators have ordinary MC errors.
        order = _numpy(torch.randperm(accepted, generator=generator, device=device))
        npairs = accepted // 2
        pair_xy = accepted_xy[order[:2 * npairs]].reshape(npairs, 2, 2)
        distances = np.linalg.norm(pair_xy[:, 0] - pair_xy[:, 1], axis=1) / 1000
        counts = (distances[:, None] > radii[None, :]).sum(0)
        probs = counts / npairs
        out['n_independent_pairs'][row] = npairs
        out['pair_distance_exceedance'][row] = probs
        out['pair_distance_exceedance_se'][row] = np.sqrt(probs * (1 - probs) / npairs)
        out['pair_distance_exceedance_interval95'][row] = np.asarray([_wilson(int(k), npairs) for k in counts])
        if return_samples:
            out['accepted_samples_lv95'][row] = accepted_xy[order[:max_return_samples]].copy()
    return out


def selftest():
    """Small known-answer checks; no corpus reads, fitting, or GPU work."""
    from bidirectional_model.model import MDNParams
    from scripts.one_off.plonk_localizability_density_20261012 import log_prob, sample
    from shapely.geometry import box
    params = MDNParams(logits=torch.zeros(1, 1, dtype=torch.float64),
                       means=torch.zeros(1, 1, 2, dtype=torch.float64),
                       scale_tril=torch.eye(2, dtype=torch.float64).reshape(1, 1, 2, 2))
    gaussian = evaluate_conditioned(params, [[0.0, 0.0]], box(-10000, -10000, 10000, 10000),
                                   [0, 0], 1000, torch.Generator().manual_seed(421),
                                   pilot_samples=0, min_samples=20000, max_samples=20000,
                                   min_accepted=512, sample_fn=sample, log_prob_fn=log_prob)
    expected = math.log(2 * math.pi * math.e)  # isotropic sigma=1 km
    assert gaussian['status'][0] == 'ok'
    assert abs(gaussian['entropy_nats'][0] - expected) < 5 * gaussian['entropy_se_nats'][0]
    assert abs(gaussian['nll_conditioned_km2'][0] - math.log(2 * math.pi)) < 1e-10
    assert gaussian['hpd_mass_at_truth'][0] == 0
    # Exact uniform density on [-1,1]^2; conditioning on its left/right-centred
    # half leaves a 2 km² rectangle. Constant density makes entropy analytic.
    def uniform_sample(p, n_samples, generator):
        return 2 * torch.rand((len(p.logits), n_samples, 2), dtype=torch.float64, generator=generator) - 1
    def uniform_log_prob(p, locations, shared=False, chunk_size=256):
        shape = (len(p.logits), len(locations)) if shared else (len(p.logits),)
        return torch.full(shape, -math.log(4), dtype=torch.float64)
    uniform = evaluate_conditioned(params, [[0.0, 0.0]], box(-500, -1000, 500, 1000),
                                  [0, 0], 1000, torch.Generator().manual_seed(812),
                                  pilot_samples=0, min_samples=20000, max_samples=20000,
                                  sample_fn=uniform_sample, log_prob_fn=uniform_log_prob,
                                  return_samples=True, max_return_samples=128)
    assert uniform['status'][0] == 'ok'
    assert abs(uniform['inside_fraction'][0] - .5) < 5 * uniform['inside_fraction_se'][0]
    assert abs(uniform['entropy_nats'][0] - math.log(2)) < 5 * uniform['entropy_se_nats'][0]
    assert np.isclose(uniform['effective_area_km2'][0], 4 * uniform['inside_fraction'][0])
    assert uniform['accepted_samples_lv95'][0].shape == (128, 2)
    assert np.all(np.diff(uniform['pair_distance_exceedance'][0]) <= 0)
    assert uniform['hpd_tie_mass'][0] == 1
    missing = evaluate_conditioned(params, [[0, 0]], box(1000000, 1000000, 1000001, 1000001),
                                   [0, 0], 1000, torch.Generator().manual_seed(913),
                                   pilot_samples=16, min_samples=32, max_samples=64,
                                   min_accepted=16, sample_fn=sample, log_prob_fn=log_prob)
    assert missing['status'][0] == 'insufficient_polygon_samples'
    assert np.isnan(missing['entropy_nats'][0]) and missing['n_draws'][0] == 64
    return dict(gaussian_entropy_nats=float(gaussian['entropy_nats'][0]),
                gaussian_expected_nats=expected,
                uniform_area_km2=float(uniform['effective_area_km2'][0]),
                missing_status=str(missing['status'][0]), passed=True)


if __name__ == '__main__':
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if sys.argv[1:] != ['--selftest']:
        raise SystemExit('Usage: python plonk_localizability_evaluate_20261012.py --selftest')
    print(json.dumps(selftest(), indent=2))
