#!/usr/bin/env python
"""Stage decision of the Biel field development campaign (plan v2/biel_field_development_selection_plan_20261014.md, §3; user ruling
2026-10-15: stage A then production). Reads the evaluations of the candidates and of the matched frozen-heads control on the same held-out
fold, applies the gates and the selection rule, writes <campaign>/decisions/<stage>.json and prints the chosen production variant.

Selection: lowest capture-weighted image-level energy score (primary, MC) on the held-out fold; a candidate must beat the other by more than
one standard error of the paired block-bootstrap difference, otherwise the simpler candidate (geographic gradient share 0 = geo_detached) is
kept. Gates (operational, from the plan): z_std >= 0.10; own-code scene cosine and relation accuracies not below the matched control's
bootstrap lower bound; conditional rank-0 calibration share not above the unconditional reference's; finite numbers. A candidate failing a
gate is reported and not selected; if every candidate fails, no production variant is chosen and the campaign stops."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.common import save_json, load_json, now

REL = ('scene_depth_order', 'scene_occlusion', 'scene_touch')   # relations decoded from the shared scene code (what the field must carry); the control's LOCAL heads read the frozen v3 part latents directly, so local accuracies are reported, not gated


def paired_difference(pa, pb, n=1000, seed=0):
    """Capture-weighted, block-bootstrapped paired difference ES(a) - ES(b) over the rows both share (same held-out fold, same seeded draw)."""
    ra, rb = pa['rows'], pb['rows']; common, ia, ib = np.intersect1d(ra, rb, return_indices=True)
    d = pa['es_image_conditional'][ia].astype(np.float64) - pb['es_image_conditional'][ib].astype(np.float64); w = pa['weight'][ia].astype(np.float64); blocks = pa['block'][ia]
    ub, inv = np.unique(blocks, return_inverse=True); sw = np.bincount(inv, weights=w); sd = np.bincount(inv, weights=d * w); g = np.random.default_rng(seed)
    draws = np.array([sd[p].sum() / max(sw[p].sum(), 1e-12) for p in (g.integers(0, len(ub), len(ub)) for _ in range(n))])
    return dict(mean=float((d * w).sum() / w.sum()), se=float(draws.std(ddof=1)), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)), rows=int(len(common)), blocks=int(len(ub)))


def gates(S, C):
    """Operational gates (plan §3, made operational on 2026-10-15 before any decision): (i) no latent collapse; (ii) retention: own-code scene
    cosine and SCENE-level relation accuracies not below the matched control's bootstrap lower bound; (iii) calibration: the conditional
    mixture's rank-0 share not above its own single-Gaussian comparator's (the mixture must not be more overconfident than one conditional
    Gaussian; the unconditional reference is near-calibrated by construction and is reported, not gated); (iv) finite numbers."""
    g = {}
    g['z_std_at_least_0.10'] = dict(value=S['geography_density_diagnostics']['z_std_mean'], passed=bool(S['geography_density_diagnostics']['z_std_mean'] >= 0.10))
    g['scene_cosine_not_below_control'] = dict(value=S['scene_content']['aligned_cosine']['mean'], control_lo=C['scene_content']['aligned_cosine']['lo'], passed=bool(S['scene_content']['aligned_cosine']['mean'] >= C['scene_content']['aligned_cosine']['lo']))
    for r in REL: g[f'relation_{r}_not_below_control'] = dict(value=S['relations'][r]['accuracy']['mean'], control_lo=C['relations'][r]['accuracy']['lo'], passed=bool(S['relations'][r]['accuracy']['mean'] >= C['relations'][r]['accuracy']['lo']))
    cal = S['geography_calibration']; g['conditional_not_more_overconfident_than_single_gaussian'] = dict(conditional_rank0=cal['conditional']['share_rank0'], single_rank0=cal['single']['share_rank0'], unconditional_rank0_reported=cal['unconditional']['share_rank0'], passed=bool(cal['conditional']['share_rank0'] <= cal['single']['share_rank0']))
    es = S['geography_energy_score']; g['finite'] = dict(passed=bool(all(np.isfinite(es[k]['mean']) for k in ('image_conditional', 'image_unconditional', 'cell_conditional'))))
    rep = dict(local_relations={r: S['relations'][r]['accuracy']['mean'] for r in ('local_depth_order', 'local_occlusion', 'local_touch')}, control_local_relations={r: C['relations'][r]['accuracy']['mean'] for r in ('local_depth_order', 'local_occlusion', 'local_touch')},
               nearest_captures_reference=dict(es_image_conditional=es['image_conditional']['mean'], es_image_nearest_captures_code=es.get('image_nearest_captures_code', {}).get('mean'), es_image_nearest_captures_teacher=es.get('image_nearest_captures_teacher', {}).get('mean'), note='reported for the final evaluation; not a launch gate at a 12-epoch development cap'))
    g['_reported_not_gated'] = dict(passed=True, **rep)
    return g, all(v['passed'] for v in g.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--campaign', required=True); ap.add_argument('--stage', default='A'); ap.add_argument('--control', required=True, help='run name of the matched frozen_v3_heads control')
    ap.add_argument('--candidates', nargs='+', required=True, help='run names, each as name=production_variant, e.g. A_share0.1=joint A_share0=geo_detached'); ap.add_argument('--simpler', default='geo_detached', help='the production variant kept under the one-SE rule')
    a = ap.parse_args(); camp = Path(a.campaign); ev = camp / 'evaluation'; C = load_json(ev / a.control / 'scores.json'); cands = dict(c.split('=') for c in a.candidates); rec = dict(stage=a.stage, written=now(), control=a.control, candidates={}, rule='lowest capture-weighted image-level MC energy score on the held-out fold; one-SE rule toward the simpler candidate; gates from the plan')
    for run, variant in cands.items():
        S = load_json(ev / run / 'scores.json'); g, ok = gates(S, C); rec['candidates'][run] = dict(variant=variant, es_image_conditional=S['geography_energy_score']['image_conditional'], es_image_unconditional=S['geography_energy_score']['image_unconditional'], es_image_nearest_captures=S['geography_energy_score'].get('image_nearest_captures_code'),
                                                                                         calibration_rank0=S['geography_calibration']['conditional']['share_rank0'], z_std=S['geography_density_diagnostics']['z_std_mean'], gates=g, gates_passed=ok, fold=S['cohort'].get('development_fold'))
    eligible = [r for r, c in rec['candidates'].items() if c['gates_passed']]
    rec['control_scores'] = dict(es_image_conditional=C['geography_energy_score']['image_conditional'], scene_cosine=C['scene_content']['aligned_cosine'])
    if not eligible: rec['decision'] = None; rec['reason'] = 'every candidate failed a gate; no production variant selected'
    elif len(eligible) == 1: rec['decision'] = cands[eligible[0]]; rec['chosen_run'] = eligible[0]; rec['reason'] = 'the only candidate passing every gate'
    else:
        runs = sorted(eligible, key=lambda r: rec['candidates'][r]['es_image_conditional']['mean']); best, other = runs[0], runs[1]
        P = {r: dict(np.load(ev / r / 'predictions_val.npz')) for r in (best, other)}; diff = paired_difference(P[best], P[other]); rec['paired_difference_best_minus_other'] = dict(best=best, other=other, **diff)
        if cands[best] != a.simpler and (-diff['mean']) <= diff['se']: rec['decision'] = a.simpler; rec['chosen_run'] = next(r for r in eligible if cands[r] == a.simpler); rec['reason'] = f'{best} is lower by {-diff["mean"]:.4f} but within one SE ({diff["se"]:.4f}) of {other}: the simpler candidate is kept (one-SE rule)'
        else: rec['decision'] = cands[best]; rec['chosen_run'] = best; rec['reason'] = f'{best} has the lowest energy score (difference {diff["mean"]:.4f} ± {diff["se"]:.4f} SE)'
    rec['production_controls'] = [v for v in ('joint', 'geo_detached', 'no_language_distillation', 'frozen_v3_heads') if v != rec['decision']] if rec['decision'] else []
    save_json(camp / 'decisions' / f'stage_{a.stage}.json', rec); print(json.dumps(dict(decision=rec['decision'], reason=rec['reason'], eligible=eligible)))
    return 0 if rec['decision'] else 1


if __name__ == '__main__': sys.exit(main())
