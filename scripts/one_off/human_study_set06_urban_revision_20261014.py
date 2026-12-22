#!/usr/bin/env python3
"""Minimal-change SET06 variants from exact frozen scores, with fixed temporal pairs.

No new fit or national pass. Exhaustive one/two-single substitutions within the
reviewed source pool are evaluated before photographic setting labels are used.
The existing selector is imported read-only; its original scaling is asserted.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'scripts/one_off/human_study_whole_sets_10_20261013.py'
BASE_DIR = ROOT / 'outputs/human_study_20261001/set_design_10_20261013/sets'
OUT = ROOT / 'outputs/human_study_20261001/urban_revision_20261014/sets'


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.partial.json')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(p)


def initialize(expanded_assets=None, expanded_geography=None):
    index = load(BASE_DIR / 'COMPLETE_SETS.json'); base = load(BASE_DIR / 'SET06.json')
    inputs = index['inputs']
    assert sha(SOURCE) == inputs['code_sha256'], 'Bound source selector changed'
    for path, key in [('assets', 'assets_sha256'), ('photographic_approval', 'photographic_approval_sha256'),
                      ('geographic_sidecar', 'geographic_sha256')]:
        assert sha(ROOT / inputs[path]) == inputs[key], (path, 'changed')
    spec = importlib.util.spec_from_file_location('bound_whole_set_selector', SOURCE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    args = SimpleNamespace(assets=ROOT / inputs['assets'], approved_pairs=ROOT / inputs['photographic_approval'],
                           geographic=ROOT / inputs['geographic_sidecar'], seed=index['random_baseline']['seed'],
                           min_sep_m=index['searched_pool']['minimum_place_separation_m'])
    e = module.Engine(args)
    expected = np.array([index['fixed_scaling']['standard_deviations'][k] for k in e.names])
    assert np.array_equal(e.scale, expected), 'Scaling differs from original comparison'
    if expanded_assets:
        assert expanded_geography, 'Expanded candidates require exact complete geography'
        original = e
        expanded_args = SimpleNamespace(**vars(args))
        expanded_args.assets = expanded_assets
        expanded_args.geographic = expanded_geography
        e = module.Engine(expanded_args)
        n = len(original.profiles)
        for name, values in original.arrays.items():
            assert np.array_equal(e.arrays[name][:n], values, equal_nan=True), ('Original rows changed', name)
        assert np.array_equal(e.geo[:n], original.geo), 'Original geography changed'
        assert e.names == original.names and e.use_geo
        # Added candidates must not redefine measurement units or retrospectively
        # change the original SET06 values. Engine's transient pool scaling is
        # replaced before any candidate panel is evaluated.
        e.scale = expected.copy()
        e.scaling_reference = index['fixed_scaling'].copy()
    si = tuple(i for i, s in enumerate(e.singles) if s['id'] in base['single_ids'])
    pi = tuple(i for i, p in enumerate(e.pairs) if p['pair_id'] in base['pair_ids'])
    state = (si, pi)
    assert len(si) == 6 and len(pi) == 2 and e.valid(state)
    for k, v in e.metric(state).items():
        assert np.isclose(v, base['metrics'][k], rtol=0, atol=1e-10), (k, v, base['metrics'][k])
    return module, e, index, base, state


def enumerate_substitutions(e, original, output, binding):
    cache_path = output / 'EXHAUSTIVE_SUBSTITUTIONS.json'
    if cache_path.exists():
        cached = load(cache_path)
        if cached['binding'] == binding and cached['complete']:
            return cached
    before = time.time(); old = set(original[0]); outsiders = sorted(set(range(len(e.singles))) - old)
    candidates = []; attempted = {1: 0, 2: 0}; valid = {1: 0, 2: 0}
    for n in (1, 2):
        for removed in itertools.combinations(sorted(old), n):
            keep = old - set(removed)
            for added in itertools.combinations(outsiders, n):
                attempted[n] += 1
                state = (tuple(sorted(keep | set(added))), original[1])
                if not e.valid(state):
                    continue
                valid[n] += 1
                candidates.append({'changes': n, 'removed_indices': list(removed), 'added_indices': list(added),
                                   'single_indices': list(state[0]), 'metrics': e.metric(state)})
        print(json.dumps({'finished_changes': n, 'attempted': attempted[n], 'valid': valid[n],
                          'seconds': time.time() - before}), flush=True)
    result = {'complete': True, 'binding': binding, 'attempted': attempted, 'feasible': valid,
              'seconds': time.time() - before, 'records': candidates,
              'scope': 'Exhaustive one/two replacements of original SET06 singles within the same reviewed eligible pool. Both exact temporal bundles remain fixed.'}
    save(cache_path, result)
    return result


def eligible_sets(audit):
    groups = audit['eligible_capture_ids']
    return {k: set(int(x) for x in v) for k, v in groups.items()}


def metric_change(metrics, base):
    return {k: {'value': float(metrics[k]), 'absolute_delta': float(metrics[k] - base[k]),
                'relative_percent': float((metrics[k] / base[k] - 1) * 100) if base[k] else None}
            for k in ('balanced', 'configuration', 'coverage', 'field_mst_km') if k in metrics and k in base}


def panel_record(e, module, trial, original, base, index, label, groups, evidence_path):
    st = (tuple(trial['single_indices']), original[1]); rows = e.rows(st); metric = e.metric(st, detail=True)
    chosen = [e.singles[i] for i in st[0]]
    removed = [s for s in base['singles'] if s['id'] not in {x['id'] for x in chosen}]
    added = [s for s in chosen if s['id'] not in set(base['single_ids'])]
    out = {'variant_id': label, 'changes': len(added), 'single_ids': [s['id'] for s in chosen],
           'single_capture_ids': [s['capture_id'] for s in chosen], 'profile_rows': rows,
           'post_core_rows': rows[:6] + [rows[7], rows[9]], 'pair_ids': base['pair_ids'],
           'exposure_count': 10, 'physical_place_count': 8, 'singles': chosen,
           'temporal_pairs': base['temporal_pairs'], 'temporal_endpoints': base['temporal_endpoints'],
           'temporal_construction_approval': base['temporal_construction_approval'],
           'changes_from_SET06': {'removed': removed, 'added': added}, 'metrics': metric,
           'metric_changes_from_SET06': metric_change(metric, base['metrics']),
           'setting_membership_from_photo_audit': {name: [s['capture_id'] for s in chosen if s['capture_id'] in ids]
                                                  for name, ids in groups.items()},
           'photographic_setting_evidence': str(evidence_path),
           'selection_scope': 'Best balanced-proxy member of the explicitly stated substitution class; no human response/power claim, no national optimum.',
           'row_order_scope': 'Distance accounting only, not experimental presentation order.'}
    # Same exact alternate temporal recipes, original single scores and units.
    recipe_path = ROOT / index['additional_evidence']['recipe_profiles']
    assert sha(recipe_path) == index['additional_evidence']['recipe_profiles_sha256']
    oldp, oldq, oldcache, oldmc = e.profiles, e.config, e.cache, e.metric_cache
    try:
        with np.load(recipe_path) as z:
            rr = z['profile_rows']
            for recipe in ('horizontal_cube', 'full_sphere'):
                e.profiles = oldp.copy(); e.config = oldq.copy()
                e.profiles[rr] = z['profiles_' + recipe]; e.config[rr] = z['configuration_' + recipe]
                e.cache = {}; e.metric_cache = {}
                m = e.metric(st, detail=True)
                out.setdefault('temporal_recipe_sensitivity', {})[recipe] = m
                out.setdefault('recipe_metric_changes_from_SET06', {})[recipe] = metric_change(m, base['temporal_recipe_sensitivity'][recipe])
    finally:
        e.profiles, e.config, e.cache, e.metric_cache = oldp, oldq, oldcache, oldmc
    out['within_pair_changes'] = [x for x in metric['pair_design'] if x['same_place']]
    # Explicit covariance-aware removals retain endpoint producer identity.
    removals = []
    for slot in range(8):
        skip = {slot} if slot < 6 else {6 + 2 * (slot - 6), 7 + 2 * (slot - 6)}
        keep = [i for i in range(10) if i not in skip]
        rr = [rows[i] for i in keep]; gr = [e.groups10[i] for i in keep]
        d, q = e.design(rr, gr)
        scenarios = [module.info_metrics(module.information(d, q, module.precision(gr, r))) for r in e.ratios]
        removals.append({'slot': slot, 'remaining_exposures': len(rr),
                         'minimum_eigenvalue': min(x['minimum_eigenvalue'] for x in scenarios)})
    out['whole_place_removal_sensitivity'] = removals
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--eligibility', type=Path)
    ap.add_argument('--assets', type=Path, help='Optional appended exact-scored candidate assets; original440 rows must match')
    ap.add_argument('--geographic', type=Path, help='Complete exact geographic sidecar matching expanded assets')
    ap.add_argument('--output', type=Path, default=OUT)
    a = ap.parse_args(); module, e, index, base, original = initialize(a.assets, a.geographic)
    binding = {'base_SET06_sha256': sha(BASE_DIR / 'SET06.json'), 'base_index_sha256': sha(BASE_DIR / 'COMPLETE_SETS.json'),
               'selector_sha256': sha(SOURCE), 'revision_code_sha256': sha(__file__), 'fixed_scaling': index['fixed_scaling'],
               'base_pair_ids': base['pair_ids'], 'original_inputs': index['inputs'],
               'expanded_assets': str(a.assets) if a.assets else None, 'expanded_assets_sha256': sha(a.assets) if a.assets else None,
               'expanded_geography': str(a.geographic) if a.geographic else None, 'expanded_geography_sha256': sha(a.geographic) if a.geographic else None}
    trials = enumerate_substitutions(e, original, a.output, binding)
    if not a.eligibility:
        print(json.dumps({'ready': True, 'waiting_for': 'Exact photographic eligibility groups', 'path': str(a.output / 'EXHAUSTIVE_SUBSTITUTIONS.json')})); return
    audit = load(a.eligibility); groups = eligible_sets(audit); reviewed = {s['capture_id'] for s in e.singles}
    assert all(ids <= reviewed for ids in groups.values()), 'Eligibility contains unscored/excluded capture IDs'
    urban = groups.get('urban_core', set())
    edge = groups.get('explicit_built_open_land_edge', set())
    peri = groups.get('periurban', set()) | edge
    fabric = groups.get('built_settlement_fabric', set()) | groups.get('urban_residential_morphology', set())
    by_index = {i: s['capture_id'] for i, s in enumerate(e.singles)}
    def has_distinct(ids, left, right):
        return any(u != p for u in ids & left for p in ids & right)
    def captures(t):
        return {by_index[i] for i in t['single_indices']}
    definitions = {
        'ONE_URBAN': ('Exactly one changed single; at least one photographically urban-core single. Temporal after views remain built-development examples, not automatically periurban.', lambda t: t['changes'] == 1 and bool(captures(t) & urban)),
        'TWO_URBAN_PERIURBAN': ('Exactly two changed singles; distinct urban-core and periurban/settlement-edge photographic places among singles.', lambda t: t['changes'] == 2 and has_distinct(captures(t), urban, peri)),
        'ONE_EXPLICIT_EDGE': ('Exactly one changed single; an explicit built/open-land edge. This is not an urban-core substitute.', lambda t: t['changes'] == 1 and bool(captures(t) & edge)),
        'TWO_SETTLEMENT_EDGE': ('Exactly two changed singles; a built-settlement example and a distinct explicit built/open-land edge. This does not imply urban-core coverage.', lambda t: t['changes'] == 2 and has_distinct(captures(t), fabric, edge)),
        'TWO_URBAN_EDGE_KEEP_LAKE_FOREST': ('Post-search coverage constraint: retain lake capture125063 and wooded-hillside capture84876; exactly two single replacements add distinct urban-core and explicit-edge places. Constraint added after inspecting the initial proxy-optimal changes, not preregistered.', lambda t: t['changes'] == 2 and {125063,84876} <= captures(t) and has_distinct(captures(t), urban, edge)),
        'ZURICH_EDGE_KEEP_LAKE_FOREST': ('Post-search coverage constraint: retain lake125063 and wooded hillside84876; exactly two single replacements include Zurich90751 and an explicit-edge place. Zurich is a lowland-city alternative to La Chaux-de-Fonds, not an altitude-controlled causal comparison.', lambda t: t['changes'] == 2 and {125063,84876,90751} <= captures(t) and bool(captures(t) & edge)),
    }
    variants = []; status = {}; used = {}
    for name, (scope, accepts) in definitions.items():
        eligible = [t for t in trials['records'] if accepts(t)]
        eligible.sort(key=lambda t: t['metrics']['balanced'], reverse=True)
        status[name] = {'definition': scope, 'feasible_substitutions': len(eligible)}
        if not eligible:
            status[name]['status'] = 'not_available_in_photo_reviewed_pool'; continue
        best = eligible[0]; key = tuple(best['single_indices'])
        status[name]['top_five'] = [{**{k: t[k] for k in ('changes', 'metrics')},
                                   'removed_capture_ids': [by_index[i] for i in t['removed_indices']],
                                   'added_capture_ids': [by_index[i] for i in t['added_indices']]} for t in eligible[:5]]
        if key in used:
            status[name].update(status='complete', variant_id=used[key]); continue
        used[key] = name
        variant = panel_record(e, module, best, original, base, index, name, groups, a.eligibility)
        variant['substitution_class'] = scope
        if 'KEEP_LAKE_FOREST' in name:
            variant['post_search_coverage_constraints'] = {'retained_capture_ids': [125063,84876],
                'fixed_urban_capture_id': 90751 if name.startswith('ZURICH') else None,
                'timing': 'Added after inspecting initial proxy-only variants; not preregistered.',
                'purpose': 'Preserve the unique existing lake and wooded-hillside examples while adding urban and settlement-edge coverage. Human responses remain unobserved.'}
        save(a.output / f'{name}.json', variant); variants.append(variant)
        status[name].update(status='complete', variant_id=name)
    # Final bounded sensitivity requested after recipe variation was observed.
    # Membership pool and old units stay fixed; no new images or human outcomes
    # enter this exploratory robustness objective.
    retained_candidates = [t for t in trials['records']
        if definitions['TWO_URBAN_EDGE_KEEP_LAKE_FOREST'][1](t)]
    if retained_candidates:
        robust_rows = [{'trial': t, 'recipe_balanced': {'corpus_crop': t['metrics']['balanced']}}
                       for t in retained_candidates]
        pp, qq, cache, metrics = e.profiles, e.config, e.cache, e.metric_cache
        try:
            with np.load(ROOT / index['additional_evidence']['recipe_profiles']) as recipes:
                rr = recipes['profile_rows']
                for recipe in ('horizontal_cube', 'full_sphere'):
                    e.profiles = pp.copy(); e.config = qq.copy()
                    e.profiles[rr] = recipes['profiles_' + recipe]
                    e.config[rr] = recipes['configuration_' + recipe]
                    e.cache = {}; e.metric_cache = {}
                    for rec in robust_rows:
                        st = (tuple(rec['trial']['single_indices']), original[1])
                        rec['recipe_balanced'][recipe] = e.metric(st)['balanced']
        finally:
            e.profiles, e.config, e.cache, e.metric_cache = pp, qq, cache, metrics
        robust_rows.sort(key=lambda x: min(x['recipe_balanced'].values()), reverse=True)
        best = robust_rows[0]
        robust = panel_record(e, module, best['trial'], original, base, index,
                              'ROBUST_URBAN_EDGE_KEEP_LAKE_FOREST', groups, a.eligibility)
        robust['substitution_class'] = definitions['TWO_URBAN_EDGE_KEEP_LAKE_FOREST'][0]
        robust['post_search_coverage_constraints'] = {'retained_capture_ids': [125063,84876],
            'timing': 'Added after initial proxy-only search; not preregistered.'}
        robust['robustness_objective'] = {'definition': 'Maximize the minimum balanced proxy over corpus_crop, horizontal_cube and full_sphere temporal recipes, within the fixed two-change urban+edge, lake+forest-retaining pool.',
            'timing': 'Added after observing recipe sensitivity; exploratory, not preregistered.',
            'recipe_balanced': best['recipe_balanced'],
            'minimum_recipe_balanced': min(best['recipe_balanced'].values()),
            'evaluated_feasible_sets': len(robust_rows),
            'human_outcomes_used': False}
        save(a.output / 'ROBUST_URBAN_EDGE_KEEP_LAKE_FOREST.json', robust); variants.append(robust)
        status['ROBUST_URBAN_EDGE_KEEP_LAKE_FOREST'] = robust['robustness_objective']
        status['ROBUST_URBAN_EDGE_KEEP_LAKE_FOREST']['all_candidates'] = [
            {'removed_capture_ids': [by_index[i] for i in r['trial']['removed_indices']],
             'added_capture_ids': [by_index[i] for i in r['trial']['added_indices']],
             'recipe_balanced': r['recipe_balanced'],
             'minimum_recipe_balanced': min(r['recipe_balanced'].values())} for r in robust_rows]
    # Optional three-change sensitivity: exhaustive third substitutions of the
    # best two-change urban+edge set, not an exhaustive three-change search.
    # A10% proxy improvement is only a transparent reporting threshold, not a
    # scientific significance, power, or human-benefit criterion.
    if status['TWO_URBAN_PERIURBAN']['feasible_substitutions']:
        parent = next(v for v in variants if v['variant_id'] == status['TWO_URBAN_PERIURBAN']['variant_id'])
        parent_state = {i for i, s in enumerate(e.singles) if s['id'] in parent['single_ids']}
        original_set = set(original[0]); third_trials = []
        for removed in sorted(parent_state & original_set):
            for added in sorted(set(range(len(e.singles))) - parent_state - original_set):
                state = (tuple(sorted((parent_state - {removed}) | {added})), original[1])
                if not e.valid(state):
                    continue
                ids = {by_index[i] for i in state[0]}
                if not has_distinct(ids, urban, peri):
                    continue
                third_trials.append({'changes': 3, 'single_indices': list(state[0]),
                    'removed_indices': sorted(original_set - set(state[0])),
                    'added_indices': sorted(set(state[0]) - original_set), 'metrics': e.metric(state)})
        third_trials.sort(key=lambda t: t['metrics']['balanced'], reverse=True)
        info = {'scope': 'Every feasible third substitution of best two-change set; not global three-change search.',
                'feasible': len(third_trials), 'reporting_threshold_relative_balanced_improvement': .10}
        if third_trials:
            best = third_trials[0]; gain = best['metrics']['balanced'] / parent['metrics']['balanced'] - 1
            info.update(relative_balanced_improvement=gain, best_metrics=best['metrics'],
                        removed_capture_ids=[by_index[i] for i in best['removed_indices']],
                        added_capture_ids=[by_index[i] for i in best['added_indices']])
            if gain >= .10:
                variant = panel_record(e, module, best, original, base, index, 'THREE_URBAN_PERIURBAN', groups, a.eligibility)
                variant['substitution_class'] = info['scope']
                variant['reason_retained'] = 'At least10% additional balanced-proxy improvement over best two-change set; descriptive reporting threshold, not human benefit.'
                save(a.output / 'THREE_URBAN_PERIURBAN.json', variant); variants.append(variant)
                info['variant_id'] = variant['variant_id']
        status['THIRD_CHANGE_SENSITIVITY'] = info
    result = {'complete': True, 'created_at': datetime.now(timezone.utc).isoformat(), 'binding': binding,
              'eligibility_path': str(a.eligibility), 'eligibility_sha256': sha(a.eligibility),
              'base_set_id': 'SET06', 'base_metrics': {k: base['metrics'][k] for k in ('balanced', 'configuration', 'coverage', 'field_mst_km')},
              'exhaustive_attempted': trials['attempted'], 'exhaustive_feasible': trials['feasible'],
              'categories': status, 'variants': [{'variant_id': v['variant_id'], 'path': str(a.output / f'{v["variant_id"]}.json'),
                                                'metric_changes_from_SET06': v['metric_changes_from_SET06']} for v in variants],
              'urban_requirement_met': bool(status['TWO_URBAN_PERIURBAN']['feasible_substitutions']),
              'candidate_pool': {'reviewed_singles': e.original_single_count, 'eligible_singles': len(e.singles),
                                 'original_reviewed_singles': len(load(index['inputs']['assets'])['singles']),
                                 'additional_reviewed_singles': e.original_single_count - len(load(index['inputs']['assets'])['singles']),
                                 'photographically_urban_core': len(urban), 'explicit_edge': len(edge)},
              'limitations': ['Choices include the original63 reviewed singles plus12 newly recovered urban nominees; five original exclusions leave70 eligible. All seven urban-core admissions and two explicit edges are photographically reviewed. No national optimum is claimed.',
                             'Covariance scenarios are hypothetical; no human statistical power or information gain is estimated.',
                             'Ten images have45 dependent pair comparisons; post-endpoint eight-place core has28.',
                             'Euclidean MST is spatial compactness, not a road route, access permission or measured travel time.',
                             'Original fixed eligible-pool distance scaling is unchanged for fair SET06 comparisons.']}
    save(a.output / 'URBAN_REVISION_COMPARISON.json', result)
    print(json.dumps({'complete': True, 'variants': len(variants), 'urban_requirement_met': result['urban_requirement_met']}))


if __name__ == '__main__':
    main()
