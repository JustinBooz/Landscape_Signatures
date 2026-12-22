"""Synthetic positive / negative controls of the m6 consumption path (m6 handoff step 3). A synthetic world in the exact accepted cache / manifest
format (encounter_field.synthetic.make_world: established pairs on even settings, protocol tables from the accepted protocol_tables) is relabelled
through the m6 adapter from synthetic source records, then run through the ACCEPTED selector, item builder, admission and fit-internal split.
Variants: positive (own recorded orientation carrying an accepted full-query label), donor (donor pose), missing (no own orientation), unvalidated
(own heading, yaw-only label) and quarantined (positive inputs, every established principal capture of one setting quarantined before selection).
A valid input must be admitted; donor / missing / unvalidated / quarantined inputs must not be. No real features are read."""
import math, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from encounter_field import synthetic as SY, manifest as MF, arms as A, fit as FT
from encounter_field.features import TokenCache
from . import adapter as AD

LEVEL = 'synthetic_accepted_level_verified'
H1 = {0: 180.0, 2: 0.0, 1: 90.0, 3: -90.0}


def _world(root):
    cache, C, O, prot, truth = SY.make_world(Path(root), n_settings=12, captures_per_setting=(3, 3), D=16, seed=0, providers=('apple',), views=4, n_campaigns=12)
    rows = []
    for cap in C.capture:
        rec = cache.read(cap)
        for i, o in enumerate(rec['observation_id']): rows.append(dict(observation_id=str(o), provider='apple', source='apple', provider_id=cap, source_capture_group=cap, provider_view=str(rec['provider_view'][i]), bundle_row=int(rec['bundle_row'][i]),
                                                                       heading_rad=float(rec['heading'][i]), heading_source=LEVEL, face_deg=float(rec['face'][i]), hfov_deg=float(rec['hfov'][i]), split=C.set_index('capture').split[cap]))
    return cache, C, O, prot, pd.DataFrame(rows)


def _records(V, variant):
    R = V[['observation_id', 'source_capture_group']].rename(columns=dict(source_capture_group='capture')).copy(); R['capture'] = 'later:' + R.capture
    R['face'] = (V.face_deg.values // 90).astype(int); R['heading_rad'] = V.heading_rad.values - np.radians(V.face_deg.values); R['apple_sidecar_sha256'] = 'synthetic'; R['d2_query_state'] = 'qualified_yaw'; R['source_capture_heading_rad'] = np.nan
    R['resolve'] = {'positive': 'metadata', 'quarantined': 'metadata', 'unvalidated': 'metadata', 'donor': 'metadata_nearest', 'missing': 'fallback_fov'}[variant]
    return R


def _relabel(cache, V, W):
    for cap, g in W.groupby('source_capture_group'):
        rec = {k: v for k, v in cache.read(cap).items() if k != 'X'}; g = g.sort_values('provider_view')
        rec['heading'] = g.heading_rad.to_numpy(float); rec['heading_source'] = np.array([str(x) for x in g.heading_source], dtype=str); cache.write(cap, rec)


def run_variant(root, variant):
    cache, C, O, prot, V = _world(root); R = _records(V, variant); full = [] if variant == 'unvalidated' else [LEVEL]
    W, D = AD.adapt_views(V, R, {}, full, -1.0, H1, dict(back=True, front=True, left=False, right=False)); _relabel(cache, V, W)
    quar = set()
    if variant == 'quarantined':   # every capture of the first setting holding a represented principal fit pair: removes admissible items
        pf = O[O.pair_id.isin(set(prot['represented']['principal_fit']))]; s0 = int(sorted(set(pf.setting))[0]); quar = set(C.capture[C.setting == s0])
    prot6, removed = AD.filter_protocols(prot, O, quar); M = dict(ordered=O, captures=C, views=W, protocols=prot6); out = dict(variant=variant, labels=W.heading_source.value_counts().to_dict(), quarantined_captures=sorted(quar), removed=removed, protocols={})
    for p in ('represented', 'excluded_settings'):
        fit, ev, caps, r = MF.select_cohort(M, p, dict(seed=0, minimum=dict(fit_pairs=1, eval_settings=1)), 'principal', lambda s: None)
        rules = dict(principal=['established_corresponding_view'], diagnostic=['*']); fi = A.admit(A.items_from_pairs(fit, cache, fit.pair_id.tolist(), [LEVEL]), 'principal', rules); ei = A.admit(A.items_from_pairs(ev, cache, ev.pair_id.tolist(), [LEVEL]), 'principal', rules)
        adm = [x for x in fi if x['admitted']]; touch = sum(1 for x in fi + ei if x['admitted'] and (x['context'] in quar or x['target'] in quar))
        try: _, _, srec = FT.split_fit_items(adm, 0.2, 0, forbidden=set(r['eval_target_captures']), preserve_settings=sorted(set(int(x) for x in ev.setting)) if p == 'represented' else []); split = dict(status='ok', train_items=srec['train_items'], val_items=srec['val_items'])
        except Exception as ex: split = dict(status='failed', error=str(ex))
        out['protocols'][p] = dict(selector=r['status'], fit_pairs=int(len(fit)), eval_pairs=int(len(ev)), fit_items=len(fi), eval_items=len(ei), admitted_fit=len(adm), admitted_eval=sum(1 for x in ei if x['admitted']), admitted_touching_quarantine=touch,
                                   query=pd.Series([x['query_qualification'] for x in fi + ei], dtype=object).value_counts().to_dict(), split=split)
    return out


def run_controls(root=None):
    """All variants with their expectation verdicts; `passed` only when the positive control admits fit AND evaluation items with a valid split and no
    negative control admits an item (or, quarantined, any item touching a quarantined capture)."""
    with tempfile.TemporaryDirectory(dir=root) as d:
        res = {v: run_variant(Path(d) / v, v) for v in ('positive', 'donor', 'missing', 'unvalidated', 'quarantined')}
    pos = res['positive']['protocols']; ok_pos = all(e['admitted_fit'] > 0 and e['admitted_eval'] > 0 and e['split']['status'] == 'ok' for e in pos.values())
    neg = {v: all(e['admitted_fit'] == 0 and e['admitted_eval'] == 0 for e in res[v]['protocols'].values()) for v in ('donor', 'missing', 'unvalidated')}
    rq, rp = res['quarantined']['protocols'], pos
    q = (all(e['admitted_touching_quarantine'] == 0 for e in rq.values()) and bool(res['quarantined']['quarantined_captures']) and sum(v['removed'] for v in res['quarantined']['removed'].values()) > 0
         and sum(e['admitted_fit'] + e['admitted_eval'] for e in rq.values()) < sum(e['admitted_fit'] + e['admitted_eval'] for e in rp.values()))   # the quarantine removed items the positive control admits
    return dict(schema='m6-synthetic-controls-v1', variants=res, expectations=dict(positive_admits_with_valid_split=ok_pos, **{f'{v}_admits_nothing': b for v, b in neg.items()}, quarantined_admits_nothing_touching_quarantine=q),
                passed=bool(ok_pos and all(neg.values()) and q))
