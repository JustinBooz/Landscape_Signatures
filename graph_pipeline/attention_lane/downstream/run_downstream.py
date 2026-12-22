#!/usr/bin/env python3
"""Checkpointed, dependency-bound driver of the downstream instrument on the verified gallery generation.

Stages (each with its own receipt; a stage is skipped when its receipt is current for this input and code):
  audit | features | engineering | aggregate | representation | empirical | human | report
Receipts never merge: a complete feature table produces no empirical receipt; human_validation stays not_run.
Run: OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python run_downstream.py [--stage all|...] [--human-file PATH]
"""
import argparse, json, os, resource, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings('ignore')
import contract as C, features as F, controls as K, outcomes as O, evaluate as E, aggregate as A, representation as R, human_interface as H
from scipy import sparse

LOG = C.ROOT / 'v2_data/logs/attention_downstream_gallery.log'
FULL_LAYERS = (12, 18); LADDER_ONLY_LAYERS = (6, 24, 'combined')
CONTROL_LAYERS = (12,)
POOL = int(os.environ.get('SG_DOWNSTREAM_POOL', '8'))


def log(msg):
    line = f'[downstream {time.strftime("%m-%d %H:%M:%S")}] {msg}'; print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True); open(LOG, 'a').write(line + '\n')


def rss_gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def dir_size(p): return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())


STAGE_DEPS = {'audit': ('contract.py', 'features.py', 'aggregate.py', 'representation.py'), 'features': ('contract.py', 'features.py'),
              'engineering': ('contract.py', 'features.py', 'controls.py', 'representation.py'), 'aggregate': ('contract.py', 'features.py', 'aggregate.py'),
              'representation': ('contract.py', 'features.py', 'representation.py', 'evaluate.py', 'outcomes.py', 'controls.py'),
              'empirical': ('contract.py', 'features.py', 'evaluate.py', 'outcomes.py', 'controls.py'), 'human': ('human_interface.py',), 'report': ()}


def stage_done(name, binding):
    if name == 'report': return False                                   # the report is rebuilt on every run
    return C.receipt_current(C.OUT / f'{name}.receipt.json', binding, modules=STAGE_DEPS[name])


def write_receipt(name, binding, tables, t0, **extra):
    rec = C.receipt_base(binding, tables, dict(complete=True, stage=name, seconds=time.time() - t0, max_rss_gb=rss_gb(), output_bytes=dir_size(C.OUT), **extra))
    C.save_json(C.OUT / f'{name}.receipt.json', rec); return rec


# ------------------------------------------------------------------------------------------------ stages
def stage_audit(binding, tables, store):
    t0 = time.time(); S = tables['scenes']; N = tables['nodes']; Ed = tables['edges']; At = tables['atoms']; Rl = tables['relations']
    images = np.array(sorted(S.global_index.astype(int)))
    aud = dict(counts=dict(candidates=int(len(tables['candidates'])), eligible=int(tables['candidates'].eligible.sum()), scenes=int(len(S)), status=S.status.value_counts().to_dict(),
                           nodes=int(len(N)), edges=int(len(Ed)), atoms=int(len(At)), relations=int(len(Rl)), distinct_atoms=int(At.atom.nunique()), layers=sorted(N.layer.unique().tolist())),
               sources=S.source.value_counts().to_dict(), fov_variant=S.fov_variant.value_counts().to_dict(),
               depth=dict(tiers=N.dist_tier.value_counts().to_dict(), nodes_without_depth=int(N.dist_m.isna().sum()), reasons=N.depth_reason.value_counts().to_dict()),
               horizon=N.above_below_horizon.value_counts(dropna=False).to_dict(), orientation_frame=N.orientation_frame.value_counts().to_dict(),
               pairs=dict(relative_depth=Ed.relative_depth.value_counts(dropna=False).to_dict(), occludes=Ed.occludes.value_counts(dropna=False).to_dict(),
                          boundary_relation=Ed.boundary_relation.value_counts(dropna=False).to_dict(), touches=Ed.touches.value_counts().to_dict()),
               ternary=Rl.depth_between.value_counts(dropna=False).to_dict(), atom_roles=At.corrected_role.value_counts().to_dict(),
               word_reference=binding['word_reference'], camera_present=int(S.camera_make.notna().sum()),
               capture_badges=int(C.capture_key(S).nunique()), places=int(S.place.nunique()), municipalities_joined=None,
               layer_invariance_of_summed_activation=F.composition_layer_invariance(At, images),
               cross_capture=R.cross_capture(S), eligibility=A.eligibility_audit(tables['candidates'], S), field_audit_document='v2/attention_downstream_field_audit_20260928.md')
    aud['classification'] = dict(directly_measured=['composition (atom sums)', 'role masses', 'part geometry', 'depth with validity and tiers', 'orientation and horizon where framed', 'adjacency, qualified depth order, boundary occlusion, ternary depth order', 'directed attention with head SD', 'CLS attention per head'],
                                 derivable=['256 axis scores', 'lattice blocks, municipality, biogeoregion', 'bands, content x position couplings', 'cell-level band shares from the store'],
                                 assumption_dependent=['STL type as outcome (selection-involved)', 'LABES municipal shares as photo-level outcome'],
                                 unavailable=['inter-region 3-D distance', '3-D betweenness', 'occlusion without boundary evidence', 'land cover from image area', 'visible-feature location', 'human gaze / perception', 'validated object labels'])
    C.save_json(C.OUT / 'audit.json', dict(aud, complete=True))
    return write_receipt('audit', binding, tables, t0)


def stage_features(binding, tables, store):
    t0 = time.time(); X = F.build_all(tables, store, part_rows_max=int(os.environ.get('SG_DOWNSTREAM_PART_ROWS', '0')) or None); out = C.OUT / 'features'; out.mkdir(parents=True, exist_ok=True)
    for k in ('spatial', 'relations', 'attention', 'cells', 'parts'): X[k].to_parquet(out / f'{k}.parquet', index=False)
    for w, M in X['composition'].items(): sparse.save_npz(out / f'composition_{w}.npz', M)
    pc, keys = X['part_composition']; sparse.save_npz(out / 'part_composition.npz', pc); keys.to_parquet(out / 'part_composition_keys.parquet', index=False)
    np.save(out / 'images.npy', X['images'])
    red = pd.concat([F.layer_redundancy(X[k]).assign(family=k) for k in ('spatial', 'relations', 'attention')], ignore_index=True); red.to_parquet(out / 'layer_redundancy.parquet', index=False)
    summary = {k: dict(rows=int(len(X[k])), columns=len(F.family_columns(X[k])), nan_share=float(X[k][F.family_columns(X[k])].isna().mean().mean())) for k in ('spatial', 'relations', 'attention')}
    summary['composition'] = {w: dict(shape=list(M.shape), nnz=int(M.nnz)) for w, M in X['composition'].items()}
    summary['layer_redundancy_median_r'] = {k: float(red[red.family == k].r.median()) for k in ('spatial', 'relations', 'attention')}
    return write_receipt('features', binding, tables, t0, feature_definitions=F.DEFINITIONS, summary=summary, layer_invariance_max_abs=X['layer_invariance_max_abs'],
                         population_note='106 images x 4 layers = 424 layer rows; the observation count is 106')


def load_features():
    out = C.OUT / 'features'; X = {k: pd.read_parquet(out / f'{k}.parquet') for k in ('spatial', 'relations', 'attention', 'cells', 'parts')}
    X['composition'] = {w: sparse.load_npz(out / f'composition_{w}.npz').tocsr() for w in ('activation', 'presence', 'area')}
    X['part_composition'] = (sparse.load_npz(out / 'part_composition.npz').tocsr(), pd.read_parquet(out / 'part_composition_keys.parquet'))
    X['images'] = np.load(out / 'images.npy'); return X


def stage_engineering(binding, tables, store):
    """Invariances and controls on the REAL tables plus the synthetic battery receipt."""
    t0 = time.time(); X = load_features(); res = {}
    def diff(Xa, Xb):
        worst = 0.0; nanmis = 0; where = None
        for k in ('spatial', 'relations', 'attention'):
            a = Xa[k].sort_values(['global_index', 'layer']).reset_index(drop=True); b = Xb[k].sort_values(['global_index', 'layer']).reset_index(drop=True); cols = F.family_columns(a)
            A = a[cols].to_numpy(float); B = b[cols].to_numpy(float); nanmis += int((np.isfinite(A) != np.isfinite(B)).sum()); both = np.isfinite(A) & np.isfinite(B)
            D = np.where(both, np.abs(A - B), 0.0)
            if D.size and D.max() > worst:
                worst = float(D.max()); i, j = np.unravel_index(int(D.argmax()), D.shape); where = dict(family=k, column=cols[j], global_index=int(a.global_index[i]), layer=int(a.layer[i]), a=float(A[i, j]), b=float(B[i, j]))
        comp = max(float(abs(Xa['composition'][w] - Xb['composition'][w]).max()) if (Xa['composition'][w] - Xb['composition'][w]).nnz else 0.0 for w in ('activation', 'presence', 'area'))
        return dict(max_abs_diff=worst, nan_pattern_mismatches=nanmis, composition_max_abs_diff=comp, worst_at=where)
    res['determinism_rebuild'] = diff(X, F.build_all(tables))          # the same tables built twice must agree exactly
    for seed in C.SEEDS:
        res[f'renumber_{seed}'] = diff(X, F.build_all(K.renumber(tables, seed))); res[f'reorder_{seed}'] = diff(X, F.build_all(K.reorder(tables, seed)))
    inv_ok = all(v['max_abs_diff'] < 1e-9 and v['nan_pattern_mismatches'] == 0 and v['composition_max_abs_diff'] < 1e-9 for v in res.values())
    log(f'invariances ok={inv_ok}')
    ctrl = {}
    for seed in C.SEEDS:
        Tc = K.content_geometry(tables, seed); Xc = F.build_all(Tc)
        ctrl[f'content_geometry_{seed}'] = dict(diff=diff(X, Xc), sensitivity={L: R.arrangement_sensitivity(X, Xc, L) for L in CONTROL_LAYERS})
        out = C.OUT / 'controls'; out.mkdir(exist_ok=True)
        for k in ('spatial', 'relations', 'attention'): Xc[k].to_parquet(out / f'content_geometry_{seed}_{k}.parquet', index=False)
        Xr = F.build_all(K.relation_reassign(tables, seed)); a = X['relations']; b = Xr['relations']
        ctrl[f'relation_reassign_{seed}'] = dict(counts_preserved={c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ('depth_order_eligible_pairs', 'depth_order_determined_pairs', 'occlusion_eligible_pairs', 'occlusion_determined_pairs', 'touching_pairs', 'boundary_evidence_pairs', 'triples_depth_valid')},
                                                 coupling_changed={c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ('lower_part_nearer_share', 'semcos_touching')})
        for k in ('relations', 'attention'): Xr[k].to_parquet(out / f'relation_reassign_{seed}_{k}.parquet', index=False)
        Xa = F.build_all(K.attention_reassign(tables, seed)); a = X['attention']; b = Xa['attention']
        ctrl[f'attention_reassign_{seed}'] = dict(marginals_preserved={c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ('self_share_area', 'offdiag_mass_area', 'nonE_share_area', 'cls_entropy', 'head_sd_mean')},
                                                  coupling_changed={c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ('asymmetry', 'attn_touching_excess', 'attn_near_to_far_share', 'cls_band_near')})
        Xa['attention'].to_parquet(out / f'attention_reassign_{seed}_attention.parquet', index=False)
        log(f'controls seed {seed} built')
    battery = json.loads((C.CAMP / 'downstream_battery.json').read_text()) if (C.CAMP / 'downstream_battery.json').exists() else None
    battery_ok = bool(battery and battery.get('complete') and battery.get('downstream_code') == C.downstream_code_hashes())
    counts_ok = all(v < 1e-9 for k in ctrl if k.startswith('relation_reassign') for v in ctrl[k]['counts_preserved'].values()) and all(v < 1e-9 for k in ctrl if k.startswith('attention_reassign') for v in ctrl[k]['marginals_preserved'].values())
    passed = inv_ok and battery_ok and counts_ok and res['determinism_rebuild']['max_abs_diff'] < 1e-9 and all(ctrl[k]['diff']['composition_max_abs_diff'] < 1e-9 for k in ctrl if k.startswith('content_geometry'))
    return write_receipt('engineering', binding, tables, t0, invariances=res, controls=ctrl, battery=battery, battery_current=battery_ok,
                         engineering_passed=passed, reading_rule='same-table rebuild and invariances < 1e-9, battery complete on current code, composition exactly preserved under content-geometry reassignment, relation counts and attention marginals preserved under their reassignments')


def stage_aggregate(binding, tables, store):
    t0 = time.time(); X = load_features(); S = tables['scenes']; out = C.OUT / 'aggregate'; out.mkdir(exist_ok=True); summary = {}
    feat = F.combine_layers(X['spatial'][['global_index', 'layer', 'band_near', 'band_far', 'band_unknown', 'logd_mean', 'role_landscape_share', 'role_landscape_logd']], layers=(12, 18)).set_index('global_index')
    feat = feat.join(X['cells'].set_index('global_index')[['cell_band_near', 'cell_band_far', 'cell_band_unknown']])
    for unit, finer in (('place', None), ('block5km', 'place'), ('block10km', 'place'), ('block25km', 'block5km'), ('municipality', 'place'), ('stl_type', 'place')):
        units, sup = A.aggregate(feat, S, tables['candidates'], unit, min_captures=3, finer_unit=finer)
        units.to_parquet(out / f'{unit}_values.parquet', index=False); sup.to_parquet(out / f'{unit}_support.parquet', index=False)
        summary[unit] = dict(units=int(sup.unit_id.nunique()), status=sup.status.value_counts().to_dict(), images_per_unit_median=float(sup[sup.n_images > 0].n_images.median()),
                             captures_per_unit_median=float(sup[sup.n_images > 0].n_captures.median()), providers_per_unit_median=float(sup[sup.n_images > 0].n_providers.median()))
    return write_receipt('aggregate', binding, tables, t0, summary=summary, eligibility=A.eligibility_audit(tables['candidates'], S),
                         note='units with fewer than 3 independent captures are flagged insufficient; no value is written for empty or excluded-only units; nothing is interpolated')


def _groups(S, images, kind):
    s = S.set_index('global_index').reindex(images)
    if kind == 'place': return s.place.to_numpy(np.int64)
    if kind == 'badge': return pd.factorize(C.capture_key(s.reset_index()))[0].astype(np.int64)
    return C.blocks_km(s.lv95_easting, s.lv95_northing, float(kind.replace('block', '').replace('km', '')))


def stage_representation(binding, tables, store):
    t0 = time.time(); X = load_features(); S = tables['scenes']; images = X['images']; grp = dict(zip(images, _groups(S, images, 'block10km')))
    g, _ = O.geodata(images); d, _ = O.direction_pole(tables['candidates'], images); res = {}
    for L in (12, 18):
        res[f'L{L}'] = dict(retrieval=R.retrieval(X, L, {'geodata': g, 'cell_bands': X['cells'].set_index('global_index')[['cell_band_near', 'cell_band_far', 'cell_band_unknown']], 'pole': d.label.str[0]}),
                            content_from_geometry=R.content_from_geometry(X, L, grp), depth_order_from_content=R.depth_order_from_content(X, L, tables['edges'], grp),
                            recoverability=R.recoverability(X, L, grp), compression=R.compression(X, L, grp))
        for seed in C.SEEDS:
            Xc = {'spatial': pd.read_parquet(C.OUT / 'controls' / f'content_geometry_{seed}_spatial.parquet'), 'composition': X['composition'], 'images': images}
            res[f'L{L}'][f'arrangement_sensitivity_{seed}'] = R.arrangement_sensitivity(X, Xc, L)
        log(f'representation L{L} done')
    res['cross_capture'] = R.cross_capture(S)
    if res['cross_capture']['supported']:
        for L in (12, 18):
            res[f'L{L}']['cross_capture_consistency'] = R.cross_capture_consistency(X, L, S); res[f'L{L}']['redundancy'] = R.redundancy(X, L, grp); log(f'representation A2 L{L} done')
    C.save_json(C.OUT / 'representation.json', res)
    return write_receipt('representation', binding, tables, t0, summary={k: {kk: (vv if kk in ('cross_capture',) else 'see representation.json') for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in res.items()})


_POOL_CTX = {}


def _pool_ladder(job):
    """Worker: one outcome x layer ladder (identical folds per seed); reads the fork-shared context."""
    X = _POOL_CTX['X']; S = _POOL_CTX['S']; ax = _POOL_CTX['ax']; name, spec, L, models, sel, groups = job
    fam, imgs, comp = E.family_frames(X, L, S, ax)
    if spec.get('drop_axes'):
        fam = {k: v for k, v in fam.items() if k != 'axes'}; models = [(n_.replace('M2_axes', 'M2_axes(removed)'), [f for f in fs if f != 'axes']) for n_, fs in models]
    y = np.asarray(spec['y'])[sel]; comp_s = comp[sel]; imgs_s = imgs[sel]; g = np.asarray(groups)[sel]
    if spec['task'] != 'regression': y = np.array([None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in y], dtype=object)   # missing labels are None, classes are strings
    return name, str(L), E.evaluate_outcome(spec['task'], y, g, fam, comp_s, imgs_s, models)


def _pool_control(job):
    X = _POOL_CTX['X']; S = _POOL_CTX['S']; ax = _POOL_CTX['ax']; name, y, L, seed, sel, groups = job
    y = np.asarray(y)[sel]; g = np.asarray(groups)[sel]; out = {}
    fam0, imgs, comp = E.family_frames(X, L, S, ax); comp_s = comp[sel]; imgs_s = imgs[sel]
    def frames(**over):
        Xo = {**X, **over}; f, _, _ = E.family_frames(Xo, L, S, ax); return f
    famc = frames(spatial=pd.read_parquet(C.OUT / 'controls' / f'content_geometry_{seed}_spatial.parquet'), relations=pd.read_parquet(C.OUT / 'controls' / f'content_geometry_{seed}_relations.parquet'), attention=pd.read_parquet(C.OUT / 'controls' / f'content_geometry_{seed}_attention.parquet'))
    famr = frames(relations=pd.read_parquet(C.OUT / 'controls' / f'relation_reassign_{seed}_relations.parquet'), attention=pd.read_parquet(C.OUT / 'controls' / f'relation_reassign_{seed}_attention.parquet'))
    fama = frames(attention=pd.read_parquet(C.OUT / 'controls' / f'attention_reassign_{seed}_attention.parquet'))
    out[f'content_geometry_{seed}'] = E.evaluate_outcome('regression', y, g, famc, comp_s, imgs_s, E.LADDER[2:], seeds=(seed,), paired=[p for p in E.PAIRED if p[0] in ('M3_spatial', 'M4_relations', 'M5_attention')])['paired_summary']
    out[f'relation_reassign_{seed}'] = E.evaluate_outcome('regression', y, g, famr, comp_s, imgs_s, E.LADDER[3:], seeds=(seed,), paired=[('M4_relations', 'M3_spatial'), ('M5_attention', 'M4_relations')])['paired_summary']
    out[f'attention_reassign_{seed}'] = E.evaluate_outcome('regression', y, g, fama, comp_s, imgs_s, E.LADDER[4:], seeds=(seed,), paired=[('M5_attention', 'M4_relations')])['paired_summary']
    out[f'rotation_{seed}'] = E.evaluate_outcome('regression', K.rotate_outcome(y, g, seed), g, fam0, comp_s, imgs_s, E.LADDER, seeds=(seed,))['paired_summary']
    return name, str(L), out


def stage_empirical(binding, tables, store):
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); X = load_features(); S = tables['scenes']; images = X['images']; sources = S.set_index('global_index').reindex(images).source.to_numpy()
    prim = C.primary_mask(tables['candidates'], images); sel_p = np.flatnonzero(prim); sel_all = np.arange(len(images)); has_sens = int(prim.sum()) < len(images)
    ax, ax_prov = O.axes(images); geo, geo_prov = O.geodata(images); bio, bio_prov = O.biogeo(images); lab, lab_prov = O.labes(images)
    g10 = _groups(S, images, 'block10km'); _POOL_CTX.update(X=X, S=S, ax=ax)
    outcomes = {}
    for name in geo.columns: outcomes[name] = dict(y=geo[name].to_numpy(float), task='regression', independence='independent (camera location)', provenance=geo_prov)
    outcomes['biogeo_6'] = dict(y=bio.biogeo_6.to_numpy(dtype=object), task='classification', independence='independent (region)', provenance=bio_prov)
    for e in O.LABES_PRIMARY:
        if 'labes_' + e in lab.columns: outcomes['labes_' + e] = dict(y=lab['labes_' + e].to_numpy(float), task='regression', independence='independent, municipal association (not perception)', provenance=dict(item=lab_prov['items'].get(e), support=lab_prov['support']))
    cands = tables['candidates']
    if 'direction' in cands.columns and (cands.direction >= 0).any():
        pole, pole_prov = O.direction_pole(cands, images); outcomes['gallery_pole'] = dict(y=pole.pole.astype(str).to_numpy(dtype=object), task='classification', independence='NOT independent: selection variable; reconstruction only', provenance=pole_prov)
    for k in ('d1', 'd2', 'd3', 'd4'): outcomes['axis_' + k] = dict(y=ax[k].to_numpy(float), task='regression', independence='NOT independent: same atoms; reconstruction only', provenance=dict(transform=ax_prov['transform']), drop_axes=True)
    if os.environ.get('SG_DOWNSTREAM_OUTCOMES'): outcomes = {k: v for k, v in outcomes.items() if k in os.environ['SG_DOWNSTREAM_OUTCOMES'].split(',')}   # smoke only
    geo_names = [n for n in geo.columns if n in outcomes]
    all_models = E.LADDER + E.SINGLE + E.DROP_ONE + E.MISSINGNESS
    part_p = C.OUT / 'empirical_partial.json'; part_key = dict(verification=binding['verification_sha256'], code={k: v for k, v in C.downstream_code_hashes().items() if k in ('evaluate.py', 'features.py')})   # outcome definitions are recorded per outcome; the control block carries the shas of the control files it used
    control_shas = {p.name: C.sha_file(p) for p in sorted((C.OUT / 'controls').glob('*.parquet'))}
    report = dict(outcomes={}, sensitivity_full_population={}, groupings={}, provider_transfer={}, controls={}, population=dict(images=int(len(images)), primary=int(prim.sum()), primary_rule='U4E8-eligible rows' if has_sens else 'all rows (generation has no U4E8 flag)'))
    if part_p.exists():
        part = json.loads(part_p.read_text())
        if part.get('key') == part_key:
            report.update({k: part[k] for k in ('outcomes', 'sensitivity_full_population', 'groupings', 'provider_transfer') if k in part})
            if part.get('control_shas') == control_shas: report['controls'] = part.get('controls', {})
            else: log('empirical: control files changed since the checkpoint; the control block is recomputed')
            log(f'empirical: reusing partial checkpoint ({len(report["outcomes"])} outcomes)')
    def checkpoint(): C.save_json(part_p, dict(key=part_key, control_shas=control_shas, complete=False, **{k: report[k] for k in ('outcomes', 'sensitivity_full_population', 'groupings', 'provider_transfer', 'controls')}))
    # audit and ladder jobs (primary population)
    jobs = []
    for name, spec in outcomes.items():
        if name in report['outcomes'] and report['outcomes'][name].get('by_layer') is not None and len(report['outcomes'][name]['by_layer']) >= len(FULL_LAYERS) + len(LADDER_ONLY_LAYERS): continue
        if name.startswith('labes_'):                                     # registered municipal rule: observed subset, >= 30 images, >= 20 groups
            yv = np.asarray(spec['y'])[sel_p]; obs = np.isfinite(yv.astype(float)); ok, reason, stats = O.audit_outcome(yv[obs], g10[sel_p][obs], 'regression') if obs.sum() >= 30 else (False, f'{int(obs.sum())} images in municipalities with >= 5 respondents; fewer than 30', dict(n=int(obs.sum())))
            stats['images_observed'] = int(obs.sum())
        else: ok, reason, stats = O.audit_outcome(np.asarray(spec['y'])[sel_p], g10[sel_p], spec['task'])
        report['outcomes'][name] = dict(task=spec['task'], independence=spec['independence'], supported=ok, reason=reason, stats=stats, provenance=spec['provenance'], by_layer={})
        if not ok: continue
        models = all_models if name in geo_names else E.LADDER
        for L in FULL_LAYERS + LADDER_ONLY_LAYERS: jobs.append((name, spec, L, models if L in FULL_LAYERS else E.LADDER, sel_p, g10))
    with ProcessPoolExecutor(max_workers=POOL) as ex:
        for name, L, res in ex.map(_pool_ladder, jobs):
            report['outcomes'][name]['by_layer'][L] = res; checkpoint(); log(f'empirical {name} L{L}: ' + ' '.join(f'{k}={v:.3f}' for k, v in res['score_mean'].items()))
    # sensitivity: full population (U <= 8) at layer 12, ladder only
    if has_sens:
        jobs = []
        for name, spec in outcomes.items():
            if name in report['sensitivity_full_population'] or not report['outcomes'][name]['supported']: continue
            ok, reason, stats = O.audit_outcome(np.asarray(spec['y']), g10, spec['task'])
            if not ok: report['sensitivity_full_population'][name] = dict(supported=False, reason=reason); continue
            jobs.append((name, spec, 12, E.LADDER, sel_all, g10))
        with ProcessPoolExecutor(max_workers=POOL) as ex:
            for name, L, res in ex.map(_pool_ladder, jobs): report['sensitivity_full_population'][name] = dict(supported=True, n=res['n'], groups=res['groups'], score_mean=res['score_mean'], paired_summary=res['paired_summary']); checkpoint(); log(f'sensitivity full {name}: done')
    # grouping sensitivities on the camera-location outcomes, ladder only, primary layers
    for kind in ('block5km', 'block25km', 'place', 'badge'):
        if kind in report['groupings']: continue
        gk = _groups(S, images, kind); report['groupings'][kind] = dict(groups=int(len(np.unique(gk[sel_p]))), outcomes={}); jobs = []
        for name in geo_names:
            ok, reason, stats = O.audit_outcome(geo[name].to_numpy(float)[sel_p], gk[sel_p], 'regression')
            if not ok: report['groupings'][kind]['outcomes'][name] = dict(supported=False, reason=reason); continue
            report['groupings'][kind]['outcomes'][name] = dict(supported=True, by_layer={})
            for L in (12, 18): jobs.append((name, outcomes[name], L, E.LADDER, sel_p, gk))
        with ProcessPoolExecutor(max_workers=POOL) as ex:
            for name, L, res in ex.map(_pool_ladder, jobs): report['groupings'][kind]['outcomes'][name]['by_layer'][L] = res
        checkpoint(); log(f'grouping {kind} done')
    for name in geo_names:
        if name in report['provider_transfer']: continue
        fam, imgs, comp = E.family_frames(X, 12, S, ax); y = geo[name].to_numpy(float).copy(); y[~prim] = np.nan
        report['provider_transfer'][name] = E.provider_transfer('regression', y, sources, fam, comp, imgs, E.LADDER); checkpoint()
    log('provider transfer done')
    # negative controls on the evaluation (layer 12, camera-location outcomes, primary population)
    for L in CONTROL_LAYERS:
        if str(L) in report['controls']: continue
        jobs = [(name, geo[name].to_numpy(float), L, seed, sel_p, g10) for name in geo_names for seed in C.SEEDS]; ctrl = {}
        with ProcessPoolExecutor(max_workers=POOL) as ex:
            for name, _, out in ex.map(_pool_control, jobs): ctrl.setdefault(name, {}).update(out)
        report['controls'][str(L)] = ctrl; checkpoint(); log(f'controls L{L} done')
    # delta per family from the rotation null (Amendment 2), then readings
    fam_keys = {'composition': 'M1_composition - M0_controls', 'axes': 'M2_axes - M1_composition', 'spatial': 'M3_spatial - M2_axes', 'relations': 'M4_relations - M3_spatial', 'attention': 'M5_attention - M4_relations'}
    delta = {}
    for fam_name, key in fam_keys.items():
        rots = [abs(c[f'rotation_{s}'][key]['delta_mean']) for L in report['controls'] for c in report['controls'][L].values() for s in C.SEEDS if key in c.get(f'rotation_{s}', {})]
        delta[fam_name] = float(max(0.02, np.percentile(rots, 95))) if rots else 0.02
    readings = {}
    for name, rec in report['outcomes'].items():
        if not rec['supported']: readings[name] = dict(status='unsupported', reason=rec['reason']); continue
        fam_read = {}
        for fam_name, key in fam_keys.items():
            per = {}; statuses = []
            for L in [str(l) for l in FULL_LAYERS]:
                ps = rec['by_layer'].get(L, {}).get('paired_summary', {}); k2 = key if key in ps else next((k for k in ps if k.startswith(key.split(' - ')[0].split('(')[0])), None)
                if k2 is None: continue
                p = ps[k2]; ci = np.array(p['ci95_per_seed'])
                nulls = []
                if name in report['controls'].get(L, {}):
                    nulls = [report['controls'][L][name][f'{c}_{s}'].get(k2, {}).get('delta_mean') for s in C.SEEDS for c in ('content_geometry', 'rotation') if f'{c}_{s}' in report['controls'][L][name]]; nulls = [x for x in nulls if x is not None]
                sens = [report['groupings'][kind]['outcomes'].get(name, {}).get('by_layer', {}).get(L, {}).get('paired_summary', {}).get(k2, {}).get('delta_mean') for kind in report['groupings']]; sens = [x for x in sens if x is not None]
                adds = bool((ci[:, 0] > 0).all() and (not sens or all(np.sign(x) == np.sign(p['delta_mean']) for x in sens)) and (not nulls or p['delta_mean'] > np.percentile(nulls, 95)))
                none_at = bool((ci[:, 0] > -delta[fam_name]).all() and (ci[:, 1] < delta[fam_name]).all())
                st = 'adds information' if adds else ('no detectable information at delta' if none_at else 'inconclusive')
                per[L] = dict(status=st, delta_mean=p['delta_mean'], ci95_per_seed=p['ci95_per_seed'], null_deltas=nulls, sensitivity_deltas=sens, delta_threshold=delta[fam_name]); statuses.append(st)
            both = 'adds information' if statuses and all(s == 'adds information' for s in statuses) else ('no detectable information at delta' if statuses and all(s == 'no detectable information at delta' for s in statuses) else 'inconclusive')
            fam_read[fam_name] = dict(verdict_both_layers=both, per_layer=per)
        readings[name] = dict(status='evaluated', families=fam_read)
    verdicts = {}
    for fam_name in ('spatial', 'relations', 'attention', 'axes', 'composition'):
        v = [readings[n]['families'][fam_name]['verdict_both_layers'] for n in geo_names if readings.get(n, {}).get('status') == 'evaluated' and fam_name in readings[n]['families']]
        adds = sum(x == 'adds information' for x in v); none = sum(x == 'no detectable information at delta' for x in v)
        verdicts[fam_name] = dict(outcomes=len(v), adds=adds, none_at_delta=none, delta=delta[fam_name], verdict='adds information (>= 2 of 8 camera-location covariates)' if adds >= 2 else ('no detectable information at delta (>= 6 of 8, none adds)' if none >= 6 and adds == 0 else 'inconclusive'))
    report['readings'] = readings; report['verdicts'] = verdicts; report['delta'] = delta
    report['control_files_sha256'] = control_shas
    C.save_json(C.OUT / 'empirical.json', report)
    n_sup = sum(1 for r in report['outcomes'].values() if r['supported'])
    return write_receipt('empirical', binding, tables, t0, outcomes_supported=n_sup, outcomes_unsupported=[k for k, r in report['outcomes'].items() if not r['supported']], population=report['population'],
                         delta=delta, verdicts=verdicts, readings=readings, population_caveat=C.POPULATION_CAVEAT, human_validation='not_run',
                         note='effect sizes with group-bootstrap intervals; reconstruction targets are not validation; camera-location covariates and municipal shares are not the visible scene or perception')


def stage_human(binding, tables, store, human_file=None):
    t0 = time.time(); rec, joined = H.import_judgments(human_file, tables['scenes'])
    r = C.receipt_base(binding, tables, dict(complete=True, stage='human', seconds=time.time() - t0, human_validation=rec['status'], importer=rec, contract=H.CONTRACT, proposal=H.study_proposal()))
    C.save_json(C.OUT / 'human.receipt.json', r); return r


def stage_report(binding, tables, store):
    t0 = time.time(); recs = {n: json.loads((C.OUT / f'{n}.receipt.json').read_text()) for n in ('audit', 'features', 'engineering', 'aggregate', 'representation', 'empirical', 'human') if (C.OUT / f'{n}.receipt.json').exists()}
    emp = json.loads((C.OUT / 'empirical.json').read_text()); rep = json.loads((C.OUT / 'representation.json').read_text()); aud = json.loads((C.OUT / 'audit.json').read_text())
    h = ['<!doctype html><meta charset="utf-8"><title>Attention scene graphs: downstream instrument on the gallery</title><style>body{font-family:sans-serif;max-width:1200px;margin:2em auto;line-height:1.4}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:3px 6px}code{font-size:12px}.warn{background:#fff3cd;padding:.5em}</style>']
    h.append('<h1>Downstream instrument on the verified gallery generation</h1>')
    h.append(f'<p class="warn"><b>Population:</b> {C.POPULATION_CAVEAT}. <b>Statuses:</b> engineering {"PASSED" if recs.get("engineering", {}).get("engineering_passed") else "not passed"} · empirical: {recs.get("empirical", {}).get("outcomes_supported")} supported outcomes, unsupported {recs.get("empirical", {}).get("outcomes_unsupported")} · human validation: <b>{recs.get("human", {}).get("human_validation", "not_run")}</b>.</p>')
    h.append('<h2>Family verdicts (Amendment 2 rules; delta per family)</h2><pre>' + json.dumps(emp.get('verdicts', {}), indent=1) + '</pre>')
    h.append('<h2>Readings under the registered rule (primary layers 12 and 18; ΔR² with 95 % group-bootstrap intervals per seed)</h2><table><tr><th>outcome</th><th>independence</th><th>family</th><th>layer</th><th>status</th><th>Δ mean</th><th>CI per seed</th><th>null Δ (content-geometry / rotation)</th></tr>')
    for name, r in emp['readings'].items():
        if r['status'] != 'evaluated': h.append(f'<tr><td>{name}</td><td>{emp["outcomes"][name]["independence"]}</td><td colspan=6>unsupported: {r["reason"]}</td></tr>'); continue
        for fam, fr in r['families'].items():
            per = fr.get('per_layer', fr)
            for L, p in per.items():
                nd = p.get('null_deltas'); nds = '' if not nd else (', '.join(f'{x:.3f}' for x in nd) if isinstance(nd, list) else ' / '.join(', '.join(f'{x:.3f}' for x in nd[k]) for k in ('content_geometry', 'rotation')))
                h.append(f'<tr><td>{name}</td><td>{emp["outcomes"][name]["independence"]}</td><td>{fam}</td><td>{L}</td><td>{p["status"]}</td><td>{p["delta_mean"]:.3f}</td><td>{"; ".join(f"[{a:.3f}, {b:.3f}]" for a, b in p["ci95_per_seed"])}</td><td>{nds}</td></tr>')
    h.append('</table>')
    h.append('<h2>Ladder scores (out-of-fold R² or balanced accuracy, mean over seeds)</h2><table><tr><th>outcome</th><th>layer</th>' + ''.join(f'<th>{m}</th>' for m, _ in E.LADDER + E.SINGLE + E.DROP_ONE + E.MISSINGNESS) + '</tr>')
    for name, rec in emp['outcomes'].items():
        for L, r in rec.get('by_layer', {}).items():
            h.append(f'<tr><td>{name}</td><td>{L}</td>' + ''.join(f'<td>{r["score_mean"].get(m, float("nan")):.3f}</td>' if m in r['score_mean'] else '<td></td>' for m, _ in E.LADDER + E.SINGLE + E.DROP_ONE + E.MISSINGNESS) + '</tr>')
    h.append('</table>')
    h.append('<h2>Representation tests</h2><pre>' + json.dumps({k: v for k, v in rep.items()}, indent=1)[:60000] + '</pre>')
    h.append('<h2>Provider transfer (train on all other sources)</h2><pre>' + json.dumps(emp['provider_transfer'], indent=1) + '</pre>')
    h.append('<h2>Engineering</h2><pre>' + json.dumps({k: recs['engineering'][k] for k in ('invariances', 'controls', 'battery_current', 'engineering_passed')}, indent=1)[:30000] + '</pre>')
    h.append('<h2>Aggregation support</h2><pre>' + json.dumps(recs['aggregate']['summary'], indent=1) + '</pre><h2>Eligibility consequences</h2><pre>' + json.dumps(aud['eligibility'], indent=1) + '</pre>')
    h.append('<h2>Receipts</h2><pre>' + json.dumps({n: dict(complete=r['complete'], seconds=round(r['seconds'], 1), max_rss_gb=round(r.get('max_rss_gb', 0), 2), output_bytes=r.get('output_bytes')) for n, r in recs.items()}, indent=1) + '</pre>')
    (C.OUT / 'report').mkdir(exist_ok=True); (C.OUT / 'report/index.html').write_text('\n'.join(h))
    return write_receipt('report', binding, tables, t0)


STAGES = [('audit', stage_audit), ('features', stage_features), ('engineering', stage_engineering), ('aggregate', stage_aggregate),
          ('representation', stage_representation), ('empirical', stage_empirical), ('human', stage_human), ('report', stage_report)]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='all'); ap.add_argument('--human-file', default=None); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True); binding = C.bind_input(); log(f'input bound: {binding["root"]} verification {binding["verification_sha256"][:12]}')
    city = os.environ.get('SG_DOWNSTREAM_CITY') or None
    tables = C.load_tables(city=city); store = C.load_store_arrays()
    if city: keep = set(tables['candidates'].global_index.astype(int)); store = {k: v for k, v in store.items() if k in keep}; log(f'city filter {city}: {len(keep)} candidates')
    for name, fn in STAGES:
        if a.stage not in ('all', name): continue
        if name != 'human' and not a.force and stage_done(name, binding): log(f'{name}: current receipt, skipped'); continue
        if name == 'empirical':                                      # lean parent before forking workers: the atom and relation tables are not needed
            import gc; counts = {k: int(len(v)) for k, v in tables.items()}
            tables = {k: (v if k in ('scenes', 'candidates') else range(counts[k])) for k, v in tables.items()}; store = None; gc.collect(); log(f'empirical: parent trimmed, rss {rss_gb():.2f} GB')   # receipts still record every table's row count
        t0 = time.time(); log(f'{name}: start')
        rec = fn(binding, tables, store, a.human_file) if name == 'human' else fn(binding, tables, store)
        log(f'{name}: done {time.time() - t0:.0f}s rss {rss_gb():.2f} GB')
