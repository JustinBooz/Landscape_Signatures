"""Stage `native_panel`: reconcile the untouched native Apple camera candidates against the FINAL m6 protection and every known inspection, then
freeze whole-component development / holdout memberships BEFORE any pixel is read (a1 handoff step 1, camera plan step 1).

Candidates: the reviewer's source-recorded-rig native pool (full-contributor closure, named inspections excluded; authenticated by its artifact
manifest), joined one to one to the accepted m6 records (own native sidecar, resolve == metadata, finite own heading / pitch / roll / achieved FOV,
face known). Exclusion ledger, every reason kept per view:
  * m6 final closure quarantine;
  * the reviewer's named-inspection / pilot / protection flags (faces / quick48 / rig-metadata pilots, d3 anchors, known inspection, inherited-role crossing);
  * the d3 anchor test population (all 1,127 inspected anchor views, by capture);
  * the m6 principal cache population (12 captures whose features were consumed);
  * the stems of the earlier 479-face held-out tilt test (pilots/gravity/apple_oos.json);
  * and, transitively, any candidate whose camera graph (m6 final component + 5 m proximity) touches an inspected later panorama of the d2 camera
    population (13,628 crops / 3,407 panoramas), an inspected anchor or the m6 principal population.
Groups: union-find over the surviving candidates with the m6 final component and EVERY <= 15 m proximity link (conservative grouping: every
2..15 m pair stays inside one group, whatever its faces). A pair is a VALID paired-comparison pair (A1-C1) only when the two captures, 2..15 m apart
on any days, share at least one common usable face whose two views lie in the same registered native camera domain (provider, own native sidecar,
crop version and FOV variant; recipe `panel.domain`; different capture days may share the documented 2021 native rig domain). A group with a valid
pair is `paired_validation`; one without is `tilt_only` (single-image tilt evidence only, never counted as paired support). Development and the
paired holdout draw only paired-validation groups; the remaining tranche draws tilt-only groups into a separate tilt-only holdout. Order: sha256(seed | minimum capture id). Development takes whole groups until its
capture budget, then the holdout until its budget (a group exceeding the remaining budget is skipped). Total <= 400 captures (the handoff's initial
local CPU batch: a resource tranche, not a scientific minimum). Roles (train / val) are recorded, never changed; nothing here reads a pixel."""
import hashlib, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from metadata_intake import closure as CL
from . import common as CO

STAGE = 'native_panel'
OUTPUTS = dict(candidates='candidates_reconciled.parquet', groups='groups.parquet', pairs='pair_incidence.parquet', membership='membership.parquet', panel='panel.json')
CODE = {'acquisition/__init__.py': CO.HERE / '__init__.py', 'acquisition/common.py': CO.HERE / 'common.py', 'acquisition/native_panel.py': CO.HERE / 'native_panel.py',
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}


def _uf(n, edges):
    uf = CL.UF(n)
    for a, b in edges: uf.union(int(a), int(b))
    return np.array([uf.find(i) for i in range(n)])


def authenticate(recipe):
    paths, ident = {}, {}
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6_{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    ev = recipe['candidates']; mp = Path(ev['manifest'])
    if CO.sha(mp) != ev['manifest_sha256']: raise RuntimeError('native candidate artifact manifest differs: refused')
    man = CO.load_json(mp)
    for k, rel in ev['consume'].items():
        if CO.sha(mp.parent / rel) != man['files'][rel]['sha256']: raise RuntimeError(f'native candidate file {rel} differs from its artifact manifest: refused')
        paths[f'cand_{k}'] = mp.parent / rel
    ident['candidates'] = dict(manifest_sha256=ev['manifest_sha256'], consumed={k: man['files'][rel]['sha256'] for k, rel in ev['consume'].items()})
    for k, path in CO.authenticate_files(recipe['files']).items(): paths[k] = path; ident[k] = recipe['files'][k]['sha256']
    return paths, ident


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); inputs = dict(identities=ident)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    cfg = recipe['panel']
    CM = pd.read_parquet(paths['cand_membership']); cand = CM[CM.recorded_rig_candidate_after_m5].copy()
    V = pd.read_parquet(paths['m6_views'], columns=['observation_id', 'provider', 'provider_id', 'source_capture_group', 'split', 'block', 'camera_e', 'camera_n', 'captured_at', 'provider_view', 'image_type', 'face_deg', 'pixel_sha256', 'sample_key'])
    C = pd.read_parquet(paths['m6_captures'], columns=['capture', 'split', 'm6_quarantined', 'm6_component', 'e', 'n'])
    R = pd.read_parquet(paths['m6_records'], columns=['observation_id', 'apple_sidecar_source', 'apple_sidecar_sha256', 'apple_sidecar_member', 'resolve', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'face'])
    X = cand[['observation_id', 'source_capture_group', 'faces_pilot_member', 'quick48_pilot_member', 'rig_metadata_sample_member', 'd3_anchor_member', 'known_inspection_member', 'touches_known_inspection', 'touches_known_protected', 'crosses_inherited_roles']].merge(V, on=['observation_id', 'source_capture_group'], how='left').merge(R, on='observation_id', how='left')
    if X.provider.isna().any() or X.resolve.isna().any() or len(X) != len(cand): raise RuntimeError('native candidates do not join one to one to the m6 views / records: refused')
    X = X.merge(C.rename(columns=dict(capture='source_capture_group', split='capture_split')), on='source_capture_group', how='left')
    own = (X.resolve == 'metadata') & (X.apple_sidecar_source == 'native_archive_sidecar') & np.isfinite(X.heading_rad) & np.isfinite(X.pitch_rad) & np.isfinite(X.roll_rad) & np.isfinite(X.fov_deg_recorded) & X.face.isin([0, 1, 2, 3]) & (X.fov_deg_recorded >= 30)
    reasons = [[] for _ in range(len(X))]
    def flag(mask, why):
        for i in np.flatnonzero(np.asarray(mask, bool)): reasons[i].append(why)
    flag(~own, 'own recorded orientation / FOV / face not complete (resolve, sidecar, finite, fov >= 30)')
    flag(X.m6_quarantined.fillna(True).astype(bool), 'm6 final closure quarantine')
    for col in ('faces_pilot_member', 'quick48_pilot_member', 'rig_metadata_sample_member', 'd3_anchor_member', 'known_inspection_member', 'touches_known_inspection', 'touches_known_protected', 'crosses_inherited_roles'): flag(X[col].fillna(True).astype(bool), f'reviewer flag {col}')
    AQ = pd.read_parquet(paths['d3_anchor_query_states'], columns=['source_capture_group', 'camera_e', 'camera_n']); flag(X.source_capture_group.isin(set(AQ.source_capture_group)), 'd3 anchor test capture (inspected)')
    idx = CO.load_json(paths['m6_cache_index'])['records']; flag(X.source_capture_group.isin(set(idx)), 'm6 principal cache population (features consumed)')
    oos = set(CO.load_json(paths['apple_oos'])['stems']); stem = X.sample_key.map(dict(zip(pd.read_parquet(paths['cand_locators']).sample_key, pd.read_parquet(paths['cand_locators']).stem)))
    flag(stem.isin(oos), 'stem of the earlier 479-face held-out tilt test')
    # transitive camera-graph exposure: candidates + inspected nodes (later camera population, anchors, m6 principal) through m6 components and 5 m
    LP = pd.read_parquet(paths['d3_later_panoramas'], columns=['pano_id', 'lv95_e', 'lv95_n']); ADM = pd.read_parquet(paths['d2_admitted_population'], columns=['pano_id']); LP = LP[LP.pano_id.astype(str).isin(set(ADM.pano_id.astype(str)))]
    caps = X.groupby('source_capture_group').agg(e=('camera_e', 'first'), n=('camera_n', 'first'), comp=('m6_component', 'first')).reset_index()
    pc = C[C.capture.isin(set(idx))]
    nodes = pd.concat([caps.assign(kind='candidate', key=caps.source_capture_group)[['key', 'kind', 'e', 'n', 'comp']],
                       LP.assign(kind='inspected_later', key='later:' + LP.pano_id.astype(str), e=LP.lv95_e, n=LP.lv95_n, comp=lambda d: [dict(zip(C.capture, C.m6_component)).get(k, k) for k in d.key])[['key', 'kind', 'e', 'n', 'comp']],
                       AQ.groupby('source_capture_group').agg(e=('camera_e', 'first'), n=('camera_n', 'first')).reset_index().assign(kind='inspected_anchor').rename(columns=dict(source_capture_group='key')).assign(comp=lambda d: d.key.map(dict(zip(C.capture, C.m6_component))))[['key', 'kind', 'e', 'n', 'comp']],
                       pc.assign(kind='m6_principal', key=pc.capture, comp=pc.m6_component)[['key', 'kind', 'e', 'n', 'comp']]], ignore_index=True).drop_duplicates('key')
    xy = nodes[['e', 'n']].to_numpy(float); edges = list(cKDTree(xy).query_pairs(float(cfg['exposure_link_m'])))
    first = {}
    for i, c in enumerate(nodes.comp.astype(str)):
        if c in first: edges.append((first[c], i))
        else: first[c] = i
    root = _uf(len(nodes), edges); bad_roots = set(root[nodes.kind.values != 'candidate']); exposed = dict(zip(nodes.key, [r in bad_roots for r in root]))
    flag(X.source_capture_group.map(exposed).fillna(True).astype(bool), 'camera graph (m6 component + 5 m) touches an inspected later / anchor / m6 principal capture')
    X['exclusion_reasons'] = ['; '.join(r) for r in reasons]; X['eligible'] = [not r for r in reasons]
    RI = pd.read_parquet(paths['cand_raw_inputs'], columns=['observation_id', 'crop_version', 'fov_variant']); X = X.merge(RI, on='observation_id', how='left')
    dom = cfg['domain']; X['domain'] = [f'apple|native_archive_sidecar|crop_version={cv}|fov_variant={fv}' if (p_ == 'apple' and fv in dom['fov_variants']) else '' for p_, cv, fv in zip(X.provider, X.crop_version, X.fov_variant)]
    flag(X.domain == '', 'outside the registered native camera domain'); X['exclusion_reasons'] = ['; '.join(r) for r in reasons]; X['eligible'] = [not r for r in reasons]
    E = X[X.eligible].copy(); capsE = E.groupby('source_capture_group').agg(e=('camera_e', 'first'), n=('camera_n', 'first'), comp=('m6_component', 'first'), day=('captured_at', lambda s: str(s.iloc[0])[:10]), split=('capture_split', 'first'), heading=('heading_rad', 'first'), views=('observation_id', 'size')).reset_index()
    hi = float(cfg['pair_max_m']); lo = float(cfg['pair_min_m']); xy = capsE[['e', 'n']].to_numpy(float); pr = list(cKDTree(xy).query_pairs(hi)) if len(capsE) > 1 else []
    edges = list(pr); first = {}
    for i, c in enumerate(capsE.comp.astype(str)):
        if c in first: edges.append((first[c], i))
        else: first[c] = i
    g = _uf(len(capsE), edges); capsE['group'] = [capsE.source_capture_group.iloc[np.flatnonzero(g == r)].min() for r in g]
    fd = {c: {(int(f), d_) for f, d_ in zip(g.face, g.domain)} for c, g in E.groupby('source_capture_group')}; prow = []; pairable = set()
    for a, b in pr:
        d = math.hypot(xy[a, 0] - xy[b, 0], xy[a, 1] - xy[b, 1]); ca, cb = capsE.source_capture_group.iloc[a], capsE.source_capture_group.iloc[b]
        common = sorted({f for f, d_ in fd[ca]} & {f for f, d_ in fd[cb]}); valid_faces = sorted(f for f in common if {d_ for f2, d_ in fd[ca] if f2 == f} & {d_ for f2, d_ in fd[cb] if f2 == f})
        ok = bool(lo <= d <= hi and valid_faces); prow.append(dict(group=capsE.group.iloc[a], capture_a=ca, capture_b=cb, dist_m=d, day_a=capsE.day.iloc[a], day_b=capsE.day.iloc[b], same_day=capsE.day.iloc[a] == capsE.day.iloc[b],
                                                                    faces_a='|'.join(FACE_NAME[f] for f, _ in sorted(fd[ca])), faces_b='|'.join(FACE_NAME[f] for f, _ in sorted(fd[cb])), common_faces='|'.join(FACE_NAME[f] for f in valid_faces), in_distance_window=bool(lo <= d <= hi), valid_paired_comparison=ok))
        if ok: pairable.add(capsE.group.iloc[a])
    PR_ = pd.DataFrame(prow, columns=['group', 'capture_a', 'capture_b', 'dist_m', 'day_a', 'day_b', 'same_day', 'faces_a', 'faces_b', 'common_faces', 'in_distance_window', 'valid_paired_comparison'])
    G = capsE.groupby('group').agg(captures=('source_capture_group', 'size'), views=('views', 'sum'), splits=('split', lambda s: '|'.join(sorted(set(s)))), days=('day', lambda s: '|'.join(sorted(set(s))))).reset_index()
    G['pairable'] = G.group.isin(pairable); G['support'] = np.where(G.pairable, 'paired_validation', 'tilt_only'); G['order'] = [hashlib.sha256(f'{cfg["seed"]}|{x}'.encode()).hexdigest() for x in G.group]; G = G.sort_values('order').reset_index(drop=True)
    budget = dict(development=int(cfg['development_captures']), holdout=int(cfg['holdout_captures'])); used = dict(development=0, holdout=0, holdout_tilt_only=0); G['cohort'] = 'unassigned'; cap = int(cfg['max_inspected_captures'])
    for i, r in G.iterrows():   # paired-validation groups first (seeded order), whole groups only
        if not r.pairable: continue
        for c in ('development', 'holdout'):
            if used[c] + r.captures > budget[c] or sum(used.values()) + r.captures > cap: continue   # a group exceeding the remaining budget is skipped; never split
            G.at[i, 'cohort'] = c; used[c] += int(r.captures); break
    if cfg.get('tilt_only_fill', True):
        for i, r in G.iterrows():   # then single-image tilt-only groups into a separate tilt-only holdout, up to the tranche
            if r.pairable or G.at[i, 'cohort'] != 'unassigned': continue
            if sum(used.values()) + r.captures > cap: continue
            G.at[i, 'cohort'] = 'holdout_tilt_only'; used['holdout_tilt_only'] += int(r.captures)
    if used['development'] + used['holdout'] > int(cfg['max_inspected_captures']): raise RuntimeError('panel exceeds the inspected-capture tranche: refused')
    capsE['cohort'] = capsE.group.map(dict(zip(G.group, G.cohort)))
    Mm = E.merge(capsE[['source_capture_group', 'group', 'cohort']], on='source_capture_group'); Mm = Mm[Mm.cohort.isin(['development', 'holdout', 'holdout_tilt_only'])].copy()
    led = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'pixel_sha256', 'payload_archive', 'payload_offset', 'payload_size'], filter=ds.field('observation_id').isin(Mm.observation_id.tolist())).to_pandas()
    Mm = Mm.merge(led.rename(columns=dict(pixel_sha256='ledger_pixel_sha256')), on='observation_id', how='left')
    if Mm.payload_archive.isna().any() or (Mm.ledger_pixel_sha256 != Mm.pixel_sha256).any(): raise RuntimeError('panel views lack a ledger payload or their pixel digests differ between m6 and the ledger: refused')
    Mm['archive_path'] = [str(Path(paths['images_ledger']).parent / a) for a in Mm.payload_archive]; Mm['face_name'] = Mm.face.astype(int).map(FACE_NAME)
    # disjointness asserted before any image is read
    by = {c: set(Mm.group[Mm.cohort == c]) for c in ('development', 'holdout', 'holdout_tilt_only')}
    if (by['development'] & by['holdout']) or (by['development'] & by['holdout_tilt_only']) or (by['holdout'] & by['holdout_tilt_only']): raise RuntimeError('cohort group overlap: refused')
    PR_['cohort'] = PR_.group.map(dict(zip(G.group, G.cohort)))
    cols = ['observation_id', 'source_capture_group', 'provider_id', 'group', 'cohort', 'split', 'capture_split', 'block', 'camera_e', 'camera_n', 'captured_at', 'sample_key', 'provider_view', 'image_type', 'face', 'face_name', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded',
            'apple_sidecar_member', 'apple_sidecar_sha256', 'pixel_sha256', 'archive_path', 'payload_offset', 'payload_size', 'm6_component', 'domain', 'crop_version', 'fov_variant']
    MC_ = Mm[cols].sort_values(['cohort', 'group', 'source_capture_group', 'face']).reset_index(drop=True)
    CO.save_parquet(X[['observation_id', 'source_capture_group', 'split', 'face', 'resolve', 'm6_quarantined', 'm6_component', 'eligible', 'exclusion_reasons']], sd / OUTPUTS['candidates']); CO.save_parquet(G, sd / OUTPUTS['groups']); CO.save_parquet(PR_, sd / OUTPUTS['pairs']); CO.save_parquet(MC_, sd / OUTPUTS['membership'])
    panel = dict(schema='a1-native-panel-v1', rules=cfg, frozen_before_pixels=True, candidates=dict(views=int(len(X)), captures=int(X.source_capture_group.nunique()), eligible_views=int(X.eligible.sum()), eligible_captures=int(E.source_capture_group.nunique())),
                 exclusions={w: int(sum(w in r for r in reasons)) for w in sorted({w for r in reasons for w in r})},
                 groups=dict(total=int(len(G)), paired_validation=int(G.pairable.sum()), tilt_only=int((~G.pairable).sum()), development=int((G.cohort == 'development').sum()), holdout=int((G.cohort == 'holdout').sum()), holdout_tilt_only=int((G.cohort == 'holdout_tilt_only').sum())),
                 pair_incidence=dict(distance_pairs_le_15m=int(len(PR_)), in_window=int(PR_.in_distance_window.sum()), valid_paired=int(PR_.valid_paired_comparison.sum()), invalid_no_common_face=int((PR_.in_distance_window & (PR_.common_faces == '')).sum()),
                                     valid_by_cohort=PR_[PR_.valid_paired_comparison].cohort.value_counts().astype(int).to_dict(), valid_cross_day=int((PR_.valid_paired_comparison & ~PR_.same_day).sum()),
                                     valid_common_face_instances={c: int(PR_[PR_.valid_paired_comparison & (PR_.cohort == c)].common_faces.str.split('|').str.len().sum()) for c in ('development', 'holdout')}),
                 domain_policy=cfg['domain'],
                 membership={c: dict(captures=int(MC_[MC_.cohort == c].source_capture_group.nunique()), views=int((MC_.cohort == c).sum()), by_face=MC_[MC_.cohort == c].face_name.value_counts().astype(int).to_dict(), by_role=MC_[MC_.cohort == c].drop_duplicates('source_capture_group').capture_split.value_counts().astype(int).to_dict(),
                                     days=sorted(set(MC_[MC_.cohort == c].captured_at.astype(str).str[:10]))) for c in ('development', 'holdout', 'holdout_tilt_only')},
                 inspected_captures_total=int(MC_.source_capture_group.nunique()), statement='memberships are frozen here before any pixel read; the holdout is fresh with respect to every listed inspection and is never recycled after its outcome is read')
    CO.save_json(sd / OUTPUTS['panel'], panel); rec = S.write(sd, rsha, inputs, dict(panel=panel, seconds=round(time.time() - t0, 1)), log); log(f'native panel: {panel["membership"]}'); return rec
