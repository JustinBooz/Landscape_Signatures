"""Stage `settings_plan`: the finite, frozen, metadata-only target envelope (cohort planning guidance; a1 handoff step 4). No network, no pixels.

Candidate settings come from the ACCEPTED m6 consumption manifest (closure-filtered protocol lists; roles and settings unchanged):
  * represented targets: settings of represented evaluation pairs that also occur among the represented fitting pairs (compatible);
  * excluded targets: settings of excluded-settings evaluation pairs (held-out groups);
  * fitting-only reserve: settings that occur in fitting lists and in no evaluation list.
Positive geography: a setting is eligible only when its centroid's own 500 m block holds eligible views of exactly one inherited role (train or val),
when none of its captures is quarantined, and when its capture extent is at most max_extent_m. Unknown, mixed or sealed blocks are never a safe default.
Ordering is metadata only. Existing recorded provider candidates (the 2026-09-30 acquisition ledger, status 'candidate'; never 'held' or 'excluded'
rows) are counted within 5 m and 20 m, but only those whose own block is positive. Rank: providers with a camera-geometry route (Apple, Google,
Mapillary, Panoramax) within 20 m, candidates within 5 m, candidates within 20 m, then sha256(seed | setting). Selection is greedy in rank order with a
minimum spacing across ALL selected settings; a setting takes one role only (represented, then excluded, then reserve). Frozen output: 25 represented, 25 excluded and 5 reserve settings (55, with their replacement
order and query envelopes), and the first remote subset of 12 (5 / 5 / 2). Nothing is ranked by embeddings, outcomes or imagery."""
import hashlib, math, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
from . import common as CO

STAGE = 'settings_plan'
OUTPUTS = dict(settings='settings.parquet', remote_subset='remote_subset.parquet', plan='plan.json')
CODE = {'acquisition/__init__.py': CO.HERE / '__init__.py', 'acquisition/common.py': CO.HERE / 'common.py', 'acquisition/settings_plan.py': CO.HERE / 'settings_plan.py', **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
GEOMETRY_PROVIDERS = ('apple', 'google', 'mapillary', 'panoramax')
TO_WGS = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)


def block_of(e, n, m=500): return f'{int(math.floor(e / m))}:{int(math.floor(n / m))}'


def positive_blocks(V):
    """{block: role} for blocks whose eligible views hold exactly one inherited role (train / val)."""
    g = V.groupby('block').split.agg(lambda s: sorted(set(s))); return {b: r[0] for b, r in g.items() if len(r) == 1 and r[0] in ('train', 'val')}


def authenticate(recipe):
    paths, ident = {}, {}
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6_{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    for k, path in CO.authenticate_files(recipe['plan_files']).items(): paths[k] = path; ident[k] = recipe['plan_files'][k]['sha256']
    return paths, ident


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); inputs = dict(identities=ident)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    cfg = recipe['settings_plan']
    V = pd.read_parquet(paths['m6_views'], columns=['source_capture_group', 'provider', 'split', 'block', 'camera_e', 'camera_n'])
    C = pd.read_parquet(paths['m6_captures'], columns=['capture', 'provider', 'split', 'setting', 'e', 'n', 'm6_quarantined', 'm6_component'])
    O = pd.read_parquet(paths['m6_ordered_pairs'], columns=['pair_id', 'setting', 'context', 'target']); prot = CO.load_json(paths['m6_protocols'])
    setting_of = lambda ids: set(O.setting[O.pair_id.isin(set(ids))].astype(int))
    rep_fit, rep_eval = setting_of(prot['represented']['fit']), setting_of(prot['represented']['eval']); exc_fit, exc_eval = setting_of(prot['excluded_settings']['fit']), setting_of(prot['excluded_settings']['eval'])
    roles = {'represented': sorted(rep_eval & rep_fit), 'excluded_settings': sorted(exc_eval), 'reserve': sorted((rep_fit | exc_fit) - rep_eval - exc_eval)}
    pos = positive_blocks(V); Cs = C.groupby('setting').agg(e=('e', 'mean'), n=('n', 'mean'), e0=('e', 'min'), e1=('e', 'max'), n0=('n', 'min'), n1=('n', 'max'), captures=('capture', 'size'), providers=('provider', lambda s: '|'.join(sorted(set(s)))), quarantined=('m6_quarantined', 'sum'), splits=('split', lambda s: '|'.join(sorted(set(s)))))
    L = pd.read_parquet(paths['old_ledger'], columns=['source', 'source_id', 'status', 'lv95_e', 'lv95_n']); L = L[L.status == 'candidate'].copy()
    L['block'] = [block_of(e, n) for e, n in zip(L.lv95_e, L.lv95_n)]; L = L[L.block.isin(set(pos))].reset_index(drop=True)   # positive own block BEFORE any other field is used
    tree = cKDTree(L[['lv95_e', 'lv95_n']].to_numpy(float)); rows = []
    for role, sets in roles.items():
        for s in sets:
            if s not in Cs.index: continue
            c = Cs.loc[s]; b = block_of(c.e, c.n); ok = b in pos and int(c.quarantined) == 0 and math.hypot(c.e1 - c.e0, c.n1 - c.n0) <= cfg['max_extent_m']
            near20 = L.iloc[tree.query_ball_point([c.e, c.n], 20.0)] if len(L) else L; near5 = L.iloc[tree.query_ball_point([c.e, c.n], 5.0)] if len(L) else L
            rows.append(dict(setting=int(s), role=role, e=float(c.e), n=float(c.n), extent_m=float(math.hypot(c.e1 - c.e0, c.n1 - c.n0)), e0=float(c.e0), e1=float(c.e1), n0=float(c.n0), n1=float(c.n1), block=b, block_role=pos.get(b, 'not_positive'), eligible=bool(ok), captures=int(c.captures), providers=c.providers, splits=c.splits,
                             cand_20m=int(len(near20)), cand_5m=int(len(near5)), geometry_providers_20m=int(near20.source.isin(GEOMETRY_PROVIDERS).groupby(near20.source).any().sum()) if len(near20) else 0,
                             cand_by_provider_20m='|'.join(f'{k}:{v}' for k, v in sorted(near20.source.value_counts().items())) if len(near20) else '', order=hashlib.sha256(f'{cfg["seed"]}|{role}|{s}'.encode()).hexdigest()))
    T = pd.DataFrame(rows); T = T[T.eligible].sort_values(['role', 'geometry_providers_20m', 'cand_5m', 'cand_20m', 'order'], ascending=[True, False, False, False, True]).reset_index(drop=True)
    want = dict(represented=cfg['represented'], excluded_settings=cfg['excluded'], reserve=cfg['reserve']); sel, taken = [], []   # one role per setting; spacing across all selected
    for role, k in want.items():
        chosen = []
        for r in T[T.role == role].itertuples(index=False):
            if len(chosen) >= k: break
            if any(r.setting == q.setting or math.hypot(r.e - q.e, r.n - q.n) < cfg['min_spacing_m'] for q in taken): continue
            chosen.append(r); taken.append(r)
        sel += [dict(r._asdict(), role_rank=i) for i, r in enumerate(chosen)]
    P = pd.DataFrame(sel); P['plan_id'] = [f'{r.role}:{r.role_rank:02d}:{r.setting}' for r in P.itertuples(index=False)]
    lon, lat = TO_WGS.transform(P.e.values, P.n.values); P['lat'], P['lon'] = lat, lon; h = float(cfg['envelope_m'])
    P['bbox_wgs84'] = [list(TO_WGS.transform(a - h, b - h)) + list(TO_WGS.transform(c + h, d + h)) for a, b, c, d in zip(P.e0, P.n0, P.e1, P.n1)]   # [w, s, e, n]: the setting's capture extent + envelope
    sub = dict(represented=cfg['remote']['represented'], excluded_settings=cfg['remote']['excluded'], reserve=cfg['remote']['reserve'])
    R = pd.concat([P[(P.role == role) & (P.role_rank < k)] for role, k in sub.items()]).reset_index(drop=True)
    CO.save_parquet(P, sd / OUTPUTS['settings']); CO.save_parquet(R, sd / OUTPUTS['remote_subset'])
    plan = dict(schema='a1-settings-plan-v1', rules=cfg, candidate_settings={k: len(v) for k, v in roles.items()}, eligible_settings=T.role.value_counts().astype(int).to_dict(), selected=P.role.value_counts().astype(int).to_dict(), remote_subset=R.plan_id.tolist(),
                positive_blocks=len(pos), statement='a finite operational screen envelope frozen before any provider request or image; not a sample-size claim and not readiness')
    CO.save_json(sd / OUTPUTS['plan'], plan); rec = S.write(sd, rsha, inputs, dict(plan=plan, seconds=round(time.time() - t0, 1)), log); log(str(plan)[:1500]); return rec
