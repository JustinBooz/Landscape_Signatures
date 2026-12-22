"""Stage `prep_a21` (a21; Codex a20 review): metadata-only preparation of the G2-DX / G2-P review package from the AUTHENTICATED G2-D outcome. It is
not an executor stage: no pixel, no tile, no request, no exposure or authorization registration. It runs the executors' own pure functions so
that the reviewed recipes carry exact identities.

1. G2-D outcome (g2_dev.g2d_outcome):
   - every admitted record re-verified against the G2-D ledger (read-only) and equal to the run report's sources;
   - P1 and the G2-D ledger states recorded.
2. G2-DX membership (g2_dev.membership):
   - provenance-verified producer views and reading-free corresponding pairs, with exact digests;
   - the rule core of exposure_dev_v2 checked read-only (0 new units);
   - the resource ledger.
3. Reading separability on the REAL metadata, with zero estimator noise. For every competitor reading, the TE statistic it would score if the
   predeclared reading were true, under reading-selection-v2 (worst-face median per-view hypot) and under the a19 statistic. This shows what each
   rule can separate given these panoramas' actual tilts (a metadata property, not a result).
4. G2-P:
   - the exact tile list of the 8 parity panoramas (g2_parity.tile_plan from their authenticated records);
   - the stored views each compare would read (provenance-verified, with their JPEG byte digests);
   - the byte / request ceilings."""
import json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_dev as GD, g2_parity as GP, google_ta as GT, prep_a14 as PA14, screen_budget as SB

STAGE = 'prep_a21'
OUTPUTS = dict(g2dx_views='g2dx_views.parquet', g2dx_pairs='g2dx_pairs.parquet', g2dx='g2dx_summary.json', separability='separability.json', g2p_tiles='g2p_tiles.parquet', g2p_views='g2p_views.parquet', g2p='g2p_summary.json', summary='summary.json')
CODE = {**GP.CODE, 'acquisition/prep_a21.py': CO.HERE / 'prep_a21.py'}
PACKAGES = GP.PACKAGES
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES); pr = recipe['prep21']
    rec, K, rep, ident = GD.g2d_outcome(pr['g2d']); paths14, i14 = PA14.accepted_record(pr['prep_a14'], 'prep_a14'); p19, i19 = PA14.accepted_record(pr['prep_a19'], 'prep_a19')
    H = EX.History(recipe['exposure_history']['root'], recipe['exposure_history']['anchors']); H.__enter__()
    try:
        H.load(); hstate = H.state()
        if hstate != recipe['exposure_history']['expected']: raise EX.HistoryRefused('exposure history is not at its pinned state: refused')
        t1b = next(e['name'] for e in H.entries() if e['name'].startswith('t1b_front_'))
        res = compute(pr, recipe, rec, K, rep, paths14, p19, H, t1b)
    finally: H.__exit__()
    inputs = dict(g2d=ident, prep_a14=i14, prep_a19=i19, exposure_history=hstate)
    done = S.complete(sd, rsha, inputs, log)
    if done is not None: return done
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    return S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log)


def compute(pr, recipe, rec, K, rep, paths14, p19, H, t1b):
    G14 = pd.read_parquet(paths14['closure_groups']); t = G14[G14.reserved_role == 't1b']; groups = dict(zip(t.capture, t.group)); rec = {c: v for c, v in rec.items() if c in groups}
    p, _ = CO.authenticate_m6(recipe['m6']['consume']); cap = pd.read_parquet(p['captures'], columns=['capture', 'e', 'n', 'm6_component']); pos = cap.set_index('capture')
    views = pd.read_parquet(p['views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_view']); views = views[views.provider == 'google']
    led = pr['images_ledger']
    if CO.sha(led['path']) != led['sha256']: raise RuntimeError('the images ledger differs from its pin: refused')
    LG = ds.dataset(led['path']).to_table(columns=['observation_id', 'provider_id', 'generation', 'metadata_json', 'archive_path', 'stored_width', 'stored_height', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256', 'jpeg_sha256'], filter=ds.field('provider') == 'google').to_pandas()
    V, Pp = GD.membership(rec, K, views, LG, groups, pos, pr['pair_min_m'], pr['pair_max_m']); closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(pr['exposure_link_radius_m']), CO.M6_MANIFEST[:12])
    caps_ = sorted(set(V.capture)); units = sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in caps_])); parents = XD2.check_units(H, caps_, units, [t1b])
    items = GD.items_of(V, Path(led['path']).parent)
    from encounter_data import camera as CM
    rl = GD.resource_ledger(dict(workers=pr['workers'], match_workers=pr['match_workers'], resources=pr['resources']), len(V), len(Pp))
    g2dx = dict(schema='a21-g2dx-membership-v1', status='metadata only: the executor is not run', views=int(len(V)), captures=len(caps_), groups=int(V.group.nunique()), views_by_face={str(int(f)): int((V.face_deg == f).sum()) for f in GT.FACES},
                pairs=int(len(Pp)), capture_pairs=int(Pp[['capture_a', 'capture_b']].drop_duplicates().shape[0]) if len(Pp) else 0, pair_observation_ceiling_by_face={str(int(f)): int(((Pp.face_a == f).sum() + (Pp.face_b == f).sum()) if len(Pp) else 0) for f in GT.FACES},
                views_digest=CO.digest(sorted(V.observation_id)), items_digest=CO.digest([CM.item_identity(it) for it in items]), pairs_digest=CO.digest(Pp.pair_id.tolist()), development_entry_rule_core=dict(parents=parents, captures=len(caps_), units=len(units), new_units=0),
                resource_ledger=rl, not_admitted_or_excluded=dict(g2d_keys=int(len(K)), admitted=len(rec)))
    # ---------------------------------------------------------------- separability (zero estimator noise, real metadata)
    Tt = pd.DataFrame([dict(observation_id=r.observation_id, capture=r.capture, face_deg=r.face_deg, **dict(zip(('est_pitch', 'est_roll'), GT.face_tilt(rec[r.capture]['heading_deg'], rec[r.capture]['pitch_rad'], rec[r.capture]['roll_rad'], r.face_deg, GT.TE_PREDECLARED)))) for r in V.itertuples(index=False)])
    te = GD.te_tables(Tt, rec, dict(margin_deg=1.0, max_median_deg=1.0))
    sep = dict(schema='a21-reading-separability-v1', statement='zero-noise TE statistics on the real G2-D tilts if the predeclared reading were true: a property of the metadata, not a result',
               te_v2_worst_face={k: v['worst_face'] for k, v in te['readings'].items()}, te_a19_pooled={k: v['pooled']['hypot_a19'] for k, v in te['readings'].items()}, te_v2_margin=te['margin_deg'], te_a19_margin=te['a19_statistic']['margin_deg'],
               panorama_tilt_deg=dict(median=round(float(np.median([math.degrees(math.hypot(v['pitch_rad'], v['roll_rad'])) for v in rec.values()])), 3)),
               ta='an s-flip moves only the 90 / 270 faces (by 180 deg) and a c-flip every face (by 180 deg): separable whenever those faces hold observations; the ceilings are in g2dx_summary')
    # ---------------------------------------------------------------- G2-P
    PC = pd.read_parquet(p19['parity_candidates']); Tp, ref = GP.tile_plan(rec, sorted(PC.capture), int(pr['parity']['max_tiles_per_panorama']))
    PV = V[V.capture.isin(set(PC.capture))][['observation_id', 'capture', 'provider_view', 'payload_archive', 'payload_offset', 'payload_size', 'jpeg_sha256']].sort_values(['capture', 'provider_view']).reset_index(drop=True)
    g2p = dict(schema='a21-g2p-plan-preview-v1', status='metadata only: no plan stage, no authorization', panoramas=int(Tp.pano.nunique()), tiles=int(len(Tp)), tiles_digest=CO.digest(Tp.key.tolist()), refusals=ref, by_panorama=Tp.groupby('capture').size().astype(int).to_dict(),
               zoom=sorted(set(Tp.zoom.astype(int))), canvas=sorted({(int(a), int(b)) for a, b in zip(Tp.width, Tp.height)}), stored_views=int(len(PV)), stored_views_digest=CO.digest(PV.observation_id.tolist()),
               caps=dict(max_requests=int(pr['parity']['max_requests']), max_tile_bytes=int(pr['parity']['max_tile_bytes']), max_total_bytes=int(pr['parity']['max_total_bytes']), fits=bool(len(Tp) <= int(pr['parity']['max_requests']))),
               forecast=dict(requests=int(len(Tp)), wall_s_at_1s_pacing=int(len(Tp)), bytes_ceiling=int(len(Tp)) * int(pr['parity']['max_tile_bytes']), compare_cpu_s='seconds (8 stitches at 4096 x 2048 + 4 renders each; measured on synthetic 1024 x 512 in the tests)'),
               statement='functional, domain-limited parity: it cannot establish the unrecorded historical environment')
    summ = dict(g2d=dict(admitted=len(rec)), g2dx=dict(views=g2dx['views'], pairs=g2dx['pairs'], new_units=0), separability=dict(te_v2_margin=sep['te_v2_margin'], te_a19_margin=sep['te_a19_margin']), g2p=dict(tiles=g2p['tiles'], panoramas=g2p['panoramas'], refused=len(ref)))
    return dict(tables=dict(g2dx_views=V, g2dx_pairs=Pp, g2p_tiles=Tp, g2p_views=PV), json=dict(g2dx=g2dx, separability=sep, g2p=g2p, summary=summ))
