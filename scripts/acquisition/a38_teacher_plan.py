#!/usr/bin/env python3
"""Exact frozen-teacher extraction PLAN for the pilot views that lack a teacher row (Codex a37 release: plan only; no model download, no GPU, no
execution until reviewed). Read-only; writes the plan record and its item table.

Scope, tied to successful alignment coverage: exactly the views WITHOUT a teacher row that occur in a derived view pair of an aligned_translation
pair whose state is depth_unavailable, i.e. the pair already passed the valid-cheirality inliers, per-crop support and the layout check under the
pooled pose and stopped only for missing teacher depth. Wider tiers (all teacher-less views of translation-aligned captures; all 566 of the scope)
are counted for context and are NOT in the plan.

Route and trust roots (existing, unchanged): the accepted d3 frozen-teacher route as pinned by the a8 pilot preflight recipe (teacher_local
load_assets + admission, teacher_batches.checkpoint_batch in the pinned attention_pass runtime, local assets mirror), the d3 generation and recipe,
the accepted extraction binding, the r4 bundle pins (existing rows; the new rows would be a separate namespace, never merged into r4). Every item's
pixel digest is the one the run's bound producer verified before featuring it. The items are already-read pixels inside the registered a38 entry,
so an extraction would register a reanalysis entry (no new pixel read).

  a38_teacher_plan.py --analysis a38_pano_analysis.json --out a38_teacher_extraction_plan.json --items a38_teacher_extraction_items.parquet"""
import argparse, json, math, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, pano_tranche_v2 as PT

W, B = CO.WORK, CO.BULK; PRE = B / 'a37_pano' / PT.S_PRE.name; A8 = W / 'acquisition_recipe_a8_pilot_preflight.json'
MEASURE = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026/d1a/teacher/measure/measure.json')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--analysis', required=True); ap.add_argument('--out', required=True); ap.add_argument('--items', required=True); a = ap.parse_args()
    out, ipath = W / a.out, W / a.items
    for p in (out, ipath):
        if p.exists(): raise SystemExit(f'refused: {p} exists')
    an = CO.load_json(W / a.analysis); inp = an['inputs']
    for k in ('view_pairs', 'alignments', 'exposure'):
        if CO.sha(inp[k]['path']) != inp[k]['sha256']: raise SystemExit(f'refused: run output {k} differs from the analysis input pin')
    VP = pd.read_parquet(inp['view_pairs']['path']); A = pd.read_parquet(inp['alignments']['path']); ex = CO.load_json(inp['exposure']['path']); V = pd.read_parquet(PRE / 'views.parquet').set_index('observation_id')
    tr = set(A.unordered[A.outcome == 'aligned_translation']); U = VP[VP.unordered.isin(tr) & (VP.state == 'depth_unavailable')]
    keys = sorted(k for k in set(U.key_a) | set(U.key_b) if not bool(V.teacher_row.get(k, False)))
    I = V.loc[keys, ['capture', 'provider', 'provider_view', 'face', 'fov_deg', 'azimuth_deg', 'layout_state', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256', 'jpeg_sha256', 'item_face_name', 'item_pitch', 'item_roll']].reset_index()
    unlock = {k: sorted(f'{r.unordered}:{r.view_a}-{r.view_b}' for r in U.itertuples(index=False) if k in (r.key_a, r.key_b)) for k in keys}; I['unlocks_view_pairs'] = I.observation_id.map(lambda k: json.dumps(unlock[k])); I['n_view_pairs'] = I.observation_id.map(lambda k: len(unlock[k]))
    if len(I) and (not I.layout_state.isin(['renderer_defined', 'source_template']).all() or not set(I.capture) <= set(ex['captures'])): raise SystemExit('refused: a plan item is not a pooled view inside the registered entry')
    CO.save_parquet(I, ipath)
    unl_all = U[U.key_a.isin(keys) | U.key_b.isin(keys)]; both_missing = U[U.key_a.isin(keys) & U.key_b.isin(keys)]
    caps_tr = set(A.context[A.outcome == 'aligned_translation']) | set(A.target[A.outcome == 'aligned_translation'])
    r8 = CO.load_json(A8)['pilot_teacher']; m = CO.load_json(MEASURE); n = len(I); ips = float(m['images_per_second'])
    plan = dict(schema='a38-teacher-extraction-plan-v1', at=CO.now(), state='PLAN ONLY: not released; no model download, no GPU, no extraction until an exact recipe is reviewed',
                inputs=dict(analysis=dict(path=str(W / a.analysis), sha256=CO.sha(W / a.analysis)), view_pairs=inp['view_pairs'], alignments=inp['alignments'], exposure=inp['exposure'], views=dict(path=str(PRE / 'views.parquet'), sha256=CO.sha(PRE / 'views.parquet'))),
                scope=dict(rule='teacher-less views in a depth_unavailable derived view pair of an aligned_translation pair (passed valid-cheirality inliers, per-crop support and the layout check under the pooled pose)',
                           items=dict(path=str(ipath), sha256=CO.sha(ipath), views=n, captures=int(I.capture.nunique()) if n else 0, by_provider=I.provider.value_counts().astype(int).to_dict() if n else {}),
                           would_reach_depth_check=dict(view_pairs=int(len(unl_all)), pairs=int(unl_all.unordered.nunique()), view_pairs_with_both_views_missing=int(len(both_missing)), statement='an upper bound: after extraction each view pair is still judged by the recorded depth criteria; nothing is established by extraction'),
                           context_not_in_plan=dict(teacherless_views_in_translation_aligned_captures=int(((~V.teacher_row) & V.capture.isin(caps_tr)).sum()), teacherless_views_in_scope=int((~V.teacher_row).sum()))),
                trust_roots=dict(route=r8['teacher']['route'], runtime_python=r8['teacher']['runtime_python'], orchestration_python=r8['teacher']['orchestration_python'], assets_mirror=r8['teacher']['assets_mirror'], assets_json_sha256=r8['teacher']['assets_json_sha256'],
                                 d3_generation=r8['d3_generation'], d3_recipe=r8['d3_recipe'], accepted_binding=r8['accepted_binding'], r4_bundle=CO.load_json(W / 'acquisition_recipe_a37_pano.json')['pano']['bundle'],
                                 pixel_identity='each item pixel_sha256 = the digest the a38 run producer verified before featuring (bound decoder); the extraction must decode in the consumer runtime and refuse any mismatch',
                                 namespace='a new namespace (proposed a38_pano_teacher_v1) with its own binding / teacher_index / manifest, read only through an authenticated reader; never merged into the r4 bundle'),
                route_steps=['bind (CPU): deterministic tar of exactly these crops in fixed order, pixel digests in the consumer runtime, teacher row contract + batches of 8 and the 3 + 5 consistency batches, read back through the accepted reader',
                             'parity (GPU, only when released): encounter_data.teacher.parity unchanged (d3 fixture and thresholds)', 'extract (GPU, only when released): same driver / gate / admission under the namespace binding, a reanalysis exposure entry first, batch consistency, then the namespace trust root',
                             'consume: the depth stage of the pilot view pairs reads the new rows only through the namespace reader; the recorded criteria are unchanged'],
                exposure=dict(kind='reanalysis (no new pixel read): every item capture is inside the registered a38 entry', entry=ex['name'], captures_inside_entry=bool(set(I.capture) <= set(ex['captures'])) if n else True),
                forecast=dict(basis=dict(path=str(MEASURE), sha256=CO.sha(MEASURE), images_per_second=ips, bytes_per_image=m['bytes_per_image'], peak_cuda_bytes=m.get('peak_cuda_bytes'), peak_rss_kib=m.get('peak_rss_kib'), card='RTX 4090 (measured card)'),
                              gpu_seconds=round(n / ips, 1), batches_of_8=int(math.ceil(n / 8)), storage_bytes=int(n * m['bytes_per_image']), ram_gate_gib=40, overhead='model load about 7 s and the RAM gate about 110 s per driver call (a9 pilot)', statement='heuristic forecast, not a cap; caps belong to the reviewed recipe'),
                role='registration-derived depth for the pilot view pairs only; never fit, selection, evaluation, calibration, camera qualification, campaign or cohort support', not_released=['GPU', 'model downloads', 'extraction', 'network'])
    CO.save_json(out, plan); print(out, CO.sha(out)); print(json.dumps(dict(items=n, reach=plan['scope']['would_reach_depth_check'], gpu_s=plan['forecast']['gpu_seconds'])))


if __name__ == '__main__': main()
