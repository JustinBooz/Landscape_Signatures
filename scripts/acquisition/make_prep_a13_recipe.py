#!/usr/bin/env python3
"""Write the a13 prep recipe (CPU preparation only): accepted input records (a1 settings plan, a3 provider screen, a12 executed native_te), the m6
consumer files, the images ledger and native sidecar index, the producer-source pins (first commit + current working file), the producer run-record
directories, the CURRENT exposure-history state (8 events after T1) and the registered planning rules.

  make_prep_a13_recipe.py --out acquisition_recipe_a13_prep.json"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK; REPO = CO.SOURCE_ROOT
GEN = dict(a1=(W / 'generations/a1', '3909eb8469dd730febc82817651bc2c40a9413f8720c1964222c20bff6d02f8d'), a3=(W / 'generations/a3', '027050dda8fdf142d7dba1fe5fdf6dd67c32395664e82d20e588a14d86c85ce3'), a12=(W / 'generations/a12', 'e2f483a447aa176fa8ef7cf9ae7c8cf7875800de92ce69907f2f950dac8cbd5d'))
D3 = (REPO / 'v2_data/predictive_landscape_data_20261026/generations/d3', '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')
PRODUCER = 'scripts/archive_ingestion/reproject_fix.py'; COMMIT = '69c5080'


def pin(gen, stage, rec, rel):
    g, h = GEN[gen]; man = CO.load_json(g / 'source_manifest.json')['files']
    if man.get(rel) != CO.sha(rec): sys.exit(f'refused: {rec} is not the record frozen in {gen} ({rel})')
    return dict(generation=str(g), manifest_sha256=h, frozen_record=rel, record=str(rec), stage=stage)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    h = CO.load_json(W / 'acquisition_recipe_a11_native_te.json')['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    blob = subprocess.run(['git', '-C', str(REPO), 'show', f'{COMMIT}:{PRODUCER}'], capture_output=True, check=True).stdout
    cdate = subprocess.run(['git', '-C', str(REPO), 'show', '-s', '--format=%ad', '--date=iso', COMMIT], capture_output=True, text=True, check=True).stdout.strip()
    ex = CO.load_json(W / 'a12_t1_execution_record.json'); t1 = ex['results']['estimator_ok']; nv = {'back': 600, 'front': 590}
    spv = round(27.0 / 1190, 4); fbpv = int(round(ex['resources']['storage']['feature_store_bytes'] / 1190))
    r = dict(schema='a13-prep-recipe-v1', revision='a13', written=CO.now(), review=dict(path=str(W / 'reviews/a12/review.md'), sha256=CO.sha(W / 'reviews/a12/review.md')),
             m6=dict(consume=dict(captures='outputs/consumer_bridge/manifest/captures.parquet', views='outputs/consumer_bridge/manifest/views.parquet', records='outputs/source_integration/record_evidence.parquet', ordered_pairs='outputs/consumer_bridge/manifest/ordered_pairs.parquet', protocols='outputs/consumer_bridge/manifest/protocols.json')),
             d3=dict(generation=str(D3[0]), source_manifest_sha256=D3[1], recipe='config/data_recipe_d3.json'), exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st),
             prep=dict(inputs=dict(settings_plan=pin('a1', 'settings_plan', B / 'a1/settings_plan/settings_plan.json', 'outputs/settings_plan/settings_plan.json'), provider_screen=pin('a3', 'provider_screen', B / 'a3/provider_screen/provider_screen.json', 'outputs/provider_screen/provider_screen.json'),
                                   native_te=pin('a12', 'native_te', B / 'a11_native_te/native_te/native_te.json', 'outputs/native_te/native_te.json')),
                       files=dict(images_ledger=CO.load_json(W / 'acquisition_recipe_a1_panel.json')['files']['images_ledger'], native_sidecar_index=dict(path=str(CO.M6 / 'config/source_integration_native_sidecar_index_m5.parquet'), sha256=CO.sha(CO.M6 / 'config/source_integration_native_sidecar_index_m5.parquet'))),
                       producer_source=dict(repository=str(REPO), path=PRODUCER, commit=COMMIT, commit_date=cdate, committed_sha256=hashlib.sha256(blob).hexdigest(), working_sha256=CO.sha(REPO / PRODUCER), working_mtime=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime((REPO / PRODUCER).stat().st_mtime))),
                       run_records=dict(native_status=str(REPO / 'v2_data/corrected_crops/apple/status'), acquisition_status='/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/apple/status'),
                       level_limit_deg=3.0, exposure_link_radius_m=15.0,
                       t1b=dict(seed=20261028, block_m=250.0, pair_min_m=2.0, pair_max_m=15.0, pass_probability=0.95, max_captures=3000, ta_yield=dict(back=round(14 / 74, 4), front=round(15 / 74, 4)), te_yield={k: round(t1[k] / nv[k], 4) for k in ('back', 'front')},
                                seconds_per_view=spv, feature_bytes_per_view=fbpv, basis='TA yield: a1 admitted same-face matches per attempt (back 14 / 74, front 15 / 74); TE yield: a12 T1 estimator-ok per view'),
                       p3=dict(seed=20261028, max_unordered_pairs=150, seconds_per_view=spv, feature_bytes_per_view=fbpv),
                       p4=dict(seed=20261028, group_link_m=15.0, pair_min_m=2.0, pair_max_m=15.0, max_attempts=2, max_bytes_per_attempt=4194304, authorization_remaining_attempts=346, max_cohort_captures=100),
                       statement='CPU preparation from existing records only (Codex a12 review): no pixel, no network, no GPU / teacher, no exposure, no promotion'))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
