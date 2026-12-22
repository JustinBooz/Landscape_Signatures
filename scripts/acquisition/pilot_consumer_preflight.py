#!/usr/bin/env python3
"""Diagnostic consumer preflight of the extracted a6_pilot_v1 store (CPU, read-only). Opens the store ONLY through acquisition.pilot_features.PilotBundle
against the identity taken from the authenticated pilot_extract record, then accounts for every bound row:
  * represented: the bound row is in the store index (observation id), with its status;
  * measured: cells are served for the diagnostic purpose (shape, supported cells, cell digest, checkpoint identity);
  * mask_excluded / any other status: no cells are served (the refusal is recorded);
and records that every non-diagnostic purpose and a read with no purpose refuse, and that a population of another purpose holding pilot rows refuses.
Counts by provider / capture and the a6 QC observations of each row are carried. Nothing is fit, selected or evaluated.

  pilot_consumer_preflight.py --extract-record <out>/pilot_extract/pilot_extract.json --rows <out>/pilot_bind/rows.parquet --out OUT.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
import numpy as np, pandas as pd
from acquisition import common as CO, pilot_features as PF

FORBIDDEN = ('fit', 'selection', 'evaluation', 'calibration', 'qualification', 'validation', 'campaign_support', 'cohort_support', 'training', None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--extract-record', required=True); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    rec = Path(a.extract_record); exp = PF.expected_identity(rec, CO.sha(rec)); B = PF.PilotBundle(rec.parent / 'teacher', exp)
    R = pd.read_parquet(a.rows); per = []
    for r in R.itertuples(index=False):
        e = dict(observation_id=r.observation_id, uid=r.uid, provider=r.provider, capture_key=r.capture_key, provider_view=r.provider_view, qc_observations=json.loads(r.qc_observations), represented=r.observation_id in B.by_obs)
        if e['represented']:
            i = B.row_of(r.observation_id); e.update(store_row=i, status=B.index[i]['status'])
            if e['status'] == 'measured':
                x = B.rows([i], [r.observation_id], purpose=PF.ROLE)[i]; e.update(served=True, cells_shape=list(x['Q'].shape), supported_cells=int(x['S'].sum()), al_sha256=x['al_sha256'], shard=x['shard'], shard_sha256=x['shard_sha256'])
            else:
                try: B.rows([i], [r.observation_id], purpose=PF.ROLE); e.update(served=True, anomaly='a non-measured row served cells')
                except ValueError as ex: e.update(served=False, refusal=str(ex))
        per.append(e)
    P = pd.DataFrame(per); meas = P[P.get('status') == 'measured'] if 'status' in P else P.iloc[:0]
    refusals = {}
    if len(meas):
        i0 = int(meas.store_row.iloc[0])
        for purpose in FORBIDDEN:
            try: B.rows([i0], purpose=purpose); refusals[str(purpose)] = 'SERVED (defect)'
            except PF.DiagnosticOnly: refusals[str(purpose)] = 'refused'
    try: PF.guard_population(list(B.observation_ids), 'fit', B.observation_ids); guard = 'SERVED (defect)'
    except PF.DiagnosticOnly: guard = 'refused'
    out = dict(schema='a9-pilot-consumer-preflight-v1', at=CO.now(), store=str(rec.parent / 'teacher'), expected_identity=exp, manifest_status=B.man['status'], consistency=B.man.get('consistency'),
               counts=dict(bound=len(P), represented=int(P.represented.sum()), measured=int((P.get('status') == 'measured').sum()) if 'status' in P else 0, mask_excluded=int((P.get('status') == 'mask_excluded').sum()) if 'status' in P else 0,
                           other_status=sorted({s for s in P.get('status', pd.Series(dtype=str)).dropna() if s not in ('measured', 'mask_excluded')}), served_measured=int(meas.served.sum()) if len(meas) else 0,
                           by_provider={k: dict(bound=int(len(g)), measured=int((g.get('status') == 'measured').sum())) for k, g in P.groupby('provider')}, by_capture={k: dict(bound=int(len(g)), measured=int((g.get('status') == 'measured').sum())) for k, g in P.groupby('capture_key')}),
               purposes=refusals, population_guard_fit=guard, rows=per,
               statement='diagnostic consumer preflight only; the five pilot captures stay development_render_diagnostic permanently and no feature or count here can qualify them for any experiment')
    p = Path(a.out)
    if p.exists(): sys.exit(f'refused: {p} exists')
    CO.save_json(p, out); print(json.dumps(dict(counts=out['counts'], purposes=refusals, population_guard_fit=guard, manifest_status=out['manifest_status']), default=str))


if __name__ == '__main__': main()
