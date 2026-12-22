#!/usr/bin/env python
"""Exercise the three inference routes of an exported Biel field on CPU: a photograph (the inspector's stored teacher tensors of a known
training image), an in-footprint location and one outside, a measured-vocabulary term and a term outside it. Writes
export/inference_smoke.json. Engineering only: the answers come from a bounded engineering fit and prove the routes run, nothing else."""
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.common import OUT, save_json, now
from biel_field.export import Inference


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', default='bounded_joint'); ap.add_argument('--device', default='cpu'); ap.add_argument('--out', default=str(OUT)); a = ap.parse_args(); torch.set_num_threads(4); OUT_ = Path(a.out)
    ex = OUT_ / 'export' / a.run; t0 = time.time(); inf = Inference(ex / 'field_export.pt', a.device, OUT_ / 'evaluation' / a.run / 'predictions_val.npz'); rec = dict(run=a.run, export=str(ex / 'field_export.pt'), device=a.device, started=now(), bank_rows=int(len(inf.bank['rows'])) if inf.bank else 0)
    fs = sorted(glob.glob('/home/jubooz/landscape_signatures/v2_data/biel_inspector/runs/*/*-tensors.npz'))
    if fs:
        with np.load(fs[0], allow_pickle=False) as z: T = {k: z[k] for k in z.files}
        r = inf.photo(T); rec['photo'] = dict(source=fs[0], status=r['status'], terms=r.get('terms'), neighbours=(r.get('neighbours') or {}).get('status'), top_neighbour=((r.get('neighbours') or {}).get('items') or [None])[0],
                                              location_posterior_max=float(np.max(r['location_likelihood']['posterior_uniform_prior'])) if r['status'] == 'available' else None, note='a previously exposed training image from the inspector engineering runs; not unseen evidence')
    else: rec['photo'] = dict(status='unavailable', reason='no inspector tensors found')
    fp = inf.fp; e, n = fp['center']; r = inf.location(e, n); rec['location_centre'] = dict(status=r['status'], components=[dict(weight=c['weight'], sigma_mean=c['sigma_mean'], terms=[t['term'] for t in c['terms'][:5]]) for c in r['components'][:3]], support=r.get('support'))
    r = inf.location(e + 20000, n); rec['location_outside'] = dict(status=r['status'], reason=r.get('reason'))
    for term in ('tree', 'lake', 'vineyard', 'xqzzy'):
        r = inf.text(term); rec[f'text_{term}'] = dict(status=r['status'], reason=r.get('reason'), top=[(i['row'], round(i['cosine'], 3)) for i in r.get('items', [])[:5]])
    rec['seconds'] = time.time() - t0; rec['claims'] = 'none'; save_json(OUT_ / 'export' / 'inference_smoke.json', rec); print(json.dumps({k: (v if not isinstance(v, dict) else v.get('status')) for k, v in rec.items()}, default=str)[:1500])


if __name__ == '__main__': main()
