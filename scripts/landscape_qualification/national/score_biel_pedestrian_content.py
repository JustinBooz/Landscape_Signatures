"""Score frozen, matched Biel context mixtures with the retained content control."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
from biel_pedestrian_comparison import energy_parts


KEYS = ['target_parent', 'policy', 'scale_m', 'k']


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4 << 20), b''): h.update(b)
    return h.hexdigest()


def run(selection_dir, content_dir, protocol, output):
    start = time.monotonic()
    contract = json.loads(protocol.read_text())
    if contract['status'] != 'frozen_before_features': raise ValueError('protocol not frozen')
    if sha(selection_dir/'receipt.json') != contract['bindings']['selection_receipt_sha256']:
        raise ValueError('selection changed after freeze')
    output.mkdir(parents=True, exist_ok=False)
    index = pd.read_parquet(content_dir/'index.parquet')
    if index.parent_key.duplicated().any(): raise ValueError('content identity duplicated')
    values = np.load(content_dir/'content.npy', mmap_mode='r')
    rounding = np.load(content_dir/'rounding_l2_bounds.npy')
    if values.shape != (len(index), 1024) or values.dtype != np.float64:
        raise ValueError('content contract changed')
    lookup = dict(zip(index.parent_key, range(len(index))))
    support = pd.read_parquet(selection_dir/'support.parquet')
    support = support[support.status.eq('matched_20') & (support.scale_m > 10)]
    if support.duplicated(KEYS).any(): raise ValueError('duplicate support record')
    selected = pd.read_parquet(selection_dir/'selections.parquet')
    selected = selected.merge(support[KEYS], on=KEYS, validate='many_to_one')
    selected['feature_index'] = selected.contributor_parent.map(lookup)
    if selected.feature_index.isna().any(): raise ValueError('selected parent lacks descriptor')
    support_map = {tuple(row[k] for k in KEYS):row for row in support.to_dict('records')}
    rows = []
    draw_rows = []
    for key, frame in selected.groupby(KEYS, sort=True):
        t, policy, scale, k = key
        target_idx = lookup[t]
        y = values[target_idx]
        scores = {}
        bounds = {}
        for (arm, draw), sub in frame.groupby(['arm','draw'], sort=True):
            sub = sub.sort_values('slot')
            ids = sub.feature_index.to_numpy(np.int64)
            if len(ids) != k or len(set(ids)) != k: raise ValueError('mixture not uniform distinct K')
            parts = energy_parts(y, values[ids])
            bound = float(rounding[target_idx] + 2*rounding[ids].mean())
            scores[(arm,draw)] = parts
            bounds[(arm,draw)] = bound
            draw_rows.append(dict(zip(KEYS,key)) | dict(arm=arm, draw=int(draw), **parts,
                                                       storage_rounding_bound=bound))
        if len(scores) != 22 or any(('matched_control',d) not in scores for d in range(20)):
            raise ValueError('incomplete matching run reached scorer')
        n = scores[('network',0)]
        controls = [scores[('matched_control',d)] for d in range(20)]
        result = dict(support_map[key])
        for metric in ('energy_score','target_distance','internal_spread'):
            result['network_'+metric] = n[metric]
            result['control_'+metric] = float(np.mean([c[metric] for c in controls]))
            result['plain_'+metric] = scores[('plain_euclidean',0)][metric]
            result['delta_'+metric] = result['control_'+metric] - result['network_'+metric]
        result['control_control_deltas_json'] = json.dumps(
            [controls[d]['energy_score'] - controls[d+1]['energy_score'] for d in range(0,20,2)])
        result['control_draw_energy_sd'] = float(np.std([c['energy_score'] for c in controls],ddof=1))
        result['delta_storage_rounding_bound'] = float(bounds[('network',0)] +
                                                       np.mean([bounds[('matched_control',d)] for d in range(20)]))
        rows.append(result)
    scores = pd.DataFrame(rows)
    if scores.empty: raise ValueError('no supported score rows')
    scores.to_parquet(output/'scores.parquet',index=False)
    pd.DataFrame(draw_rows).to_parquet(output/'draw_scores.parquet',index=False)
    summaries = []
    blocks = []
    for subgroup in ('all_supported','discordant'):
        panel = scores if subgroup == 'all_supported' else scores[scores.discordant]
        for (policy,scale,k), q in panel.groupby(['policy','scale_m','k'],sort=True):
            rec = dict(subgroup=subgroup,policy=policy,scale_m=int(scale),k=int(k),
                       targets=len(q), campaigns=q.target_campaign.nunique(),
                       delta_mean=float(q.delta_energy_score.mean()), delta_median=float(q.delta_energy_score.median()),
                       target_distance_delta=float(q.delta_target_distance.mean()),
                       internal_spread_delta=float(q.delta_internal_spread.mean()),
                       control_mean=float(q.control_energy_score.mean()),
                       network_mean=float(q.network_energy_score.mean()),
                       raw_relative_gain_percent=float(100*q.delta_energy_score.mean()/q.control_energy_score.mean()),
                       mean_overlap=float(q.mean_control_overlap.mean()),
                       mean_distance_match_error_m=float(q.mean_abs_distance_match_error_m.mean()),
                       mean_rounding_bound=float(q.delta_storage_rounding_bound.mean()),
                       maximum_rounding_bound=float(q.delta_storage_rounding_bound.max()))
            cc = np.array([json.loads(s) for s in q.control_control_deltas_json])
            rec.update(control_control_mean=float(cc.mean()), control_control_sd=float(cc.std()),
                       control_control_p025=float(np.quantile(cc,0.025)),control_control_p975=float(np.quantile(cc,0.975)))
            for width in (500,1000):
                b = q.groupby(f'block_{width}m').agg(delta=('delta_energy_score','mean'),
                       control=('control_energy_score','mean'),targets=('target_parent','size'))
                rec[f'blocks_{width}m']=len(b)
                rec[f'equal_block_delta_{width}m']=float(b.delta.mean())
                rec[f'equal_block_gain_percent_{width}m']=float(100*b.delta.mean()/b.control.mean())
                rec[f'positive_blocks_{width}m']=int((b.delta>0).sum())
                for block,row in b.iterrows():
                    blocks.append(dict(subgroup=subgroup,policy=policy,scale_m=int(scale),k=int(k),
                                       block_width_m=width,block=block,delta=float(row.delta),
                                       control=float(row.control),targets=int(row.targets)))
            summaries.append(rec)
    pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
    pd.DataFrame(blocks).to_csv(output/'blocks.csv',index=False)
    receipt = dict(schema='biel_pedestrian_content_scores/1',completed_utc=datetime.now(timezone.utc).isoformat(),
                   score_rows=len(scores),draw_score_rows=len(draw_rows),summary_rows=len(summaries),
                   protocol_sha256=sha(protocol),selection_receipt_sha256=sha(selection_dir/'receipt.json'),
                   content_receipt_sha256=sha(content_dir/'receipt.json'),code_sha256=sha(Path(__file__)),
                   score_function_sha256=sha(Path(__file__).with_name('biel_pedestrian_comparison.py')),
                   seconds=time.monotonic()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   inference='descriptive development comparison; no independent CI or confirmatory p-values',
                   outputs={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir()})
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('selection_dir','content_dir','protocol','output'):
        ap.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    run(**vars(ap.parse_args()))
