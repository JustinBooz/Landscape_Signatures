"""Finite descriptive Q-beyond-H repeat on the frozen Task2 panorama roster.

Preflight reads metadata and synthetic arrays only. --run is deliberately separate:
the coordinator must explicitly admit selected score-value access after freezing this
source and its preflight receipt. No rematching, tuning on held-out components, or
unselected score decoding is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.hq import FrozenHQTransform, TransformBinding

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
T2 = ROOT / 'task2_panorama_roster_20261229'
OUT = ROOT / 'task4_configuration_repeat_20261229'
SUPPORT = OUT / 'support.json'
TRANSFORM_RECEIPT = ROOT / 'C2/hq_actual_transform_qualification.json'
PROTOCOL = Path('v2/task4_configuration_repeat_protocol_20261229.json')
PROTOCOL_SHA = 'c700523757d1d4f77c8e81d40b1cd87f9982cfb8679cb1ecfc8884c86f6bbebd'
R_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
H, Q = 2048, 64
EPS = np.finfo(np.float64).eps
MAX_INPUT = 512 * 2**20
MAX_OUTPUT = 96 * 2**20
MAX_CPU = 180.0
MAX_WALL = 300.0
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stat_tuple(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def expect_file(record):
    p = Path(record['path'])
    got = stat_tuple(p)
    want = tuple(record[k] for k in ('device', 'inode', 'bytes', 'mtime_ns'))
    if got != want:
        raise ValueError(f'Bound file identity changed: {p}')
    return p


def load_metadata():
    if digest(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError('Frozen protocol changed')
    s = json.loads(SUPPORT.read_text())
    if s['schema'] != 'task4_score_support/1' or s['model'] != MODEL:
        raise ValueError('Support binding mismatch')
    if s['counts']['places'] != 335 or s['counts']['selected_views'] != 2680:
        raise ValueError('Support population mismatch')
    if s['score_values_read'] != 0 or s['forecast_selected_feature_bytes'] != 11_320_320:
        raise ValueError('Support read plan mismatch')
    for rec in s['task2_inputs'].values():
        p = expect_file(rec)
        if digest(p) != rec['sha256']:
            raise ValueError(f'Task2 file hash changed: {p}')
    sm = s['score_manifest']
    if digest(expect_file(sm)) != sm['sha256']:
        raise ValueError('Release manifest hash changed')
    for shard in s['shards'].values():
        expect_file(shard['identity'])
        if shard['identity']['path'] != shard['release_identity']['path'] or not shard['zip_member_stored']:
            raise ValueError('Shard transport binding mismatch')
    roster = [json.loads(x) for x in (T2/'roster.jsonl').read_text().splitlines()]
    contrast = [json.loads(x) for x in (T2/'contrast_graph.jsonl').read_text().splitlines()]
    if len(roster) != 335 or len(contrast) != 135:
        raise ValueError('Roster/contrast count mismatch')
    places = {p['place_id']: p for p in roster}
    if len(places) != 335 or sum(p['paired'] for p in roster) != 270:
        raise ValueError('Place identity mismatch')
    used = Counter(x for c in contrast for x in (c['place_1'], c['place_2']))
    if len(used) != 270 or set(used.values()) != {1}:
        raise ValueError('Contrasts are not disjoint')
    for c in contrast:
        a, b = places[c['place_1']], places[c['place_2']]
        if not (a['paired'] and b['paired'] and a['component_id'] == b['component_id']
                and a['type'] == b['type'] == c['type']):
            raise ValueError('Contrast-to-roster mismatch')
    captures = {p[f'id_{v}'] for p in roster for v in ('A', 'B')}
    selected = s['selected_rows']
    cnt = Counter(x['capture_id'] for x in selected)
    if len(captures) != 670 or set(cnt) != captures or set(cnt.values()) != {4}:
        raise ValueError('Four selected views per frozen endpoint required')
    if len({x['image_uid'] for x in selected}) != 2680:
        raise ValueError('Duplicate selected view')
    components = {p['component_id'] for p in roster if p['paired']}
    if len(components) != 3 or components != {x['held_out_component'] for x in s['folds']}:
        raise ValueError('Held-out component mismatch')
    for f in s['folds']:
        c = f['held_out_component']
        if (sum(p['component_id'] == c and p['paired'] for p in roster) != f['test_places']
                or sum(p['component_id'] != c for p in roster) != f['training_places']):
            raise ValueError('Fold exclusion mismatch')
    tr = json.loads(TRANSFORM_RECEIPT.read_text())
    binding = TransformBinding(**tr['transform_binding'])
    if (binding.model_id != MODEL or binding.h != H or binding.q != Q
            or binding.axes_file_sha256 != s['score_producer']['axes']):
        raise ValueError('HQ transform/score identity mismatch')
    if digest(tr['file_binding']['path']) != binding.axes_file_sha256:
        raise ValueError('Axes file hash changed')
    return s, roster, contrast, binding, tr['file_binding']['path']


def conservative_input_bound(s, axes):
    """Conservative logical count including repeated metadata and axes reads."""
    t2_bytes=sum(Path(v['path']).stat().st_size for v in s['task2_inputs'].values())
    bound=(3*Path(axes).stat().st_size + 3*SUPPORT.stat().st_size +
           3*t2_bytes + 2*Path(s['score_manifest']['path']).stat().st_size +
           s['forecast_selected_feature_bytes'] +
           2*TRANSFORM_RECEIPT.stat().st_size + 2*PROTOCOL.stat().st_size +
           2*Path(__file__).stat().st_size)
    if bound>MAX_INPUT:
        raise RuntimeError(f'Conservative input budget exceeds 512 MiB: {bound}')
    return bound


def prepare_fit(h, q, groups):
    """Exact training-only sequence-indicator projection and thin SVD."""
    if h.ndim != 2 or q.ndim != 2 or h.shape[0] != q.shape[0] or len(groups) != len(h):
        raise ValueError('Fit shape mismatch')
    _, inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    counts = np.bincount(inv)
    if np.any(counts < 1):
        raise ValueError('Empty group')
    hm = np.zeros((len(counts), h.shape[1]), dtype=np.float64)
    qm = np.zeros((len(counts), q.shape[1]), dtype=np.float64)
    np.add.at(hm, inv, h)
    np.add.at(qm, inv, q)
    h0 = h - (hm/counts[:,None])[inv]
    q0 = q - (qm/counts[:,None])[inv]
    scale = float(np.sum(h0*h0)/len(h0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Numerically zero within-sequence H')
    u, singular, vt = np.linalg.svd(h0,full_matrices=False)
    stol = EPS*max(h0.shape)*float(singular[0])
    return {'u':u, 'singular':singular, 'vt':vt, 'utq':u.T@q0,
            'scale':scale, 'singular_cutoff':stol, 'group_count':len(counts),
            'group_sizes':dict(Counter(groups))}


def fit_at_r(prepared, r):
    if r not in R_VALUES:
        raise ValueError('Unregistered ridge penalty')
    alpha = r*prepared['scale']
    singular = prepared['singular']
    keep = singular > prepared['singular_cutoff']
    factor=np.zeros_like(singular)
    factor[keep]=singular[keep]/(singular[keep]**2+alpha)
    B=prepared['vt'].T@(factor[:,None]*prepared['utq'])
    return B, {'r':r,'alpha':alpha,'effective_slope_df':float(np.sum(singular[keep]**2/(singular[keep]**2+alpha))),
               'h_rank':int(np.sum(keep)), 'singular_cutoff':prepared['singular_cutoff'],
               'sequence_groups':prepared['group_count']}


def moment(a,b,p,z,ea,eb,epa,epb):
    ra, rb = a-p, b-z
    era, erb = ea+epa, eb+epb
    dot = lambda x,y:float(np.dot(x,y))
    bound_dot = lambda x,y,ex,ey:float(np.linalg.norm(x)*np.linalg.norm(ey)+
                                       np.linalg.norm(y)*np.linalg.norm(ex)+
                                       np.linalg.norm(ex)*np.linalg.norm(ey))
    sq_bound = lambda x,ex:float(2*np.linalg.norm(x)*np.linalg.norm(ex)+np.dot(ex,ex))
    d = {'raw_C':dot(a,b),'raw_D':(dot(a,a)+dot(b,b))/2,
         'residual_C':dot(ra,rb),'residual_D':(dot(ra,ra)+dot(rb,rb))/2,
         'prediction_C':dot(p,z),'raw_prediction_AB':dot(a,z),
         'prediction_raw_AB':dot(p,b),
         'raw_sq_A':dot(a,a),'raw_sq_B':dot(b,b),
         'residual_sq_A':dot(ra,ra),'residual_sq_B':dot(rb,rb),
         'raw_C_storage_bound':bound_dot(a,b,ea,eb),
         'raw_D_storage_bound':(sq_bound(a,ea)+sq_bound(b,eb))/2,
         'residual_C_storage_bound_conditional_B':bound_dot(ra,rb,era,erb),
         'residual_D_storage_bound_conditional_B':(sq_bound(ra,era)+sq_bound(rb,erb))/2}
    closure = d['raw_C']-d['raw_prediction_AB']-d['prediction_raw_AB']+d['prediction_C']
    if not np.isclose(d['residual_C'],closure,rtol=1e-9,atol=1e-9):
        raise ArithmeticError('C cross-term identity failed')
    for ck,dk in (('raw_C','raw_D'),('residual_C','residual_D')):
        if abs(d[ck])>d[dk]+128*EPS*max(1.0,d[dk]):
            raise ArithmeticError('Contrast Cauchy bound failed')
    return d


def aggregate(rows):
    if not rows:
        return {'contrasts':0,'status':'empty fixed sensitivity subset'}
    keys = [k for k in rows[0] if k not in ('contrast_id','type','component','r','panel_contact','dev_contact')]
    sums={k:float(np.sum([x[k] for x in rows])) for k in keys}
    v = {k:sums[k]/len(rows) for k in keys}
    v['sums']=sums
    v['contrasts'] = len(rows)
    for prefix, numerator, denominator in [('raw_C_over_D','raw_C','raw_D'),
            ('raw_H_C_over_D','raw_H_C','raw_H_D'),
            ('residual_C_over_D','residual_C','residual_D'),
            ('residual_C_over_raw_D','residual_C','raw_D'),
            ('residual_sq_A_over_raw','residual_sq_A','raw_sq_A'),
            ('residual_sq_B_over_raw','residual_sq_B','raw_sq_B')]:
        energy = (v['raw_H_endpoint_energy'] if denominator=='raw_H_D' else
                  v['raw_Q_endpoint_energy'] if denominator in ('raw_D','raw_sq_A','raw_sq_B') else
                  v['residual_endpoint_energy'])
        threshold = 128*EPS*energy
        v[prefix] = v[numerator]/v[denominator] if v[denominator] > threshold else None
    return v


def panel(rows):
    return {'all':aggregate(rows),
            'by_type':{str(k):aggregate([x for x in rows if x['type']==k]) for k in sorted({x['type'] for x in rows})},
            'by_component':{k:aggregate([x for x in rows if x['component']==k]) for k in sorted({x['component'] for x in rows})},
            'leave_one_component_out':{k:aggregate([x for x in rows if x['component']!=k]) for k in sorted({x['component'] for x in rows})},
            'exclude_panel_contact':aggregate([x for x in rows if not x['panel_contact']]),
            'exclude_dev_contact':aggregate([x for x in rows if not x['dev_contact']]),
            'exclude_panel_and_dev_contact':aggregate([x for x in rows if not x['panel_contact'] and not x['dev_contact']])}


def generated_checks():
    rng = np.random.default_rng(20261229)
    h = rng.normal(size=(12, 5)); Btrue = rng.normal(size=(5, 3))
    groups = ['x']*4+['y']*4+['z']*4
    q = h@Btrue + np.array([[-2.0,3.0,1.0]]*4+[[1.0,1.0,-1.0]]*4+[[4.0,-2.0,0.0]]*4)
    prep = prepare_fit(h[:8],q[:8],groups[:8])
    B, info = fit_at_r(prep, 0.1)
    z = np.eye(2)[[0]*4+[1]*4]
    pz = z@np.linalg.pinv(z)
    h0, q0 = (np.eye(8)-pz)@h[:8], (np.eye(8)-pz)@q[:8]
    direct = np.linalg.solve(h0.T@h0+info['alpha']*np.eye(5),h0.T@q0)
    assert np.allclose(B,direct,atol=1e-10)
    # Held-out z endpoints cannot influence a training-only slope.
    q[8:] *= 1e6
    B2,_ = fit_at_r(prepare_fit(h[:8],q[:8],groups[:8]),0.1)
    assert np.array_equal(B,B2)
    a,b,p,zv = [rng.normal(size=3) for _ in range(4)]
    e = np.full(3,1e-5)
    m = moment(a,b,p,zv,e,e,e,e)
    m0 = moment(a,b,np.zeros(3),np.zeros(3),e,e,np.zeros(3),np.zeros(3))
    assert m0['raw_C']==m0['residual_C'] and m['residual_C_storage_bound_conditional_B']>=0
    return {'generated_seed':20261229,'checks':['group partialling versus explicit ridge least squares',
            'held-out response mutation invariance','cross-term identity','B=0 raw closure']}


def read_selected_scores(s):
    """One 4224-byte pread per selected row; no full NPZ or scores member read."""
    fds={}; hashes={}; read_bytes=0
    arr=np.empty((len(s['selected_rows']),H+Q),dtype=np.float16)
    before={k:stat_tuple(v['identity']['path']) for k,v in s['shards'].items()}
    try:
        for i,row in enumerate(s['selected_rows']):
            k=str(row['shard_index']); p=s['shards'][k]['identity']['path']
            if k not in fds: fds[k]=os.open(p,os.O_RDONLY)
            raw=os.pread(fds[k],(H+Q)*2,row['score_byte_offset'])
            if len(raw)!=(H+Q)*2: raise IOError('Short selected score read')
            arr[i]=np.frombuffer(raw,dtype='<f2')
            hashes[row['image_uid']]=hashlib.sha256(raw).hexdigest()
            read_bytes+=len(raw)
    finally:
        for fd in fds.values():os.close(fd)
    after={k:stat_tuple(v['identity']['path']) for k,v in s['shards'].items()}
    if before!=after or read_bytes!=11_320_320 or not np.isfinite(arr).all():
        raise ValueError('Selected score read identity/count/finite check failed')
    return arr,hashes,read_bytes


def run():
    started=time.monotonic(); cpu_start=time.process_time()
    s,roster,contrasts,binding,axes=load_metadata()
    input_bound=conservative_input_bound(s,axes)
    pre=json.loads((OUT/'preflight.json').read_text())
    if pre['source_sha256']!=digest(__file__) or pre['support_sha256']!=digest(SUPPORT):
        raise ValueError('Frozen source/support preflight mismatch')
    if pre['protocol_sha256']!=PROTOCOL_SHA:
        raise ValueError('Frozen protocol preflight mismatch')
    transform=FrozenHQTransform.from_npz(axes,binding,max_batch_rows=4096)
    score,hashes,feature_bytes=read_selected_scores(s)
    recovered=transform.recover(score,binding=binding,storage_kind='view_float16')
    del score
    bycap=defaultdict(list)
    for i,row in enumerate(s['selected_rows']):bycap[row['capture_id']].append(i)
    capids=sorted(bycap)
    coef=np.empty((670,H+Q),np.float64); err=np.empty_like(coef)
    for i,cid in enumerate(capids):
        ii=bycap[cid]
        coef[i]=np.mean(np.concatenate((recovered.h[ii],recovered.q[ii]),axis=1),axis=0,dtype=np.float64)
        err[i]=np.mean(np.concatenate((recovered.storage_error_bound_h[ii],recovered.storage_error_bound_q[ii]),axis=1),axis=0,dtype=np.float64)
    del recovered
    capindex={c:i for i,c in enumerate(capids)}
    endpoint=np.array([[capindex[p['id_A']],capindex[p['id_B']]] for p in roster])
    h=coef[endpoint,:H];q=coef[endpoint,H:];eh=err[endpoint,:H];eq=err[endpoint,H:]
    places={p['place_id']:i for i,p in enumerate(roster)}
    fold_by_component={}
    for f in s['folds']:
        c=f['held_out_component'];idx=[i for i,p in enumerate(roster) if p['component_id']!=c]
        train_h=h[idx].reshape(-1,H);train_q=q[idx].reshape(-1,Q)
        groups=[roster[i][f'sequence_id_{v}'] for i in idx for v in ('A','B')]
        prep=prepare_fit(train_h,train_q,groups)
        fold_by_component[c]={'fit':prep,'places':len(idx),'endpoints':len(groups)}
    rows=[];fit_receipts=[]
    zero=np.zeros(Q)
    for r in R_VALUES:
        B_by_comp={}
        for c,fold in fold_by_component.items():
            B,info=fit_at_r(fold['fit'],r)
            B_by_comp[c]=B
            fit_receipts.append(dict(component=c,training_places=fold['places'],training_endpoints=fold['endpoints'],
                                     **info))
        for c in contrasts:
            i,j=places[c['place_1']],places[c['place_2']]
            comp=roster[i]['component_id'];B=B_by_comp[comp]
            dh=h[i]-h[j];dq=q[i]-q[j]
            deh=eh[i]+eh[j];deq=eq[i]+eq[j]
            p=dh[0]@B; z=dh[1]@B
            epa=deh[0]@np.abs(B);epb=deh[1]@np.abs(B)
            m=moment(dq[0],dq[1],p,z,deq[0],deq[1],epa,epb)
            hm=moment(dh[0],dh[1],np.zeros(H),np.zeros(H),deh[0],deh[1],np.zeros(H),np.zeros(H))
            m['raw_H_C']=hm['raw_C'];m['raw_H_D']=hm['raw_D']
            m['raw_H_C_storage_bound']=hm['raw_C_storage_bound'];m['raw_H_D_storage_bound']=hm['raw_D_storage_bound']
            m['raw_H_endpoint_energy']=float(sum(np.dot(h[k,v],h[k,v]) for k in (i,j) for v in (0,1))/2)
            m['raw_Q_endpoint_energy']=float(sum(np.dot(q[k,v],q[k,v]) for k in (i,j) for v in (0,1))/2)
            m['residual_endpoint_energy']=float(sum(np.dot(q[k,v]-h[k,v]@B,q[k,v]-h[k,v]@B)
                                                     for k in (i,j) for v in (0,1))/2)
            m.update(contrast_id=c['contrast_id'],type=c['type'],component=comp,r=r,
                     panel_contact=any(roster[k][f'panel_{v}'] for k in (i,j) for v in ('A','B')),
                     dev_contact=any(roster[k][f'dev_sample_{v}'] for k in (i,j) for v in ('A','B')))
            rows.append(m)
    summaries={str(r):panel([x for x in rows if x['r']==r]) for r in R_VALUES}
    for r in R_VALUES:
        if len([x for x in rows if x['r']==r])!=135:raise ValueError('Incomplete contrasts')
    capsule=OUT/'endpoint_hq_means_and_storage_bounds.npz'
    np.savez(capsule,capture_id=np.asarray(capids,np.int64),hq_mean=coef,hq_storage_bound=err)
    table=OUT/'contrast_metrics.csv'
    with table.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if digest(PROTOCOL)!=PROTOCOL_SHA:
        raise ValueError('Frozen protocol changed during execution')
    result={'schema':'task4_configuration_repeat/1','status':'descriptive_observed_repeat_only',
            'source_sha256':digest(__file__),'support_sha256':digest(SUPPORT),'preflight_sha256':digest(OUT/'preflight.json'),
            'protocol_sha256':PROTOCOL_SHA,
            'model':binding.model_id,'score_producer':s['score_producer'],'transform_binding':binding.__dict__,
            'population':{'places':335,'endpoints':670,'selected_views':2680,'contrasts':135,'components':3,
                          'exclusion':'all roster places and both visits in each held-out component'},
            'fit':'FP64 full inverse; 2048 H and 64 Q; training-only exact sequence-string group mean projection; ridge r times trace(H0 H0.T)/n endpoints; held-out contrast slopes only',
            'interpretation_limit':'No unseen-sequence absolute endpoint prediction, no model-generalization claim, no fitted-coefficient perturbation bound; storage bounds cover final FP16 score storage only.',
            'fit_receipts':fit_receipts,'summaries':summaries,
            'artifacts':{'capsule':str(capsule),'contrast_table':str(table)},
            'selected_score_byte_hashes':hashes,
            'resources':{'selected_feature_bytes_read':feature_bytes,
                         'conservative_logical_input_upper_bytes':input_bound,
                         'logical_input_accounting':'conservative upper bound, not exact metering; excludes filesystem stat metadata I/O',
                         'wall_seconds':time.monotonic()-started,
                         'cpu_seconds':time.process_time()-cpu_start,
                         'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    target=OUT/'result.json';target.write_text(json.dumps(result,indent=2)+'\n')
    out_bytes=sum(p.stat().st_size for p in (capsule,table,target))
    result['resources']['output_bytes']=out_bytes
    target.write_text(json.dumps(result,indent=2)+'\n')
    if out_bytes>MAX_OUTPUT or result['resources']['cpu_seconds']>MAX_CPU or result['resources']['wall_seconds']>MAX_WALL or result['resources']['peak_rss_bytes']>2*2**30:
        raise RuntimeError('Resource cap exceeded; retain artifacts with explicit breach')
    print(json.dumps({'result':str(target),'resources':result['resources'],
                      'raw_Q_C_over_D':summaries['0.01']['all']['raw_C_over_D'],
                      'residual_C_over_D_by_r':{k:v['all']['residual_C_over_D'] for k,v in summaries.items()}}))


def preflight():
    started=time.monotonic();cpu=time.process_time()
    s,roster,contrast,binding,axes=load_metadata()
    input_bound=conservative_input_bound(s,axes)
    checks=generated_checks()
    receipt={'schema':'task4_configuration_preflight/1','score_values_read':0,
             'source_sha256':digest(__file__),'support_sha256':digest(SUPPORT),
             'protocol_sha256':PROTOCOL_SHA,
             'roster_places':len(roster),'contrasts':len(contrast),'folds':s['folds'],
             'transform_binding':binding.__dict__,'axes_path':axes,
             'generated_checks':checks,'resources':{'wall_seconds':time.monotonic()-started,
                 'conservative_logical_input_upper_bytes':input_bound,
                 'cpu_seconds':time.process_time()-cpu,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    (OUT/'preflight.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':
    ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true');mode.add_argument('--run',action='store_true')
    args=ap.parse_args()
    preflight() if args.preflight else run()
