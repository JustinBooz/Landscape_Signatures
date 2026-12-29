"""Frozen single-model arrangement ablation on Task4's 2,680 selected views.

For each observed usable mask, average the frozen visual score over *all* within-view
permutations of the observed unit token vectors. This is an exact linear expectation,
not a Monte Carlo approximation or an image intervention. The source score must first
replay against every stored FP16 view score; no permutation result is computed before
that gate passes. The frozen model, axes, mask, token multiset, and ridge are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national import task4_configuration_repeat as T4

ROOT = Path('/home/jubooz/landscape_signatures')
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
OUT = T4.ROOT / 'comprehensive_arrangement_20261229'
FINAL = RELEASE / 'production/final.json'
MAX_CPU = 600.0
MAX_WALL = 900.0
MAX_LOGICAL_READ = 4 * 2**30
MAX_RSS = 4 * 2**30
MAX_OUTPUT = 128 * 2**20
MAX_GPU = 8 * 2**30


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_paths():
    final = json.loads(FINAL.read_text())
    item = final['models'][T4.MODEL]
    transform = json.loads(T4.TRANSFORM_RECEIPT.read_text())
    return Path(item['axes']['visual_state']), Path(transform['file_binding']['path'])


def generated_check():
    """Enumerate every assignment in a tiny nonsymmetric fixed-footprint fixture."""
    import itertools
    rng = np.random.default_rng(20261229)
    H, Q, D = 3, 2, 5
    cells = np.array([0, 2, 3])
    x = rng.normal(size=(3, D))
    W = rng.normal(size=(D, H))
    B = rng.normal(size=(4, H, Q))
    mu = rng.normal(size=(4, D))
    A = [np.column_stack((np.eye(H), B[c])) for c in cells]
    M = sum(a.T @ a for a in A)/3 + np.diag([0.2]*H + [0.7]*Q)
    def solve(vectors):
        rhs = sum(a.T @ ((vectors[j]-mu[cells[j]]) @ W) for j, a in enumerate(A))/3
        return np.linalg.solve(M, rhs)
    exact = np.mean([solve(x[list(p)]) for p in itertools.permutations(range(3))], axis=0)
    broadcast = solve(np.repeat(x.mean(0)[None], 3, axis=0))
    if not np.allclose(exact, broadcast, atol=2e-14, rtol=2e-14):
        raise ArithmeticError('Generated permutation expectation failed')
    # Holding mu_c at each location is essential: the fixture has distinct means.
    return {'seed': 20261229, 'assignments': 6,
            'max_abs_error': float(np.max(np.abs(exact-broadcast)))}


def preflight():
    started = time.monotonic()
    s, roster, contrasts, binding, axes = T4.load_metadata()
    state, projected_axes = source_paths()
    if projected_axes.resolve() != Path(axes).resolve():
        raise ValueError('Frozen axes differ from Task4 transform')
    if not state.is_file() or state.stat().st_size > 800 * 2**20:
        raise ValueError('Frozen visual checkpoint absent or beyond admitted read size')
    if sha(ROOT/'graph_pipeline/explanatory_axes/multilevel/score.py') != s['score_producer']['score_code']:
        raise ValueError('Frozen score implementation changed')
    # Conservative planned logical reads: checkpoint once, axes once, sparse values
    # and score bytes once, and metadata/hash reads. Flat sparse bytes are metered by
    # the reader during the admitted run; 3 GiB is reserved here before access.
    fixed = (state.stat().st_size + projected_axes.stat().st_size +
             T4.SUPPORT.stat().st_size + s['forecast_selected_feature_bytes'] +
             Path(s['score_manifest']['path']).stat().st_size + FINAL.stat().st_size)
    if fixed + 3 * 2**30 > MAX_LOGICAL_READ:
        raise RuntimeError('Fixed reads plus reserved sparse allowance exceed 4 GiB')
    receipt = {'schema': 'task4_arrangement_preflight/1', 'status': 'awaiting_coordinator_admission',
               'source_sha256': sha(__file__), 'support_sha256': sha(T4.SUPPORT),
               'model': T4.MODEL, 'selected_views': len(s['selected_rows']),
               'contrasts': len(contrasts), 'places': len(roster),
               'state': {'path': str(state), 'bytes': state.stat().st_size,
                         'mtime_ns': state.stat().st_mtime_ns,
                         'device': state.stat().st_dev, 'inode': state.stat().st_ino},
               'axes': {'path': str(projected_axes), 'sha256': binding.axes_file_sha256},
               'generated_check': generated_check(),
               'resource_admission': {'cpu_seconds': MAX_CPU, 'wall_seconds': MAX_WALL,
                    'logical_read_bytes': MAX_LOGICAL_READ, 'rss_bytes': MAX_RSS,
                    'output_bytes': MAX_OUTPUT, 'gpu_device': 'cuda:0',
                    'gpu_memory_limit_bytes': MAX_GPU,
                    'gpu_memory_forecast_bytes': 6*2**30,
                    'fixed_read_bytes': fixed,
                    'sparse_read_reservation_bytes': 3*2**30},
               'elapsed_seconds': time.monotonic()-started}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'preflight.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))


def load_frozen_visual(state_path, axes_path):
    """Use the release's bound visual component, excluding its 14.5 GB geo head."""
    sys.path.insert(0, str(ROOT/'graph_pipeline'))
    import torch
    from explanatory_axes.multilevel import model as M
    total_gpu=torch.cuda.get_device_properties(0).total_memory
    if total_gpu < 12*2**30:
        raise RuntimeError('CUDA device 0 has less than the admitted memory class')
    free_gpu,_=torch.cuda.mem_get_info(0)
    if free_gpu<10*2**30:
        raise RuntimeError('CUDA device 0 has less than 10 GiB free before source replay')
    torch.cuda.set_per_process_memory_fraction(min(1.0,MAX_GPU/total_gpu),device=0)
    torch.cuda.reset_peak_memory_stats(0)
    # The source score is visual-only. Its candidate two-component checkpoint
    # adds geographic heads, which view_solve never reads. The exact score replay
    # below is the independent operational identity gate for this substitution.
    state, _, _ = M.load_checkpoint(state_path, device='cuda:0')
    with np.load(axes_path) as z:
        V = torch.as_tensor(z['scene_V'], dtype=torch.float64, device='cuda:0')
        mean = torch.as_tensor(z['scene_mean'], dtype=torch.float64, device='cuda:0')
    return M, torch, state, V, mean


def selected_batch_source(s, fixed_read_bytes):
    import pandas as pd
    from explanatory_axes.multilevel import archive
    rows = sorted(s['selected_rows'], key=lambda x:x['global_index'])
    df = pd.DataFrame({'global_index':[r['global_index'] for r in rows],
                       'capture_id':[r['capture_id'] for r in rows],
                       'usable_bits':np.asarray([r['usable_bits'] for r in rows],np.uint64),
                       'n_usable':[r['n_usable'] for r in rows]})
    flat = archive.open_flat()
    vw=archive._views(df,np.ones(len(rows)))
    def bounded_batches():
        for v0 in range(0,len(rows),32):
            v1=min(v0+32,len(rows))
            rr=vw.rows[v0:v1]
            estimate=16*len(rr)
            for a,b in flat._spans(rr):
                first,last=int(rr[a]),int(rr[b-1])
                t0,t1=64*first,64*(last+1)
                lo,hi=int(flat.indptr[t0]),int(flat.indptr[t1])
                estimate+=8*(t1-t0+1)+4*(t1-t0)+4*(hi-lo)+16
            if fixed_read_bytes+flat.stats['bytes']+estimate>MAX_LOGICAL_READ:
                raise RuntimeError('Sparse read forecast exceeds admitted logical input before feature access')
            yield archive._batch(vw,v0,v1,flat.read_rows(rr,vw.bits[v0:v1]))
    return rows, flat, bounded_batches()


def score_reference(s, sorted_rows):
    """Exact selected bytes, using Task4's bounded one-row pread contract."""
    all_scores, _, nbytes = T4.read_selected_scores(s)
    positions = {r['image_uid']:i for i,r in enumerate(s['selected_rows'])}
    return all_scores[[positions[r['image_uid']] for r in sorted_rows]].astype(np.float64), nbytes


def _mask_from_bits(torch, bits):
    shifts = torch.arange(64, device=bits.device, dtype=torch.int64)
    return ((bits[:,None] >> shifts[None,:]) & 1).to(torch.float64)


def _score_from_parts(torch, state, tabs, mn, d, ybar, q, V, mean):
    Bq = (mn[:,:,None] * q[:,None,:]).reshape(len(q), 64*state.Q) @ tabs['Bcat'].T
    a = (ybar - Bq)/d[:,None]
    theta = torch.cat((a,q),1)
    return theta, (theta-mean) @ V


def raw_contrasts(roster, contrasts, rows, original, permuted):
    """Task4's disjoint 135 A/B repeat contrasts on capture-mean H/Q vectors."""
    cap = defaultdict(list)
    for i, row in enumerate(rows): cap[row['capture_id']].append(i)
    ids = sorted(cap)
    orig = {c:np.mean(original[ii],axis=0,dtype=np.float64) for c,ii in cap.items()}
    null = {c:np.mean(permuted[ii],axis=0,dtype=np.float64) for c,ii in cap.items()}
    place = {p['place_id']:p for p in roster}
    out=[]
    for c in contrasts:
        p1,p2=place[c['place_1']],place[c['place_2']]
        rec={'contrast_id':c['contrast_id'],'type':c['type'],'component':p1['component_id']}
        for label, dictionary in [('original',orig),('permutation_mean',null)]:
            for arm, sl in [('H',slice(0,2048)),('Q',slice(2048,None))]:
                a=dictionary[p1['id_A']][sl]-dictionary[p2['id_A']][sl]
                b=dictionary[p1['id_B']][sl]-dictionary[p2['id_B']][sl]
                rec[f'{label}_{arm}_C']=float(np.dot(a,b))
                rec[f'{label}_{arm}_D']=float((np.dot(a,a)+np.dot(b,b))/2)
        for arm, sl in [('H',slice(0,2048)),('Q',slice(2048,None))]:
            a=(orig[p1['id_A']]-null[p1['id_A']]-orig[p2['id_A']]+null[p2['id_A']])[sl]
            b=(orig[p1['id_B']]-null[p1['id_B']]-orig[p2['id_B']]+null[p2['id_B']])[sl]
            rec[f'order_{arm}_C']=float(np.dot(a,b))
            rec[f'order_{arm}_D']=float((np.dot(a,a)+np.dot(b,b))/2)
            pa=(null[p1['id_A']]-null[p2['id_A']])[sl]
            pb=(null[p1['id_B']]-null[p2['id_B']])[sl]
            rec[f'cross_{arm}_permA_orderB']=float(np.dot(pa,b))
            rec[f'cross_{arm}_orderA_permB']=float(np.dot(a,pb))
            rec[f'cross_{arm}_same_endpoint_D']=float(np.dot(pa,a)+np.dot(pb,b))
            C=(rec[f'permutation_mean_{arm}_C']+rec[f'order_{arm}_C']+
               rec[f'cross_{arm}_permA_orderB']+rec[f'cross_{arm}_orderA_permB'])
            D=(rec[f'permutation_mean_{arm}_D']+rec[f'order_{arm}_D']+
               rec[f'cross_{arm}_same_endpoint_D'])
            if not np.isclose(C,rec[f'original_{arm}_C'],rtol=1e-10,atol=1e-10):
                raise ArithmeticError('Contrast C cross-term closure failed')
            if not np.isclose(D,rec[f'original_{arm}_D'],rtol=1e-10,atol=1e-10):
                raise ArithmeticError('Contrast D cross-term closure failed')
        out.append(rec)
    return out


def run():
    start=time.monotonic(); cpu=time.process_time()
    pre=json.loads((OUT/'preflight.json').read_text())
    if pre['source_sha256']!=sha(__file__) or pre['support_sha256']!=sha(T4.SUPPORT):
        raise ValueError('Preflight source/support changed')
    s,roster,contrasts,binding,axes=T4.load_metadata()
    state_path,axes_path=source_paths()
    st=state_path.stat()
    if (st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino)!=(pre['state']['bytes'],
            pre['state']['mtime_ns'],pre['state']['device'],pre['state']['inode']):
        raise ValueError('Visual checkpoint changed')
    M,torch,state,V,mean=load_frozen_visual(state_path,axes_path)
    sorted_rows,flat,batches=selected_batch_source(s,pre['resource_admission']['fixed_read_bytes'])
    stored,score_bytes=score_reference(s,sorted_rows)
    original=np.empty((len(sorted_rows),2112),np.float64)
    # Reuse the scorer's frozen matrices. CUDA memory avoids an excessive host RSS.
    tabs=M._tables(state,M.GEMM)
    cache=[];cursor=0;worst_ratio=0.0
    with torch.no_grad():
        for batch in batches:
            tb=M.as_torch(batch,'cuda:0')
            sh=M.shrink_of('kappa',tb)
            r=M._solve_views(tb,state,sh,None,tabs,M.GEMM,need_a=True)
            theta=torch.cat((r['a'],r['q']),1)
            z=(theta-mean)@V
            value=z.cpu().numpy();end=cursor+len(value)
            original[cursor:end]=theta.cpu().numpy()
            got=stored[cursor:end]
            # Both directions handle float16 bin edges, including powers of two.
            step=np.maximum(np.nextafter(got.astype(np.float16),np.float16(np.inf)).astype(np.float64)-got,
                            got-np.nextafter(got.astype(np.float16),np.float16(-np.inf)).astype(np.float64))
            ratio=np.max(np.abs(value-got)/np.maximum(step/2,1e-7))
            worst_ratio=max(worst_ratio,float(ratio))
            cache.append({'start':cursor,'end':end,'ybar':r['ybar'].cpu(),
                          'Sm':r['Sm'].cpu(),'q':r['q'].cpu(),
                          'bits':tb.bits.cpu(),'n':tb.n_cells.cpu(),'d':r['d'].cpu()})
            cursor=end
            if time.process_time()-cpu>MAX_CPU or time.monotonic()-start>MAX_WALL:
                raise RuntimeError('Original replay exceeded admitted compute budget')
    if cursor!=len(sorted_rows) or worst_ratio>1.1:
        raise ValueError(f'Original forward identity failed: rows={cursor}, max half-ULP ratio={worst_ratio}')
    # Only after all 2,680 independent original scores pass do we compute the
    # analytical permutation expectation. No code values are read a second time.
    permutation=np.empty_like(original)
    with torch.no_grad():
        for c in cache:
            mn=_mask_from_bits(torch,c['bits'].to('cuda:0'))/c['n'].to('cuda:0')[:,None]
            ybar=c['ybar'].to('cuda:0'); d=c['d'].to('cuda:0')
            xbarW=ybar+mn@tabs['nu']
            xb=(xbarW@tabs['Bcat']).reshape(len(ybar),64,state.Q)
            hq=(mn[:,:,None]*xb).sum(1)-mn@tabs['bnu']
            Pg=(ybar@tabs['Bcat']).reshape(len(ybar),64,state.Q)
            rhs=hq-(mn[:,:,None]*Pg).sum(1)/d[:,None]
            Sm=c['Sm'].to('cuda:0')
            q=torch.linalg.solve(Sm,rhs[...,None])[...,0]
            theta,_=_score_from_parts(torch,state,tabs,mn,d,ybar,q,V,mean)
            permutation[c['start']:c['end']]=theta.cpu().numpy()
            if time.process_time()-cpu>MAX_CPU or time.monotonic()-start>MAX_WALL:
                raise RuntimeError('Permutation expectation exceeded admitted compute budget')
    order=original-permutation
    table=raw_contrasts(roster,contrasts,sorted_rows,original,permutation)
    out_csv=OUT/'contrast_metrics.csv'
    with out_csv.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    capsule=OUT/'view_hq.npz'
    np.savez(capsule,image_uid=np.array([r['image_uid'] for r in sorted_rows]),
             original_hq=original,permutation_mean_hq=permutation)
    def summarize(label,arm):
        C=sum(r[f'{label}_{arm}_C'] for r in table)
        D=sum(r[f'{label}_{arm}_D'] for r in table)
        return {'C':C,'D':D,'C_over_D':C/D if D>0 else None}
    summary={label:{arm:summarize(label,arm) for arm in ('H','Q')}
             for label in ('original','permutation_mean','order')}
    read_count=(pre['resource_admission']['fixed_read_bytes'] + flat.stats['bytes']
                if isinstance(flat.stats,dict) else pre['resource_admission']['fixed_read_bytes'])
    result={'schema':'task4_arrangement_ablation/1','status':'descriptive_frozen_single_model',
            'source_sha256':sha(__file__),'support_sha256':sha(T4.SUPPORT),
            'preflight_sha256':sha(OUT/'preflight.json'),'model':T4.MODEL,
            'population':{'selected_views':len(sorted_rows),'capture_endpoints':670,'contrasts':135},
            'original_replay':{'max_half_ulp_ratio':worst_ratio,'selected_score_bytes':score_bytes},
            'original_replay_tolerance':'absolute error <= 1.1 times half the larger adjacent FP16 spacing at each stored score, floor 1e-7 for zero; fixed before original replay',
            'estimand':'exact expectation over all within-view assignments of retained unit token vectors to fixed usable cells; order=original minus expectation',
            'interpretation_limit':'Existing unit codes may themselves encode spatial structure; this is an off-distribution fixed-footprint control, not a physical object-only intervention or independent scene-content measurement.',
            'summary':summary,'artifacts':{'view_hq':str(capsule),'contrasts':str(out_csv)},
            'resources':{'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,
                         'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(0),
                         'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(0),
                         'logical_read_upper_bytes':read_count}}
    target=OUT/'result.json';target.write_text(json.dumps(result,indent=2)+'\n')
    result['resources']['output_bytes']=sum(p.stat().st_size for p in (target,capsule,out_csv))
    target.write_text(json.dumps(result,indent=2)+'\n')
    if (result['resources']['cpu_seconds']>MAX_CPU or result['resources']['wall_seconds']>MAX_WALL
        or result['resources']['peak_rss_bytes']>MAX_RSS or read_count>MAX_LOGICAL_READ
        or result['resources']['peak_cuda_allocated_bytes']>MAX_GPU
        or result['resources']['peak_cuda_reserved_bytes']>MAX_GPU
        or result['resources']['output_bytes']>MAX_OUTPUT):
        raise RuntimeError('Resource cap breached; outputs retain explicit measured accounting')
    print(json.dumps({'result':str(target),'summary':summary,'resources':result['resources']}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--run',action='store_true')
    args=p.parse_args()
    preflight() if args.preflight else run()
