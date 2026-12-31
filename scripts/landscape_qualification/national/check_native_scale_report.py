#!/usr/bin/env python3
"""Independent native report trace oracle; run only after all full receipts/report.

Uses sparse weighted cell sums and group diagonal moments. Does not import the
producer/report arithmetic modules or open source embedding banks. Each moment
coordinate is read once per variant in sequential 256-coordinate tiles.
"""
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

E = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_remaining_families_20261231')
W = Path('/media/jubooz/DISK_1/landscape_native_scale_work_20261231')
VARIANTS = ('7b_v2', 'aim_v2', 'vjepa2_v2')
SCALES = (500, 1000, 2000, 5000)
MAX_LOGICAL = 25 * 1024**3
MAX_RSS = 16 * 1024**3
MAX_OUTPUT = 20 * 1024**2


def assert_close(actual, expected, label, residuals):
    a = float(actual)
    b = float(expected)
    err = abs(a-b)
    residuals[label] = {'absolute':err, 'relative':err/max(abs(b), 1e-15)}
    if not np.isclose(a,b,atol=2e-6,rtol=2e-7):
        raise AssertionError(f'{label}: oracle {a}, report {b}, residual {err}')


def decode(key):
    flag = key % 2
    old = key // 2
    block = old % 100_000_000
    t = old // 100_000_000
    source = t % 8
    t = t // 8
    col = t % 702
    row = t // 702
    if (np.any(row<0) or np.any(row>=456) or np.any(col<0) or np.any(col>=702)
            or np.any(source<0) or np.any(source>=8)):
        raise AssertionError('Decoded group metadata out of bounds')
    return row,col,source,block,flag


def build_scenarios(row,col,source,block,flag,n,report):
    base = row*702+col
    total_by_cell = np.bincount(base,weights=n,minlength=456*702)
    google = np.bincount(base[source==0],weights=n[source==0],minlength=456*702)
    apple = np.bincount(base[source==3],weights=n[source==3],minlength=456*702)
    common = (google>=2)&(apple>=2)
    common_weight = np.zeros(len(n),np.float64)
    g = (source==0)&common[base]
    a = (source==3)&common[base]
    common_weight[g] = (google[base[g]]+apple[base[g]])/(2*google[base[g]])
    common_weight[a] = (google[base[a]]+apple[base[a]])/(2*apple[base[a]])
    weights = {
        'primary':np.ones(len(n),np.float64),
        'google':(source==0).astype(np.float64),
        'common_google_apple':common_weight,
        'equal_base_cell_mass':1/total_by_cell[base],
        'single_view':(flag==1).astype(np.float64),
    }
    ids = sorted(set(int(x) for x in block),key=lambda x:repr(x))
    boot = report['primary_bootstrap']
    if [repr(x) for x in ids] != boot['block_ids']:
        raise AssertionError('Block ordering differs from reported bootstrap')
    draws = np.random.default_rng(20261231).multinomial(len(ids),
               np.full(len(ids),1/len(ids)),size=199)
    digest=hashlib.sha256(np.asarray(draws,dtype=np.int16).tobytes()).hexdigest()
    if digest != boot['draw_counts_sha256_int16_row_major']:
        raise AssertionError('Block draw-count digest differs')
    lookup = {v:i for i,v in enumerate(ids)}
    weights['block_draw_0']=draws[0,np.fromiter((lookup[int(b)] for b in block),np.int64,len(block))].astype(np.float64)
    support={'source_google_captures':int(n[source==0].sum()),
             'common_selected_captures':int(n[g|a].sum()),
             'common_base_cells':int(common.sum()),
             'single_view_captures':int(n[flag==1].sum()),
             'equal_base_cells':int(np.count_nonzero(total_by_cell)),
             'block_count':len(ids), 'block_draw_0_digest':digest}
    return weights,support


def prepare_partitions(row,col,n,weights):
    partitions={}
    N=len(n)
    for name,w in weights.items():
        selected=np.flatnonzero(w>0)
        nw=n[selected]*w[selected]
        for scale in SCALES:
            f=scale//500
            encoded=(row[selected]//f)*702 + col[selected]//f
            cells, inv=np.unique(encoded,return_inverse=True)
            A=csr_matrix((nw,(inv,selected)),shape=(len(cells),N),dtype=np.float64)
            mass=np.asarray(A.sum(axis=1)).reshape(-1)
            if not np.all(mass>0):
                raise AssertionError('Empty occupied weighted cell')
            partitions[name,scale]=(A,mass)
    return partitions


def measure_variant(variant, report):
    t0=time.monotonic()
    work=W/variant
    complete=json.loads((E/'native_run'/variant/'complete.json').read_text())
    if not complete.get('complete') or complete['captures']!=2_829_796:
        raise AssertionError(f'{variant}: incomplete full producer receipt')
    with np.load(work/'groups.npz',allow_pickle=False) as z:
        key=z['key']; expected=z['expected_n']
    n=np.load(work/'n.npy',mmap_mode='r')
    mean=np.load(work/'mean.npy',mmap_mode='r')
    m2=np.load(work/'m2.npy',mmap_mode='r')
    if not (np.array_equal(n,expected) and int(n.sum())==2_829_796 and
            mean.shape==m2.shape and mean.shape[0]==len(n)):
        raise AssertionError('Group moments/counts differ from complete receipt')
    logical=sum((work/p).stat().st_size for p in ('groups.npz','n.npy','mean.npy','m2.npy'))
    row,col,source,block,flag=decode(key)
    weights,support=build_scenarios(row,col,source,block,flag,n,report)
    parts=prepare_partitions(row,col,n,weights)
    results={(name,scale):{'within':np.zeros(mean.shape[1]),'between':np.zeros(mean.shape[1])}
             for name in weights for scale in SCALES}
    for lo in range(0,mean.shape[1],256):
        hi=min(lo+256,mean.shape[1])
        x=np.array(mean[:,lo:hi],dtype=np.float64,copy=True)
        v=np.array(m2[:,lo:hi],dtype=np.float64,copy=True)
        x2=x*x
        for name,w in weights.items():
            nw=n*w
            within_group=w@v
            mean_energy=nw@x2
            for scale in SCALES:
                A,mass=parts[name,scale]
                summed=A@x
                cell_energy=np.sum(summed*summed/mass[:,None],axis=0,dtype=np.float64)
                grand=np.sum(summed,axis=0,dtype=np.float64)
                grand_energy=grand*grand/mass.sum()
                results[name,scale]['within'][lo:hi]=within_group+mean_energy-cell_energy
                results[name,scale]['between'][lo:hi]=cell_energy-grand_energy
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>MAX_RSS:
            raise MemoryError('Independent report checker exceeded 16 GiB RSS')
    residuals={}
    for (name,scale),v in results.items():
        w=float(np.sum(v['within'],dtype=np.float64))
        b=float(np.sum(v['between'],dtype=np.float64))
        t=w+b
        if name=='google':
            expected=report['source_specific']['google']['scales'][str(scale)]['families']['native']
        elif name=='block_draw_0':
            expected=report['primary_bootstrap']['families'][str(scale)]['native']
            assert_close(w,expected['replicate_within_over_total'][0]*t,
                         f'{variant}/{name}/{scale}/within_from_draw_ratio',residuals)
            assert_close(b/t,expected['replicate_between_over_total'][0],
                         f'{variant}/{name}/{scale}/between_ratio',residuals)
            continue
        else:
            expected=report[name]['scales'][str(scale)]['families']['native']
        for field,actual in (('within_trace',w),('between_trace',b),('total_trace',t),
                             ('within_over_total',w/t),('between_over_total',b/t)):
            assert_close(actual,expected[field],f'{variant}/{name}/{scale}/{field}',residuals)
        if name!='google':
            ratio=np.divide(v['between'],v['within']+v['between'],
                            out=np.zeros_like(v['between']),where=(v['within']+v['between'])>0)
            positive=(v['within']+v['between'])>0
            quart=np.quantile(ratio[positive],[0,.25,.5,.75,1])
            for i,x in enumerate(quart):
                assert_close(x,expected['coordinate_between_share_quartiles_0_25_50_75_100'][i],
                             f'{variant}/{name}/{scale}/share_quantile_{i}',residuals)
    return {'status':'passed','support':support,'logical_moment_bytes':logical,
            'elapsed_seconds':time.monotonic()-t0,'max_abs_residual':max(x['absolute'] for x in residuals.values()),
            'max_rel_residual':max(x['relative'] for x in residuals.values()),
            'residuals':residuals}


def main():
    if not (E/'results.json').exists():
        raise FileNotFoundError('Final native report is absent')
    for variant in VARIANTS:
        if not (E/'native_run'/variant/'complete.json').exists():
            raise FileNotFoundError(f'{variant}: full producer receipt absent')
    report=json.loads((E/'results.json').read_text())
    if report['schema']!='step13_native_scale_report/1':
        raise AssertionError('Native report schema differs')
    out={'schema':'native_scale_independent_report_review/1','status':'passed',
         'variants':{},'logical_read_budget_bytes':MAX_LOGICAL}
    for variant in VARIANTS:
        result=measure_variant(variant,report['variants'][variant])
        out['variants'][variant]=result
        if sum(v['logical_moment_bytes'] for v in out['variants'].values())>MAX_LOGICAL:
            raise RuntimeError('Sequential independent moment reads exceed 25 GiB')
        print(json.dumps({'variant':variant,'status':'passed',
                          'max_abs_residual':result['max_abs_residual']}),flush=True)
    out['logical_moment_bytes']=sum(v['logical_moment_bytes'] for v in out['variants'].values())
    path=E/'independent/report_review.json'
    payload=json.dumps(out,indent=2)+'\n'
    if len(payload.encode())>MAX_OUTPUT:
        raise RuntimeError('Independent report output exceeds 20 MiB')
    path.write_text(payload)
    review=E/'independent/review.json'
    existing=json.loads(review.read_text())
    existing['status']='accepted'
    existing['final_report_review']=str(path)
    review.write_text(json.dumps(existing,indent=2)+'\n')


if __name__=='__main__':
    main()
