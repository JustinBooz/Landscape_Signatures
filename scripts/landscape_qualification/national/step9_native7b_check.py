#!/usr/bin/env python3
"""Independent saved-output checker for the fixed 414-capture native 7B Step 9 run.

Uses the previously independently validated arrangement checker for the spherical
basis and exhaustive permutation kernel. Never imports the new 7B producer's
numerical functions or repeats model inference.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import itertools
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from step9_arrangement_control_check import independent_basis, exhaustive_kernels, terms, selftest as old_selftest

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = BASE / 'step9_native7b_replication_20261230'
OUT = ROOT / 'independent'
EXTRACTION = ROOT / 'extraction'
ANALYSIS = ROOT / 'analysis'
PLAN = BASE / 'step9_repeat_validation_20261230/analysis/plan.json'
PROTOCOL = Path('/home/jubooz/landscape_signatures/v2/step9_native7b_protocol_20261230.md')
PRODUCER = Path(__file__).with_name('step9_native7b_analysis.py')
OLD_CHECKER = Path(__file__).with_name('step9_arrangement_control_check.py')
PERMS = list(itertools.permutations(range(4)))
VARIANTS = ('within', 'field', 'cross')
FIELDS = ('raw', 'permutation_mean', 'centered', 'mixed')
STATS = ('C', 'same_place_cross_visit_distance', 'same_visit_between_place_distance',
         'cross_visit_between_place_distance')
POOL_ATOL = 1e-6
POOL_RTOL = 1e-5
MOMENT_ATOL = 1e-11
MOMENT_RTOL = 1e-9
KERNEL_ATOL = 1e-11
KERNEL_RTOL = 1e-8


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class Meter:
    def __init__(self):
        self.bytes = 0
        self.files = 0
        self.started = time.monotonic()
        self.counts = defaultdict(int)
        self.max_abs = defaultdict(float)

    def read(self, path: Path, *, expected: str | None = None) -> bytes:
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f'Empty named input: {path}')
        raw = path.read_bytes()
        if len(raw) != size:
            raise IOError(f'Short read: {path}')
        if expected is not None and digest(raw) != expected:
            raise ValueError(f'Hash mismatch: {path}')
        self.bytes += len(raw)
        self.files += 1
        return raw

    def json(self, path: Path, *, expected: str | None = None) -> dict:
        return json.loads(self.read(path, expected=expected))

    def close(self, actual, expected, name: str, *, atol: float = 1e-7,
              rtol: float = 2e-5) -> None:
        a, b = np.asarray(actual), np.asarray(expected)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f'Nonfinite comparison: {name}')
        if a.shape != b.shape:
            raise ValueError(f'Shape mismatch: {name}: {a.shape} vs {b.shape}')
        error = float(np.max(np.abs(a-b)))
        self.max_abs[name] = max(self.max_abs[name], error)
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, err_msg=name)
        self.counts['scalar_values_checked'] += a.size


def overlap_1d() -> np.ndarray:
    """Independent rational intersection of 33 patch bins with 8 cell bins."""
    w = np.zeros((8, 33), np.float64)
    for i in range(8):
        for j in range(33):
            # Width in units of 1/(8*33), divided by cell width 1/8.
            numerator = max(0, min((i+1)*33, (j+1)*8) - max(i*33, j*8))
            w[i, j] = numerator / 33
    return w


W = overlap_1d()


def pool_native(patch: np.ndarray) -> np.ndarray:
    if patch.shape != (33, 33, 4096) or patch.dtype != np.float32:
        raise ValueError(f'Native patch shape/dtype: {patch.shape}/{patch.dtype}')
    if not np.isfinite(patch).all():
        raise ValueError('Nonfinite native patch')
    # Separable float64 reduction, independent of the producer's float32 GPU GEMM.
    temp = np.tensordot(W, patch.astype(np.float64), axes=(1, 0))
    result = np.einsum('jb,ibf->ijf', W, temp, optimize=True)
    return result.reshape(64, 4096).astype(np.float32)


def selftest() -> dict:
    if not np.array_equal(W.sum(1), np.ones(8)):
        np.testing.assert_allclose(W.sum(1), 1, atol=1e-15)
    expected = np.array([8/33] * 4 + [1/33], np.float64)
    np.testing.assert_allclose(W[0, :5], expected, rtol=0, atol=1e-15)
    assert np.count_nonzero(W[0, 5:]) == 0
    constant = np.ones((33, 33, 4096), np.float32)
    np.testing.assert_allclose(pool_native(constant), 1, rtol=0, atol=1e-7)
    impulse = np.zeros((33, 33, 4096), np.float32)
    impulse[4, 4, 7] = 3
    actual = pool_native(impulse).reshape(8,8,4096)[:,:,7]
    target = 3 * np.outer(W[:,4], W[:,4])
    np.testing.assert_allclose(actual, target, rtol=1e-7, atol=1e-8)
    old = old_selftest()
    return {'status': 'pass', 'fractional_operator': {'input_grid': 33, 'output_grid': 8,
            'row_sum_max_abs_error': float(abs(W.sum(1)-1).max()),
            'known_impulse_max_abs_error': float(abs(actual-target).max()),
            'operator_float32_sha256': digest(np.kron(W,W).astype(np.float32).tobytes())},
            'old_independent_explicit_24x24_fixture': old,
            'scope': 'Generated constants/location and explicit outer products only; no saved feature outcome'}


def canary() -> dict:
    meter=Meter()
    index=meter.json(EXTRACTION/'manifest.json')
    row=index['rows'][0]
    face=EXTRACTION/'faces'/row['key_sha256']/f"p{row['phase_deg']:03d}"/f"f{row['slot']}"
    rec=meter.json(face/'receipt.json')
    patch=meter.read(face/'patch_tokens.pt',expected=rec['patch_sha256'])
    native=torch.load(BytesIO(patch),map_location='cpu',weights_only=True)
    if tuple(native.shape)!=(1,1089,4096) or native.dtype!=torch.bfloat16:
        raise ValueError('Canary patch shape/dtype differs')
    predicted=pool_native(native.float().numpy().reshape(33,33,4096))
    regional=meter.read(face/'regional.npy',expected=rec['regional_sha256'])
    saved=np.load(BytesIO(regional),allow_pickle=False)
    meter.close(predicted,saved,'canary_pool',atol=POOL_ATOL,rtol=POOL_RTOL)
    difference=np.abs(predicted.astype(np.float64)-saved.astype(np.float64))
    return {'status':'pass','capture_key':row['capture_key'],'phase_deg':row['phase_deg'],
            'slot':row['slot'],'patch_sha256':rec['patch_sha256'],
            'regional_sha256':rec['regional_sha256'],'max_abs_error':float(difference.max()),
            'p99_abs_error':float(np.percentile(difference,99)),
            'mean_abs_error':float(difference.mean()),
            'atol':POOL_ATOL,'rtol':POOL_RTOL,'input_bytes_read':meter.bytes,
            'elapsed_seconds':time.monotonic()-meter.started}


def capture_blocks(meter: Meter, rows: list[dict], interface_sha: str) -> tuple[dict,dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['capture_key']].append(row)
    if len(grouped) != 414 or len(rows) != 3312:
        raise ValueError('Frozen 414/3312 population changed')
    blocks = {};bindings={}
    bases={phase:independent_basis(phase) for phase in (0,45)}
    for key, face_rows in sorted(grouped.items()):
        face_rows.sort(key=lambda r: (r['phase_deg'], r['slot']))
        if [(r['phase_deg'],r['slot']) for r in face_rows] != [(phase,slot)
                for phase in (0,45) for slot in range(4)]:
            raise ValueError(f'Incomplete face set for {key}')
        block = {'m0_content': np.zeros(4096, np.float64),
                 'dense_m1': np.zeros((8,12288), np.complex128),
                 'dense_m2': np.zeros((8,12288), np.complex128)}
        bound=[]
        for row in face_rows:
            dest = EXTRACTION / 'faces' / row['key_sha256'] / f"p{row['phase_deg']:03d}" / f"f{row['slot']}"
            receipt_raw=meter.read(dest/'receipt.json')
            receipt=json.loads(receipt_raw)
            if (receipt['status']!='complete' or
                    receipt['interface_sha256']!=interface_sha or
                    receipt['capture_key'] != key or receipt['phase_deg'] != row['phase_deg'] or
                    receipt['slot'] != row['slot'] or
                    receipt['source']['rgb_sha256']!=row['rgb_sha256'] or
                    receipt['source']['old_input_sha256']!=row['old_input_sha256'] or
                    receipt['source']['old_receipt_sha256']!=row['old_receipt_sha256'] or
                    receipt['source']['path']!=row['path'] or
                    receipt['source']['bytes']!=row['bytes_stat']):
                raise ValueError(f'Face receipt identity mismatch: {dest}')
            native_raw = meter.read(dest/'patch_tokens.pt', expected=receipt['patch_sha256'])
            native = torch.load(BytesIO(native_raw), map_location='cpu', weights_only=True)
            if tuple(native.shape) != (1,1089,4096) or native.dtype != torch.bfloat16:
                raise ValueError(f'Native tensor shape/dtype mismatch: {dest}')
            patch = native.float().numpy().reshape(33,33,4096)
            pooled = pool_native(patch)
            regional_raw = meter.read(dest/'regional.npy', expected=receipt['regional_sha256'])
            regional = np.load(BytesIO(regional_raw), allow_pickle=False)
            if regional.shape != (64,4096) or regional.dtype != np.float32:
                raise ValueError(f'Regional shape/dtype mismatch: {dest}')
            meter.close(pooled, regional, 'regional_pool', atol=POOL_ATOL, rtol=POOL_RTOL)
            bound.append({'path':str(dest/'regional.npy'),'bytes':len(regional_raw),
                'sha256':receipt['regional_sha256'],'receipt_sha256':digest(receipt_raw),
                'phase_deg':row['phase_deg'],'slot':row['slot']})
            basis = bases[row['phase_deg']]
            index = (0 if row['phase_deg']==0 else 4)+row['slot']
            # Pooling and downstream algebra are separate checks. The latter
            # starts from the producer's verified saved regional field.
            block['m0_content'] += .5 * (basis[0,:,0].real @ regional)
            for m in (1,2):
                moment = (basis[m].T @ regional).T.ravel()
                block[f'dense_m{m}'][index] = moment
            meter.counts['faces_checked'] += 1
        blocks[key] = block
        bindings[key]=bound
        meter.counts['captures_reconstructed'] += 1
    return blocks,bindings


def make_kernels(blocks: dict, used: set[tuple[str,str]], meter: Meter) -> dict:
    kernels = {}
    for akey,bkey in sorted(used):
        a,b=blocks[akey],blocks[bkey]
        grams=[a[f'dense_m{m}'].conj() @ b[f'dense_m{m}'].T for m in (1,2)]
        all_assignments=exhaustive_kernels(grams)
        item={variant:terms(matrix) for variant,matrix in all_assignments.items()}
        item['content']={'original':float(np.dot(a['m0_content'],b['m0_content']))}
        if not all(np.isfinite(v) for val in item.values() for v in val.values()):
            raise ValueError(f'Nonfinite kernel: {akey},{bkey}')
        kernels[(akey,bkey)] = item
        meter.counts['used_pairs_checked'] += 1
        meter.counts['permutation_assignment_cells_checked'] += 3*24*24
    return kernels


def ordered_pair(a: str,b: str) -> tuple[str,str]:
    return (a,b) if a<=b else (b,a)


def kernel_value(kernels, a, b, variant, field):
    item=kernels[ordered_pair(a,b)]
    if variant=='content':return item['content']['original']
    lookup={'raw':'original','permutation_mean':'mean_mean',
            'centered':'residual','mixed':'mixed'}
    return item[variant][lookup[field]]


def quartet_stats(kernels, ids, variant, field):
    ep,eq,lp,lq=ids
    k=lambda a,b:kernel_value(kernels,a,b,variant,field)
    c=k(ep,lp)-k(ep,lq)-k(eq,lp)+k(eq,lq)
    if field=='mixed':
        return {'C':c,'same_place_cross_visit_distance':None,
                'same_visit_between_place_distance':None,
                'cross_visit_between_place_distance':None}
    def dist(x,y):
        value=k(x,x)+k(y,y)-2*k(x,y)
        if value < -1e-8*max(1,abs(k(x,x)),abs(k(y,y))):
            raise ArithmeticError(f'Negative squared feature distance: {x}/{y}/{value}')
        return max(0.,value)
    return {'C':c,'same_place_cross_visit_distance':.5*(dist(ep,lp)+dist(eq,lq)),
            'same_visit_between_place_distance':.5*(dist(ep,eq)+dist(lp,lq)),
            'cross_visit_between_place_distance':.5*(dist(ep,lq)+dist(eq,lp))}


def used_pairs(plan: dict) -> set[tuple[str,str]]:
    needed = set()
    for stratum in plan['strata']:
        pairs={p['pair_id']:p for p in stratum['repeat_pairs']}
        for collection in ('all_quartets','greedy_quartets'):
            for q in stratum[collection]:
                pa,pb=pairs[q['pair_a']],pairs[q['pair_b']]
                ids=[pa['early_key'],pb['early_key'],pa['late_key'],pb['late_key']]
                for a in ids:
                    for b in ids:
                        needed.add(ordered_pair(a,b))
    return needed


def save_new(path: Path, value: dict) -> None:
    raw=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()==raw:return
        raise FileExistsError(f'Refuse to overwrite independent receipt: {path}')
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(raw)
    os.replace(temp,path)


def average(values: list[float]) -> float:
    if not values: raise ValueError('Empty aggregate')
    return float(sum(values)/len(values))


def summary_of(rows: list[dict], collection: str) -> dict:
    if not rows: return {'quartet_count':0,'distinct_places':0,
                         **{f:None for f in STATS}}
    if collection=='all':
        values={f:average([r[f] for r in rows]) if rows[0][f] is not None else None
                for f in STATS}
    else:
        byplace=defaultdict(list)
        for row in rows:
            byplace[row['place_a']].append(row)
            byplace[row['place_b']].append(row)
        values={f:average([average([r[f] for r in rr]) for rr in byplace.values()])
                if rows[0][f] is not None else None for f in STATS}
    return {'quartet_count':len(rows),
            'distinct_places':len({p for r in rows for p in (r['place_a'],r['place_b'])}),
            **values}


def safe_ratio(c, den):
    if c is None or den is None or den<=0:return None
    value=c/den
    if abs(value)>1+1e-7:raise ArithmeticError(f'Cauchy bound exceeded: {value}')
    return value


def validate_outputs(meter: Meter, plan: dict, blocks: dict, kernels: dict,
                     build: dict, results: dict) -> None:
    identities={key: f'{digest(key.encode())}:w1024' for key in blocks}
    reverse={v:k for k,v in identities.items()}
    edge_meta=results['edge_kernels']
    edge_raw=meter.read(Path(edge_meta['path']),expected=edge_meta['sha256'])
    saved_edges=[json.loads(line) for line in edge_raw.splitlines()]
    if len(saved_edges)!=edge_meta['count'] or len(saved_edges)!=len(kernels):
        raise ValueError('Used edge census mismatch')
    seen_edges=set()
    for saved in saved_edges:
        a,b=reverse[saved['unit_a']],reverse[saved['unit_b']]
        pair=ordered_pair(a,b)
        if pair in seen_edges or pair not in kernels:raise ValueError(f'Unbound/duplicate edge: {pair}')
        seen_edges.add(pair)
        for variant in (*VARIANTS,'content'):
            expected=kernels[pair][variant]
            target=saved[variant]
            for field in (FIELDS if variant!='content' else ('raw',)):
                own=(expected['original'] if variant=='content' or field=='raw'
                     else expected['mean_mean'] if field=='permutation_mean'
                     else expected['residual'] if field=='centered' else expected['mixed'])
                meter.close(own,target[field],'edge_'+variant+'_'+field,
                            atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
        meter.counts['edge_rows_checked']+=1
    rows_by_key={}
    summaries_by_key={}
    for stratum in plan['strata']:
        pairs={p['pair_id']:p for p in stratum['repeat_pairs']}
        for variant in (*VARIANTS,'content'):
            for field in (FIELDS if variant!='content' else ('raw',)):
                for collection,quartets in (('all',stratum['all_quartets']),
                                            ('greedy',stratum['greedy_quartets'])):
                    bucket=[]
                    for q in quartets:
                        pa,pb=pairs[q['pair_a']],pairs[q['pair_b']]
                        ids=[pa['early_key'],pb['early_key'],pa['late_key'],pb['late_key']]
                        stat=quartet_stats(kernels,ids,variant,field)
                        row={'stratum_id':stratum['stratum_id'],'arm':stratum['arm'],
                             'area_id':stratum['area_id'],
                             'ordered_datepair':stratum['ordered_datepair'],
                             'width':stratum['width'],'variant':variant,'field':field,
                             'collection':collection,**q,**stat}
                        key=(stratum['stratum_id'],variant,field,collection,q['pair_a'],q['pair_b'])
                        if key in rows_by_key:raise ValueError(f'Duplicate reconstructed row: {key}')
                        rows_by_key[key]=row;bucket.append(row)
                    sm={'stratum_id':stratum['stratum_id'],'arm':stratum['arm'],
                        'area_id':stratum['area_id'],'ordered_datepair':stratum['ordered_datepair'],
                        'width':stratum['width'],'variant':variant,'field':field,
                        'collection':collection,**summary_of(bucket,collection)}
                    sm['C_over_same_visit_between_place_distance']=safe_ratio(
                        sm['C'],sm['same_visit_between_place_distance'])
                    skey=(stratum['stratum_id'],variant,field,collection)
                    summaries_by_key[skey]=sm
    row_meta=results['quartet_rows'];row_raw=meter.read(Path(row_meta['path']),expected=row_meta['sha256'])
    saved_rows=[json.loads(line) for line in row_raw.splitlines()]
    if len(saved_rows)!=row_meta['count'] or len(saved_rows)!=len(rows_by_key):
        raise ValueError('Quartet row census mismatch')
    seen=set()
    for saved in saved_rows:
        key=(saved['stratum_id'],saved['variant'],saved['field'],saved['collection'],
             saved['pair_a'],saved['pair_b'])
        if key in seen or key not in rows_by_key:raise ValueError(f'Unbound/duplicate row: {key}')
        seen.add(key);expected=rows_by_key[key]
        for field,value in expected.items():
            if isinstance(value,(float,np.floating)):
                meter.close(value,saved[field],'quartet_'+field,atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
            elif value is None:
                if saved[field] is not None:raise ValueError(f'Unexpected value: {key}/{field}')
            elif saved[field]!=value:raise ValueError(f'Row metadata mismatch: {key}/{field}')
        meter.counts['quartet_rows_checked']+=1
    expected_summaries=list(summaries_by_key.values())
    saved_summaries=results['stratum_summaries']
    if len(saved_summaries)!=len(summaries_by_key):raise ValueError('Summary census mismatch')
    for saved in saved_summaries:
        key=(saved['stratum_id'],saved['variant'],saved['field'],saved['collection'])
        if key not in summaries_by_key:raise ValueError(f'Unbound summary: {key}')
        expected=summaries_by_key.pop(key)
        for field,value in expected.items():
            if isinstance(value,(float,np.floating)):
                meter.close(value,saved[field],'stratum_'+field,atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
            elif value is None:
                if saved[field] is not None:raise ValueError(f'Unexpected summary: {key}/{field}')
            elif saved[field]!=value:raise ValueError(f'Summary metadata mismatch: {key}/{field}')
        meter.counts['stratum_summaries_checked']+=1
    # Recompute the registered datepair -> area hierarchy from the checked rows.
    groups=defaultdict(list)
    for saved in expected_summaries:
        groups[(saved['arm'],saved['variant'],saved['field'],saved['collection'])].append(saved)
    saved_areas=results['area_aggregates']
    if len(saved_areas)!=len(groups):raise ValueError('Area aggregate census mismatch')
    for item in saved_areas:
        key=(item['arm'],item['variant'],item['field'],item['collection'])
        if key not in groups:raise ValueError(f'Unbound area aggregate: {key}')
        rows=groups.pop(key);area_dates=defaultdict(lambda:defaultdict(list))
        for row in rows:area_dates[row['area_id']][row['ordered_datepair']].append(row)
        if item['area_count']!=len(area_dates):raise ValueError('Area count mismatch')
        own_area_values={}
        for area,dates in area_dates.items():
            own_area_values[area]={}
            for field in STATS:
                value=(average([average([r[field] for r in rr]) for rr in dates.values()])
                       if rows[0][field] is not None else None)
                own_area_values[area][field]=value
                saved=item['area_values'][area][field]
                if value is None:
                    if saved is not None:raise ValueError('Unexpected area value')
                else:meter.close(value,saved,'area_'+field,atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
        own_overall={}
        for field in STATS:
            av=[own_area_values[area][field] for area in area_dates]
            value=average(av) if av[0] is not None else None
            own_overall[field]=value
            saved=item['equal_datepair_then_equal_area'][field]
            if value is None:
                if saved is not None:raise ValueError('Unexpected overall value')
            else:meter.close(value,saved,'overall_'+field,atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
        ratio=safe_ratio(own_overall['C'],own_overall['same_visit_between_place_distance'])
        if ratio is None:
            if item['C_over_same_visit_between_place_distance'] is not None:
                raise ValueError('Unexpected overall ratio')
        else:meter.close(ratio,item['C_over_same_visit_between_place_distance'],
                         'overall_ratio',atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
        meter.counts['area_aggregates_checked']+=1
    # Capture energy and concentration are recomputed directly from checked kernels.
    energies=[]
    for key in sorted(blocks):
        for variant in (*VARIANTS,'content'):
            rr=kernels[(key,key)][variant]
            raw=rr['original'];centered=rr['residual'] if variant!='content' else None
            energies.append({'unit_id':identities[key],'capture_key':key,'width':1024,
                'variant':variant,'raw_energy':raw,'centered_energy':centered,
                'centered_to_raw':centered/raw if centered is not None and raw>0 else None})
    saved_energies={(e['unit_id'],e['variant']):e for e in results['capture_energies']}
    if len(saved_energies)!=len(energies):raise ValueError('Energy census mismatch')
    for e in energies:
        saved=saved_energies[(e['unit_id'],e['variant'])]
        for field,value in e.items():
            if isinstance(value,float):meter.close(value,saved[field],'energy_'+field,
                                                     atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
            elif value is None:
                if saved[field] is not None:raise ValueError('Unexpected energy ratio')
            elif saved[field]!=value:raise ValueError('Energy identity mismatch')
        meter.counts['capture_energies_checked']+=1
    if {(item['variant'],item['field']) for item in results['energy_summary']}!=\
            {('within','centered'),('field','centered'),('cross','centered'),('content','raw')} or \
            len(results['energy_summary'])!=4:
        raise ValueError('Energy summary support differs')
    for item in results['energy_summary']:
        variant=item['variant'];field=item['field']
        vals=np.array([e['centered_energy' if field=='centered' else 'raw_energy']
                       for e in energies if e['variant']==variant],np.float64)
        if len(vals)!=item['capture_count'] or len(vals)!=414:raise ValueError('Energy support mismatch')
        vals=np.sort(np.maximum(0.,vals))[::-1];total=float(vals.sum())
        target={'minimum':float(vals.min()),'median':float(np.median(vals)),
                'maximum':float(vals.max()),'top_one_share':float(vals[0]/total) if total>0 else None,
                'top_five_share':float(vals[:5].sum()/total) if total>0 else None,
                'top_ten_percent_share':float(vals[:max(1,math.ceil(.1*len(vals)))].sum()/total)
                                         if total>0 else None}
        for field,value in target.items():
            if value is None:
                if item[field] is not None:raise ValueError('Unexpected concentration value')
            else:meter.close(value,item[field],'concentration_'+field,
                             atol=KERNEL_ATOL,rtol=KERNEL_RTOL)
        meter.counts['energy_summaries_checked']+=1


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('selftest','canary','empirical'))
    args=parser.parse_args()
    if args.mode=='selftest':
        result=selftest()
        save_new(OUT/'selftest.json',result)
        print(json.dumps(result))
        return
    if args.mode=='canary':
        result=canary();save_new(OUT/'canary_tight.json',result);print(json.dumps(result));return
    with threadpool_limits(limits=8):
        meter=Meter()
        selfcheck=selftest()
        pre_raw=meter.read(ANALYSIS/'preflight.json')
        pre=json.loads(pre_raw)
        protocol_raw=meter.read(PROTOCOL,expected=pre['protocol_sha256'])
        producer_raw=meter.read(PRODUCER,expected=pre['script_sha256'])
        plan=meter.json(PLAN,expected=pre['plan_sha256'])
        interface=meter.json(EXTRACTION/'interface.json',expected=pre['interface_sha256'])
        index=meter.json(EXTRACTION/'manifest.json',expected=pre['index_sha256'])
        done_raw=meter.read(EXTRACTION/'run_receipt.json')
        done=json.loads(done_raw)
        if done['status']!='complete' or done['interface_sha256']!=pre['interface_sha256']:
            raise ValueError('Complete bound extraction required')
        build_raw=meter.read(ANALYSIS/'build_receipt.json')
        build=json.loads(build_raw)
        if (build['status']!='complete' or build['capture_count']!=414 or
                build['preflight_sha256']!=digest(pre_raw) or
                build['extraction_receipt_sha256']!=digest(done_raw)):
            raise ValueError('Complete bound block build required')
        result_raw=meter.read(ANALYSIS/'results.json')
        results=json.loads(result_raw)
        if (results['build_receipt_sha256']!=digest(build_raw) or
                results['protocol_sha256']!=pre['protocol_sha256'] or
                results['plan_sha256']!=pre['plan_sha256'] or
                results['interface_sha256']!=pre['interface_sha256']):
            raise ValueError('Results binding mismatch')
        receipt=meter.json(ANALYSIS/'result_receipt.json')
        if (receipt['status']!='complete' or receipt['result_sha256']!=digest(result_raw) or
                receipt['script_sha256']!=digest(producer_raw) or
                receipt['protocol_sha256']!=digest(protocol_raw) or
                receipt['edge_sha256']!=results['edge_kernels']['sha256'] or
                receipt['row_sha256']!=results['quartet_rows']['sha256']):
            raise ValueError('Result receipt binding mismatch')
        if (len(index['rows'])!=3312 or len(plan['strata'])!=17 or
                sum(len(s['all_quartets']) for s in plan['strata'])!=7917 or
                sum(len(s['greedy_quartets']) for s in plan['strata'])!=2187):
            raise ValueError('Frozen analysis population changed')
        if results['population']!={'capture_count':414,'face_count':3312,'strata_count':17,
                                  'all_quartets':7917,'greedy_quartets':2187}:
            raise ValueError('Reported result population differs')
        blocks,bindings=capture_blocks(meter,index['rows'],pre['interface_sha256'])
        records={r['capture_key']:r for r in build['records']}
        if len(records)!=414 or set(records)!=set(blocks):
            raise ValueError('Block record population mismatch')
        for key,expected in blocks.items():
            record=records[key]
            if record['sources']!=bindings[key] or record['block_id']!=f'{digest(key.encode())}:w1024':
                raise ValueError(f'Block source binding mismatch: {key}')
            raw=meter.read(Path(record['block_path']),expected=record['block_sha256'])
            with np.load(BytesIO(raw),allow_pickle=False) as z:
                if set(z.files)!=set(expected):raise ValueError(f'Block fields differ: {key}')
                for field,own in expected.items():
                    meter.close(own,z[field],'block_'+field,
                                atol=MOMENT_ATOL,rtol=MOMENT_RTOL)
            meter.counts['blocks_checked']+=1
        needed=used_pairs(plan)
        needed.update((key,key) for key in blocks)
        kernels=make_kernels(blocks,needed,meter)
        validate_outputs(meter,plan,blocks,kernels,build,results)
        source=meter.read(Path(__file__))
        old_source=meter.read(OLD_CHECKER)
        report={'schema':'step9_native7b_independent_check/1','status':'pass',
            'source_sha256':digest(source),'old_independent_source_sha256':digest(
                old_source),'producer_source_sha256':digest(producer_raw),
            'protocol_sha256':pre['protocol_sha256'],'plan_sha256':pre['plan_sha256'],
            'interface_sha256':pre['interface_sha256'],'extract_receipt_sha256':digest(done_raw),
            'analysis_preflight_sha256':digest(pre_raw),'build_receipt_sha256':digest(build_raw),
            'result_sha256':digest(result_raw),'selftest':selfcheck,
            'tolerances':{'pool_atol':POOL_ATOL,'pool_rtol':POOL_RTOL,
                'moment_atol':MOMENT_ATOL,'moment_rtol':MOMENT_RTOL,
                'kernel_atol':KERNEL_ATOL,'kernel_rtol':KERNEL_RTOL},
            'counts':dict(meter.counts),'max_abs_errors':dict(meter.max_abs),
            'bytes_read':meter.bytes,'files_read':meter.files,
            'elapsed_seconds':time.monotonic()-meter.started,
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'scope':'Saved bf16 patch pooling, saved regional moment construction, exhaustive 24x24 used-edge kernel algebra, quartet and hierarchical/energy arithmetic; no independent model inference, no physical phase rendering replay, no scientific claim'}
        save_new(OUT/'review.json',report)
        print(json.dumps({'status':'pass','counts':report['counts'],
                          'bytes_read':meter.bytes,'elapsed_seconds':report['elapsed_seconds']}))


if __name__=='__main__':
    main()
