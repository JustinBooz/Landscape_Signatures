#!/usr/bin/env python3
"""Development-only E1 type-direction versus frozen E3 M2 region directions.

This is a descriptive common-cell comparison, not a size/acquisition-matched
arbitrary-partition null. Actual targets remain closed pending root registration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

try:
    from . import e3_feasibility_benchmark as e3
    from . import e3_matched_capacity as m2
    from . import type_direction_transfer as e1
except ImportError:
    import e3_feasibility_benchmark as e3
    import e3_matched_capacity as m2
    import type_direction_transfer as e1

ROOT = Path(__file__).resolve().parents[3]
RANKS = e1.RANKS
CAPACITIES = (39, 64)
ADMISSION_SCOPE = 'E1_GEOGRAPHIC_CONTROL_DEVELOPMENT_ONLY_ROOT_REGISTERED'
DEFAULT_OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/e1_geographic_control_20261228/actual')
OUTPUT_CAP = 16 << 20
READ_CAP = 2 << 30
CPU_CAP = 120
WALL_CAP = 300
RSS_CAP = 2 << 30
EXPECTED_HELPERS = {
    'type_direction_transfer.py':'1c44624d2bb0a3a101e9bbfa085bacd68394fb5792c1892165b45dfdf22a1339',
    'e3_feasibility_benchmark.py':'8324ce099d7025f53cbab12296585ee4f0410f052aa8a0e09b0f6bf9842c4920',
    'e3_matched_capacity.py':'64e3f2f008dd69794ad3d6474e8988874079c81894d72cd9f365f12470029210',
}
EXPECTED_REGISTRATION = {
    'type_direction_transfer_20261228.md':'d4d8b6f8c483615d7001a014f30cad6ddda0f0222a5a93647bc45abc6760f4c0',
    'qualification_type_direction_transfer_checkpoint_20261228.json':'52b270e3e120ca4b54559809b4c7cb90fcc4627034241655c5d4faf3cac3f900',
    'type_direction_geographic_control_20261228.md':'e8e6af716648aded25500c8d04feeb3c01fb8d2898b74ffeb64642595fdb147e',
}


def _block_count(xy):
    return len(np.unique(e1.block_coordinates(xy),axis=0)) if len(xy) else 0


def frozen_regions(xy_train, xy_eval, fold, capacity):
    """E3 M2 training-only farthest-point rule at either registered capacity."""
    if capacity not in CAPACITIES: raise ValueError('unregistered geographic capacity')
    seed = fold*1000 + 900 + capacity
    centers = e3._centers(np.asarray(xy_train,dtype=np.float64),capacity,seed)
    train = np.argmax(e3._features(np.asarray(xy_train,dtype=np.float64),centers,'hard',1.0),axis=1)
    evaluation = np.argmax(e3._features(np.asarray(xy_eval,dtype=np.float64),centers,'hard',1.0),axis=1)
    return centers,train,evaluation,seed


def _intersection_support(indices, xy):
    """Reapply E1 evaluation support after exact type/geography intersection."""
    reasons=[]
    if len(indices)<2: reasons.append('intersection_test_cells_below_2')
    blocks=_block_count(xy[indices])
    if blocks<2: reasons.append('intersection_test_blocks_below_2')
    return reasons,blocks


def _fit(y):
    if len(y)==0: return (None,None,{'numerical_rank':0,'rank_tolerance':0.0})
    return e1._basis(y,max(RANKS))


def _support(ntrain,ntest,train_xy,test_xy,fit,k):
    return e1._support_reason(ntrain,ntest,_block_count(train_xy),_block_count(test_xy),fit[2]['numerical_rank'],k)


def _spatial_group(xy, center, train_mask, test_mask, index):
    a,b=xy[train_mask],xy[test_mask]
    both=xy[train_mask|test_mask]
    return {'region':index,'center_xy_km':[float(v) for v in center],
            'train_cells':len(a),'test_cells':len(b),
            'train_blocks':_block_count(a),'test_blocks':_block_count(b),
            'observed_bbox_km':([float(np.min(both[:,0])),float(np.min(both[:,1])),
                                 float(np.max(both[:,0])),float(np.max(both[:,1]))] if len(both) else None),
            'max_observed_distance_from_center_km':float(np.max(np.linalg.norm(both-center,axis=1))) if len(both) else None}


def _common_energies(y, common_indices, region_by_cell, geo_fits, type_basis, pooled_basis, type_mean, xy):
    """One FP64 type-training origin and identical rows for all three bases."""
    z=y[common_indices]-type_mean
    total=float(np.sum(z*z,dtype=np.float64))
    lt=float(np.sum((z@type_basis)**2,dtype=np.float64))
    pooled=float(np.sum((z@pooled_basis)**2,dtype=np.float64))
    geo=0.0
    for region in np.unique(region_by_cell[common_indices]):
        take=region_by_cell[common_indices]==region
        basis=geo_fits[int(region)]
        geo+=float(np.sum((z[take]@basis)**2,dtype=np.float64))
    block_rows=[]
    block=e1.block_coordinates(xy[common_indices])
    for bc in np.unique(block,axis=0):
        take=np.all(block==bc,axis=1);zz=z[take]
        gg=0.0
        rr=region_by_cell[common_indices][take]
        for region in np.unique(rr):
            sub=rr==region
            gg+=float(np.sum((zz[sub]@geo_fits[int(region)])**2,dtype=np.float64))
        block_rows.append({'block_x':int(bc[0]),'block_y':int(bc[1]),'cells':int(take.sum()),
            'test_energy':float(np.sum(zz*zz,dtype=np.float64)),
            'type_projection_energy':float(np.sum((zz@type_basis)**2,dtype=np.float64)),
            'geography_projection_energy':gg,
            'pooled_projection_energy':float(np.sum((zz@pooled_basis)**2,dtype=np.float64))})
    return {'test_energy':total,'type_projection_energy':lt,'geography_projection_energy':geo,
            'pooled_projection_energy':pooled,'block_energy_sums':block_rows}


def _aggregate(records,k,total_test_cells,capacity):
    rr=[r for r in records if r['rank']==k and r['capacity']==capacity and r['supported']]
    e=sum(r['test_energy'] for r in rr)
    t=sum(r['type_projection_energy'] for r in rr)
    g=sum(r['geography_projection_energy'] for r in rr)
    p=sum(r['pooled_projection_energy'] for r in rr)
    categories=sorted({r['category'] for r in rr})
    equal=[]
    for c in categories:
        cr=[r for r in rr if r['category']==c]
        ce=sum(r['test_energy'] for r in cr)
        if ce>0: equal.append((sum(r['type_projection_energy']-r['geography_projection_energy'] for r in cr))/ce)
    return {'capacity':capacity,'rank':k,'supported_type_fold_pairs':len(rr),'supported_cells':sum(r['supported_cells'] for r in rr),
            'total_fold_assigned_cells':total_test_cells,
            'unsupported_cells':total_test_cells-sum(r['supported_cells'] for r in rr),
            'supported_types':len(categories),'test_energy':e,
            'type_projection_energy':t,'geography_projection_energy':g,'pooled_projection_energy':p,
            'type_fraction':t/e if e>0 else None,'geography_fraction':g/e if e>0 else None,
            'pooled_fraction':p/e if e>0 else None,
            'type_minus_geography_fraction':(t-g)/e if e>0 else None,
            'type_minus_pooled_fraction':(t-p)/e if e>0 else None,
            'geography_minus_pooled_fraction':(g-p)/e if e>0 else None,
            'equal_supported_type_minus_geography_fraction':float(np.mean(equal)) if equal else None,
            'supported_type_fold_coverage':{str(c):sum(r['category']==c for r in rr) for c in categories}}


def diagnostic(xy,y,labels,categories,*,ranks=RANKS,region_constructor=frozen_regions):
    """Fit type/region/pooled bases within the SAME E1 buffered outer folds."""
    xy=np.asarray(xy,dtype=np.float64);y=np.asarray(y,dtype=np.float64);labels=np.asarray(labels,dtype=np.int64)
    if xy.shape!=(len(y),2) or y.shape!=(len(labels),e3.D) or not np.isfinite(xy).all() or not np.isfinite(y).all():
        raise ValueError('E1 population/target shape or finiteness mismatch')
    if tuple(ranks)!=RANKS: raise ValueError('all four frozen E1 ranks required')
    fold_ids=e3.block_ids(xy)
    records=[];region_reports=[];total_test=0
    for fold in range(e3.OUTER_FOLDS):
        tr,te=e3.buffered_masks(xy,fold_ids,fold,e3.BUFFER_KM)
        total_test+=int(te.sum())
        pooled=_fit(y[tr])
        type_fits={c:_fit(y[tr&(labels==c)]) for c in range(len(categories))}
        for capacity in CAPACITIES:
            centers,train_reg,test_reg,seed=region_constructor(xy[tr],xy[te],fold,capacity)
            if centers.shape!=(capacity,2) or train_reg.shape!=(int(tr.sum()),) or test_reg.shape!=(int(te.sum()),):
                raise ValueError('frozen M2 region constructor shape mismatch')
            if np.any(train_reg<0) or np.any(train_reg>=capacity) or np.any(test_reg<0) or np.any(test_reg>=capacity):
                raise ValueError('M2 region label out of range')
            reg=np.full(len(y),-1,dtype=np.int16);reg[tr]=train_reg;reg[te]=test_reg
            geo_fits={g:_fit(y[tr&(reg==g)]) for g in range(capacity)}
            rreport=[]
            for g in range(capacity):
                gt=tr&(reg==g);ge=te&(reg==g)
                info=_spatial_group(xy,centers[g],gt,ge,g)
                info['numerical_rank']=geo_fits[g][2]['numerical_rank']
                rreport.append(info)
            region_reports.append({'fold':fold,'capacity':capacity,'seed':int(seed),
                'construction':'E3 M2 training-only farthest point and Euclidean nearest-center hard assignment',
                'regions':rreport,'official_type_train_sizes':{str(c):int(np.sum(tr&(labels==c))) for c in range(len(categories))},
                'official_type_test_sizes':{str(c):int(np.sum(te&(labels==c))) for c in range(len(categories))}})
            for k in RANKS:
                pooled_reason=_support(int(tr.sum()),int(te.sum()),xy[tr],xy[te],pooled,k)
                geo_reason={g:_support(int(np.sum(tr&(reg==g))),int(np.sum(te&(reg==g))),
                                      xy[tr&(reg==g)],xy[te&(reg==g)],geo_fits[g],k) for g in range(capacity)}
                geo_bases={g:geo_fits[g][0][:,:k] for g in range(capacity) if not geo_reason[g]}
                for c in range(len(categories)):
                    tc=tr&(labels==c);ec=te&(labels==c)
                    type_reason=_support(int(tc.sum()),int(ec.sum()),xy[tc],xy[ec],type_fits[c],k)
                    ix=np.flatnonzero(ec)
                    candidate=ix[np.array([not geo_reason[int(reg[j])] for j in ix],dtype=bool)] if ix.size else ix
                    if type_reason or pooled_reason: candidate=np.array([],dtype=np.int64)
                    intersection_reason,intersection_blocks=_intersection_support(candidate,xy)
                    eligible=candidate if not intersection_reason else np.array([],dtype=np.int64)
                    rec={'fold':fold,'capacity':capacity,'category':c,'rank':k,'all_test_cells':int(len(ix)),
                         'type_train_cells':int(tc.sum()),'type_train_blocks':_block_count(xy[tc]),
                         'type_test_blocks':_block_count(xy[ec]),
                         'type_numerical_rank':type_fits[c][2]['numerical_rank'],
                         'pooled_numerical_rank':pooled[2]['numerical_rank'],
                         'type_support_reasons':type_reason,'pooled_support_reasons':pooled_reason,
                         'geographic_region_reasons_on_type_test':{str(g):geo_reason[g] for g in np.unique(reg[ix]) if geo_reason[int(g)]},
                         'pre_intersection_support_cell_indices':candidate.tolist(),
                         'pre_intersection_support_cells':int(len(candidate)),
                         'pre_intersection_support_blocks':intersection_blocks,
                         'intersection_support_reasons':intersection_reason,
                         'supported_cell_indices':eligible.tolist(),'supported_cells':int(len(eligible)),
                         'unsupported_cells':int(len(ix)-len(eligible))}
                    if len(eligible):
                        energies=_common_energies(y,eligible,reg,geo_bases,type_fits[c][0][:,:k],pooled[0][:,:k],type_fits[c][1],xy)
                        if energies['test_energy']>0:
                            rec.update(energies);rec['supported']=True
                        else:
                            rec['supported']=False;rec['reason']=['zero_test_energy'];rec['supported_cell_indices']=[]
                            rec['supported_cells']=0;rec['unsupported_cells']=int(len(ix))
                    else:
                        rec['supported']=False;rec['reason']=type_reason or pooled_reason or intersection_reason or ['no_geographic_region_with_rank_and_fold_support']
                    records.append(rec)
    support_identical={}
    for k in RANKS:
        by_capacity=[]
        for capacity in CAPACITIES:
            by_capacity.append(sorted(i for r in records if r['rank']==k and r['capacity']==capacity and r['supported'] for i in r['supported_cell_indices']))
        support_identical[str(k)]=by_capacity[0]==by_capacity[1]
    return {'status':'development_only_same_cell_geographic_direction_comparator_prior_global_target_exposure',
            'ranks':list(RANKS),'capacities':list(CAPACITIES),
            'model_capacity_warning':'39 regions match only the nominal count of official types; 64 frozen M2 regions are a descriptive reference. Neither balances group sizes, geographic area, acquisition or coverage.',
            'centering':'all evaluation energies use the same official type training mean; type, geographic and pooled bases are fitted on their own training rows',
            'support':'For each capacity separately: original type/pooled and geographic-region k-rank, count and two-20km-block support, followed by >=2 common cells in >=2 distinct evaluation blocks; all exclusions retained',
            'common_support_identical_by_rank':support_identical,
            'region_reports':region_reports,'type_fold_rank_records':records,
            'aggregates':[_aggregate(records,k,total_test,capacity) for capacity in CAPACITIES for k in RANKS],
            'no_inference':'No outcome-based capacity selection, direct cross-capacity effect comparison unless support identical, p-values, confidence intervals, random-partition null, official-type-specificity claim or landscape-signature claim.'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--fields',type=Path,default=e3.DEFAULT_FIELDS)
    p.add_argument('--membership',type=Path,default=e3.DEFAULT_MEMBERSHIP)
    p.add_argument('--output',type=Path,default=DEFAULT_OUT)
    p.add_argument('--run',action='store_true')
    p.add_argument('--admission',type=Path)
    a=p.parse_args(argv)
    paths=(a.fields/'count.npy',a.fields/'sums.npy',a.fields/'lattice.npz',a.membership)
    plan={'status':'actual_closed_pending_root_registration','input_paths':[str(x) for x in paths],
          'expected_source_sha256':e3.EXPECTED_SHA256,'population_cells':23991,
          'target_directions':e3.D,'outer_folds':e3.OUTER_FOLDS,'buffer_km':e3.BUFFER_KM,
          'ranks':RANKS,'geographic_capacities':CAPACITIES,'source_bytes':sum(e3.EXPECTED_SIZES.values()),
          'four_traversal_source_read_bound_bytes':4*sum(e3.EXPECTED_SIZES.values()),
          'output_cap_bytes':OUTPUT_CAP,'read_cap_bytes':READ_CAP,
          'cpu_cap_seconds':CPU_CAP,'wall_cap_seconds':WALL_CAP,'rss_cap_bytes':RSS_CAP,
          'expected_helper_sha256':EXPECTED_HELPERS,
          'expected_registration_sha256':EXPECTED_REGISTRATION}
    if not a.run:
        print(json.dumps(plan,indent=2));return 0
    if a.admission is None or not a.admission.is_file():
        raise SystemExit('actual target read denied: root registration/admission required')
    admission=json.loads(a.admission.read_text())
    if (admission.get('schema')!='e1_geographic_control_admission_v1' or
        admission.get('scope')!=ADMISSION_SCOPE or
        admission.get('implementation_sha256')!=digest(__file__) or
        admission.get('expected_source_sha256')!=e3.EXPECTED_SHA256 or
        admission.get('output')!=str(a.output)):
        raise SystemExit('actual target read denied: admission binding mismatch')
    helpers={'type_direction_transfer.py':digest(e1.__file__),
             'e3_feasibility_benchmark.py':digest(e3.__file__),
             'e3_matched_capacity.py':digest(m2.__file__)}
    if helpers!=EXPECTED_HELPERS: raise SystemExit('frozen helper source changed')
    registration={name:digest(ROOT/'v2'/name) for name in EXPECTED_REGISTRATION}
    if registration!=EXPECTED_REGISTRATION: raise SystemExit('E1 registration/checkpoint changed')
    if any(os.environ.get(k)!='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')):
        raise SystemExit('actual target read denied: one BLAS/OpenMP thread required')
    if any(x.is_symlink() or not x.is_file() or x.stat().st_size!=e3.EXPECTED_SIZES[x.name] for x in paths):
        raise SystemExit('source size/regularity mismatch')
    if 4*sum(x.stat().st_size for x in paths)>READ_CAP: raise SystemExit('source read forecast exceeds cap')
    from threadpoolctl import threadpool_limits
    a.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();cpu=time.process_time()
    before={x.name:(x.stat().st_size,x.stat().st_mtime_ns,x.stat().st_ino) for x in paths}
    resource.setrlimit(resource.RLIMIT_CPU,(CPU_CAP,CPU_CAP))
    with e1._RuntimeGuard(a.output,seconds=WALL_CAP),threadpool_limits(limits=1):
        pre={x.name:digest(x) for x in paths}
        if pre!=e3.EXPECTED_SHA256: raise SystemExit('source hash mismatch')
        xy,y,labels,categories,pop=e3.load_inputs(a.fields,a.membership)
        if len(y)!=23991 or len(categories)!=39: raise SystemExit('fixed population closure mismatch')
        result=diagnostic(xy,y,labels,categories)
        post={x.name:digest(x) for x in paths}
        after={x.name:(x.stat().st_size,x.stat().st_mtime_ns,x.stat().st_ino) for x in paths}
        if pre!=post or before!=after: raise SystemExit('source changed during computation')
        result.update(source_sha256=pre,population=pop,implementation_sha256=digest(__file__),
                      helper_sha256=helpers,source_stats_before=before,source_stats_after=after,
                      elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        raw=(json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode()
        if len(raw)>OUTPUT_CAP: raise SystemExit('output cap exceeded')
        dest=a.output/'result.json';dest.write_bytes(raw)
        if dest.stat().st_size>OUTPUT_CAP or digest(dest)!=hashlib.sha256(raw).hexdigest():
            raise SystemExit('output readback mismatch')
    print(json.dumps({'result':str(dest),'sha256':digest(dest),'bytes':len(raw)}))
    return 0


if __name__=='__main__': raise SystemExit(main())
