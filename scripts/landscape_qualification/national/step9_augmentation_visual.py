#!/usr/bin/env python3
"""Finite, saved-array Step 9 two-ring visual augmentation screen.

All comparisons are descriptive on the exposed twelve quartets. No model is
fitted and no phase, metric, or threshold is selected from the outcomes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

OLD = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_crop_phase_20261230/run/sets')
NEW = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_augmentation_20261230/run/sets')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_augmentation_20261230/visual')
DERIVED = OUT / 'derived_moments'
PHASES = (0, 225, 450, 675)
FAMILIES = ('dense', 'national_sparse', 'cls_raw_L12', 'cls_conditional_L12',
            'cls_raw_L18', 'cls_conditional_L18')
METRICS = ('content', 'vertical1', 'vertical2', 'K2', 'K3')


def location(q: int, width: int, phase: int, capture: int) -> Path:
    root = NEW if phase == 675 else OLD
    return root / f'q{q:02d}_w{width}_p{phase:03d}' / f'c{capture}'


def moment_path(q: int, width: int, phase: int, capture: int) -> Path:
    if phase == 675:
        return DERIVED / f'q{q:02d}_w{width}_p675' / f'c{capture}.npz'
    return location(q,width,phase,capture) / 'moments.npz'


def preflight(mode: str) -> dict:
    phases = PHASES if mode == 'full' else PHASES[:3]
    missing = []
    bytes_total = 0
    bindings={}
    for q in range(12):
        for width in (512, 1024):
            for phase in phases:
                for capture in range(4):
                    base = location(q, width, phase, capture)
                    for name in ('visual.npz', 'receipt.json'):
                        path = base / name
                        if not path.is_file():
                            missing.append(str(path))
                        else:
                            bytes_total += path.stat().st_size
                    receipt=base/'receipt.json'
                    if receipt.is_file():
                        info=json.loads(receipt.read_text())
                        if info.get('status')!='complete' or info.get('set_id')!=base.parent.name:
                            raise ValueError(f'Incomplete or mismatched receipt: {receipt}')
                        identity=(q,width,capture)
                        if identity in bindings and bindings[identity]!=info.get('capture_key'):
                            raise ValueError(f'Capture identity differs across phases: {receipt}')
                        bindings[identity]=info.get('capture_key')
                    mp=moment_path(q,width,phase,capture)
                    if not mp.is_file() and phase != 675:
                        missing.append(str(mp))
                    elif mp.is_file():
                        bytes_total += mp.stat().st_size
    return {'mode': mode, 'expected_captures': 12*2*len(phases)*4,
            'missing_count': len(missing), 'missing_first': missing[:12],
            'input_bytes': bytes_total,'bound_capture_identities':len(bindings)}


_KERNEL_CACHE: dict[tuple[int,int,str],tuple[np.ndarray,np.ndarray,float]] = {}
_MEAN_CACHE: dict[tuple[int,...],tuple[tuple[np.ndarray,...],np.ndarray]] = {}


def mean_moments(items: tuple[np.ndarray,...]) -> np.ndarray:
    if len(items)==1:
        return items[0]
    key=tuple(id(a) for a in items)
    cached=_MEAN_CACHE.get(key)
    if cached is not None:
        return cached[1]
    value=np.mean(np.stack(items),axis=0)
    _MEAN_CACHE[key]=(items,value)
    return value


def kernel(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    key=(id(a),id(b),metric)
    cached=_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[2]
    value=_kernel_uncached(a,b,metric)
    _KERNEL_CACHE[key]=(a,b,value)
    return value


def _kernel_uncached(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    if a.shape != b.shape:
        raise ValueError('Moment dimensions differ')
    if metric in ('content', 'vertical1', 'vertical2'):
        ell = {'content': 0, 'vertical1': 1, 'vertical2': 2}[metric]
        return float(np.vdot(a[:, ell, 0], b[:, ell, 0]).real)
    c1 = np.vdot(a[:, :, 1].ravel(), b[:, :, 1].ravel())
    c2 = np.vdot(a[:, :, 2].ravel(), b[:, :, 2].ravel())
    if metric == 'K2':
        return float(abs(c1)**2 + abs(c2)**2)
    if metric == 'K3':
        return float((c1*c1*np.conj(c2)).real)
    raise ValueError(metric)


def representation(x: tuple[np.ndarray, ...], y: tuple[np.ndarray, ...],
                   metric: str, strategy: str) -> dict:
    """A averages positioned moments; B averages invariant feature maps.

    For B, <mean phi(x_i),mean phi(y_j)> sums every i,j cross kernel. This is
    never replaced with a mean of pairwise squared distances.
    """
    if len(x) != len(y) or not x:
        raise ValueError('Unequal or empty ensembles')
    if strategy == 'positioned_mean':
        ax = mean_moments(x)
        by = mean_moments(y)
        aa, bb, ab = kernel(ax, ax, metric), kernel(by, by, metric), kernel(ax, by, metric)
    elif strategy == 'invariant_feature_mean':
        n = len(x)
        aa = sum(kernel(a,b,metric) for a in x for b in x)/(n*n)
        bb = sum(kernel(a,b,metric) for a in y for b in y)/(n*n)
        ab = sum(kernel(a,b,metric) for a in x for b in y)/(n*n)
    else:
        raise ValueError(strategy)
    distance = aa+bb-2*ab
    tol = 1e-8*max(1,abs(aa),abs(bb),abs(ab))
    if distance < -tol:
        raise ValueError(f'Negative induced distance {metric}: {distance}')
    return {'distance_squared': float(max(distance,0)), 'self_a': float(aa),
            'self_b': float(bb), 'cross': float(ab),
            'norm_a': math.sqrt(max(aa,0)), 'norm_b': math.sqrt(max(bb,0))}


def scales(path: Path, band: str, support: str, family: str) -> float:
    """Zero-field support has a full declared-band denominator.

    Saved exterior moments instead divide by observed area. Their separate
    observed-normalized analysis remains a sensitivity, not a support match.
    """
    if support != 'exterior':
        return 1.0
    from step9_crop_phase import BAND, SENSITIVITY_BAND, band_area, ray_grid
    phase = int(path.parent.name.split('_p')[-1]) / 10
    band_angle = BAND if band == 'primary' else SENSITIVITY_BAND
    with np.load(path/'visual.npz', allow_pickle=False) as z:
        if family in ('dense','national_sparse'):
            mask = z['E'].reshape(-1)
            n = 8
        else:
            mask = z['support33'].reshape(-1) >= .5
            n = 33
    # A 45-degree rotation of the base grid gives the exact 67.5-degree rays;
    # the cell solid angles are unchanged by this rotation.
    base_phase = phase if phase <= 45 else phase-45
    area = ray_grid(n, base_phase, band_angle)[2]
    return float(area[mask].sum()/band_area(band_angle))


def derive_new_moments() -> dict:
    """Derive 67.5-degree moments from saved visual arrays in exclusive evidence."""
    from step9_crop_phase import BAND, SENSITIVITY_BAND, band_area
    import step9_crop_phase as base
    base.PHASES = (0.0,22.5,45.0,67.5)
    base.ray_grid.cache_clear()
    created=0
    for q in range(12):
      for width in (512,1024):
       for capture in range(4):
        out=moment_path(q,width,675,capture)
        if out.is_file():
            continue
        source=location(q,width,675,capture)/'visual.npz'
        if not source.is_file():
            raise FileNotFoundError(source)
        with np.load(source,allow_pickle=False) as z:
            visual={key:z[key] for key in z.files}
        mask=visual['E'].reshape(256)
        support=visual['support33'].reshape(4*1089)>=.5
        result={}
        for band_name,band in (('primary',BAND),('inner25',SENSITIVITY_BAND)):
          for support_name,regional_mask,patch_mask in (
              ('exterior',mask,support),
              ('unmasked_geometry',np.ones(256,bool),np.ones(4*1089,bool))):
            if base.ray_grid(8,67.5,band)[2][regional_mask].sum()>0:
                result[f'{band_name}_{support_name}_dense']=base.dense_moments(
                    visual['regional_dense'].reshape(256,1024),regional_mask,8,67.5,band)
                result[f'{band_name}_{support_name}_national_sparse']=base.sparse_moments(
                    visual['national_ids'],visual['national_values'],regional_mask,67.5,band=band)
            if base.ray_grid(33,67.5,band)[2][patch_mask].sum()>0:
                for layer in (12,18):
                    for form in ('raw','conditional'):
                        key=f'cls_{form}_L{layer}'
                        result[f'{band_name}_{support_name}_{key}']=base.dense_moments(
                            visual[key].reshape(4*1089,1),patch_mask,33,67.5,band)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**result)
        os.replace(tmp,out)
        created+=1
    return {'created':created,'derived_root':str(DERIVED)}


def arrays(q: int, width: int, phases: tuple[int,...], band: str,
           support: str, family: str) -> tuple[dict, dict]:
    result, coverage = {}, {}
    name = f'{band}_{support}_{family}'
    for phase in phases:
        for capture in range(4):
            path = location(q,width,phase,capture)
            with np.load(moment_path(q,width,phase,capture),allow_pickle=False) as z:
                if name not in z:
                    raise ValueError(f'Missing moment {name}: {path}')
                value = z[name].copy()
            if value.ndim != 3 or value.shape[1:] != (3,3) or not np.isfinite(value).all():
                raise ValueError(f'Invalid moment {name}: {path}')
            result[phase,capture] = value
            coverage[phase,capture] = scales(path,band,support,family)
    return result, coverage


def contrasts(reps: dict[int,tuple[np.ndarray,...]], metric: str,
              strategy: str) -> dict:
    cache = {}
    def d(i,j):
        pair = (min(i,j),max(i,j))
        if pair not in cache:
            cache[pair] = representation(reps[i],reps[j],metric,strategy)
        return cache[pair]['distance_squared']
    repeat = (d(0,1)+d(2,3))/2
    between = (d(0,2)+d(0,3)+d(1,2)+d(1,3))/4
    same_month = (d(0,2)+d(1,3))/2
    # Polarization of squared distances is a descriptive two-place/two-visit
    # contrast of the same representation, not an inferential variance estimate.
    polarized = (d(0,3)+d(1,2)-d(0,1)-d(2,3))/2
    return {'repeat_mean_squared':repeat,'between_place_mean_squared':between,
            'same_month_between_place_mean_squared':same_month,
            'polarized_place_contrast':polarized,
            'pair_terms':{f'{i}{j}':cache[i,j]
                          for i in range(4) for j in range(i+1,4)}}


def synthetic_controls() -> dict:
    # Four equally weighted directional samples. Moving a value by one slot
    # retains its feature multiset but changes angular arrangement.
    def mom(values):
        from panorama_geometry import spherical_moments
        phi=np.array([0,math.pi/2,math.pi,3*math.pi/2])
        return spherical_moments(phi,np.zeros(4),np.ones(4),
                                 np.array(values,float)[:,None],
                                 max_elevation_order=2,max_azimuth_order=2,
                                 declared_area=4).values
    a=mom([1,2,3,4]); moved=mom([1,3,2,4])
    rotated=mom([4,1,2,3])
    yaw = a.copy()
    for m in range(3):
        yaw[:,:,m] *= np.exp(-1j*m*.37)
    controls = {'same_multiset_nonrotation':{m:representation((a,),(moved,),m,'positioned_mean')['distance_squared']
                                            for m in METRICS},
                'quarter_turn_rotation':{m:representation((a,),(rotated,),m,'positioned_mean')['distance_squared']
                                         for m in ('K2','K3')},
                'common_yaw':{m:representation((a,),(yaw,),m,'positioned_mean')['distance_squared']
                              for m in ('K2','K3')}}
    x=(mom([0,0,0,0]),mom([2,2,2,2]))
    y=(mom([1,1,1,1]),mom([1,1,1,1]))
    exact=representation(x,y,'content','invariant_feature_mean')['distance_squared']
    naive=np.mean([representation((u,),(v,),'content','positioned_mean')['distance_squared']
                   for u in x for v in y])
    controls['feature_mean_vs_naive_pair_distance']={'exact':exact,'naive':float(naive)}
    if not controls['same_multiset_nonrotation']['K2']>0 or not controls['same_multiset_nonrotation']['K3']>0:
        raise ValueError('Arrangement control failed')
    if any(abs(controls['common_yaw'][m])>1e-8 for m in ('K2','K3')):
        raise ValueError('Common yaw control failed')
    if abs(exact-naive)<1e-8:
        raise ValueError('Feature-mean control failed')
    return controls


def saved_arrangement_control(mode: str) -> dict:
    """Fixed face swap on saved unmasked values, with original ray geometry."""
    import step9_crop_phase as base
    base.PHASES=(0.0,22.5,45.0,67.5)
    base.ray_grid.cache_clear()
    perm=np.array([0,2,1,3])
    phases=PHASES if mode=='full' else PHASES[:3]
    ensembles={'A':(0,450),'B':(225,675)} if mode=='full' else {'A':(0,450),'B_shared':(225,450)}
    rows=[]
    for width in (512,1024):
      for capture in range(4):
       originals={}; changed={}
       for phase in phases:
        path=location(0,width,phase,capture)
        with np.load(path/'visual.npz',allow_pickle=False) as z:
            v={k:z[k] for k in z.files}
        with np.load(moment_path(0,width,phase,capture),allow_pickle=False) as z:
            originals[phase]={f:z[f'primary_unmasked_geometry_{f}'].copy() for f in FAMILIES}
        dense=v['regional_dense'][perm].reshape(256,1024)
        ids=v['national_ids'][perm]
        values=v['national_values'][perm]
        changed[phase]={
            'dense':base.dense_moments(dense,np.ones(256,bool),8,phase/10),
            'national_sparse':base.sparse_moments(ids,values,np.ones(256,bool),phase/10)}
        for f in FAMILIES[2:]:
            field=v[f][perm].reshape(4*1089,1)
            changed[phase][f]=base.dense_moments(field,np.ones(4*1089,bool),33,phase/10)
       for ensemble,member in ensembles.items():
        for family in FAMILIES:
         x=tuple(originals[p][family] for p in member)
         y=tuple(changed[p][family] for p in member)
         for strategy in ('positioned_mean','invariant_feature_mean'):
          results={metric:representation(x,y,metric,strategy)['distance_squared']
                   for metric in ('content','K2','K3')}
          rows.append({'width':width,'capture':capture,'ensemble':ensemble,
                       'family':family,'strategy':strategy,**results})
    return {'scope':'q0, all four captures and both widths; fixed [0,2,1,3] face permutation; unmasked values only',
            'rows':rows,'row_count':len(rows),
            'positive_K2_count':sum(r['K2']>1e-10 for r in rows),
            'positive_K3_count':sum(r['K3']>1e-10 for r in rows),
            'max_content_distance':max(r['content'] for r in rows)}


def analyze(mode: str) -> dict:
    check=preflight(mode)
    if check['missing_count']:
        raise FileNotFoundError(json.dumps(check))
    derived=derive_new_moments() if mode=='full' else None
    t0=time.monotonic()
    io0=process_io()
    controls=synthetic_controls()
    controls['saved_feature_arrangement']=saved_arrangement_control(mode)
    comparisons = {'development_shared': ((0,450),(225,450)),
                   'baseline_low': ((0,),(225,))} if mode=='development' else {
                       'balanced': ((0,450),(225,675)),
                       'baseline_low': ((0,),(225,)),
                       'baseline_high': ((450,),(675,))}
    phases=PHASES[:3] if mode=='development' else PHASES
    rows=[]
    for q in range(12):
      for width in (512,1024):
       for band in ('primary','inner25'):
        for support in ('unmasked_geometry','exterior'):
         for family in FAMILIES:
          values, coverage=arrays(q,width,phases,band,support,family)
          for definition, zero_field in (('full_band_zero_field',True),('observed_normalized',False)):
           if support=='unmasked_geometry' and not zero_field:
               continue
           scaled={key:value*coverage[key] if zero_field else value for key,value in values.items()}
           for comparison,(pa,pb) in comparisons.items():
            for strategy in ('positioned_mean','invariant_feature_mean'):
             reps={ci:tuple(scaled[p,ci] for p in pa) for ci in range(4)}
             repb={ci:tuple(scaled[p,ci] for p in pb) for ci in range(4)}
             for metric in METRICS:
              _KERNEL_CACHE.clear()
              _MEAN_CACHE.clear()
              crop=[representation(reps[ci],repb[ci],metric,strategy) for ci in range(4)]
              ca=contrasts(reps,metric,strategy)
              cb=contrasts(repb,metric,strategy)
              assignments={'A':reps,'B':repb}
              ref_terms={f'{ci}{cj}_{left}{right}':representation(
                  assignments[left][ci],assignments[right][cj],metric,strategy)
                  for ci,cj in ((0,2),(1,3))
                  for left in ('A','B') for right in ('A','B')}
              ref=float(np.mean([term['distance_squared'] for term in ref_terms.values()]))
              grand_polarized=[]
              for left in ('A','B'):
               for right in ('A','B'):
                left_reps,right_reps=assignments[left],assignments[right]
                d03=representation(left_reps[0],right_reps[3],metric,strategy)['distance_squared']
                d21=representation(left_reps[2],right_reps[1],metric,strategy)['distance_squared']
                d01=representation(left_reps[0],right_reps[1],metric,strategy)['distance_squared']
                d23=representation(left_reps[2],right_reps[3],metric,strategy)['distance_squared']
                grand_polarized.append((d03+d21-d01-d23)/2)
              cropmean=float(np.mean([r['distance_squared'] for r in crop]))
              rows.append({'quartet':q,'width':width,'band':band,'support':support,
                           'support_treatment':definition,'family':family,
                           'comparison':comparison,'phases_a':list(pa),'phases_b':list(pb),
                           'strategy':strategy,'metric':metric,
                           'crop_mean_squared':cropmean,'crop_per_capture':crop,
                           'between_place_reference_mean_squared':ref,
                           'between_place_reference_terms_squared':ref_terms,
                           'crop_to_reference':cropmean/ref if ref>0 else None,
                           'A':ca,'B':cb,
                           'grand_polarized_place_contrast':float(np.mean(grand_polarized)),
                           'grand_polarized_assignment_terms':grand_polarized,
                           'coverage_a_mean':float(np.mean([coverage[p,ci] for p in pa for ci in range(4)])),
                           'coverage_b_mean':float(np.mean([coverage[p,ci] for p in pb for ci in range(4)])),
                           'coverage_a_range':[float(min(coverage[p,ci] for p in pa for ci in range(4))),
                                               float(max(coverage[p,ci] for p in pa for ci in range(4)))],
                           'coverage_b_range':[float(min(coverage[p,ci] for p in pb for ci in range(4))),
                                               float(max(coverage[p,ci] for p in pb for ci in range(4)))]})
    io1=process_io()
    return {'schema':'step9_augmentation_visual/1','mode':mode,'scope':'exposed development panel; descriptive only',
            'input_preflight':check,'derived':derived,'controls':controls,'rows':rows,'row_count':len(rows),
            'elapsed_seconds':time.monotonic()-t0,
            'process_io_delta_bytes':{k:io1[k]-io0[k] for k in io0},
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'interpretation_limits':['All four rings observe the same source panoramas.',
              'Development ensembles share a 45-degree ring and have unequal crop-center changes.',
              'Unknown original headings prevent physical alignment of nominal offsets across visits.',
              'Zero-field exterior moments retain missing support as zero without re-normalization; observed-normalized moments are separate sensitivity.',
              'No independent-N or confidence interval follows from the twelve exposed quartets.']}


def process_io() -> dict:
    values={}
    for line in Path('/proc/self/io').read_text().splitlines():
        key,number=line.split(':',1)
        if key in ('rchar','read_bytes','wchar','write_bytes'):
            values[key]=int(number.strip())
    return values


def summarize_existing(data: dict) -> dict:
    groups=defaultdict(list)
    fields=('width','band','support','support_treatment','family','comparison','strategy','metric')
    for row in data['rows']:
        groups[tuple(row[f] for f in fields)].append(row)
    output=[]
    for key,items in sorted(groups.items()):
        if len(items)!=12 or len({r['quartet'] for r in items})!=12:
            raise ValueError(f'Incomplete quartet aggregate {key}')
        crop=sum(r['crop_mean_squared'] for r in items)
        reference=sum(r['between_place_reference_mean_squared'] for r in items)
        output.append({**dict(zip(fields,key)),'quartets':12,
                       'crop_sum_squared':crop,'reference_sum_squared':reference,
                       'crop_to_reference_ratio_of_sums':crop/reference if reference>0 else None,
                       'crop_quartet_range_squared':[min(r['crop_mean_squared'] for r in items),
                                                     max(r['crop_mean_squared'] for r in items)],
                       'repeat_A_mean_squared':float(np.mean([r['A']['repeat_mean_squared'] for r in items])),
                       'repeat_B_mean_squared':float(np.mean([r['B']['repeat_mean_squared'] for r in items])),
                       'grand_polarized_place_contrast_mean':float(np.mean(
                           [r['grand_polarized_place_contrast'] for r in items])),
                       'coverage_A_mean':float(np.mean([r['coverage_a_mean'] for r in items])),
                       'coverage_B_mean':float(np.mean([r['coverage_b_mean'] for r in items]))})
    return {'schema':'step9_augmentation_visual_summary/1','mode':data['mode'],
            'weighting':'Equal weight per exposed quartet; ratios of sums; descriptive only.',
            'aggregates':output,'aggregate_count':len(output)}


def compact_existing(data: dict) -> dict:
    if data['mode']!='full':
        raise ValueError('Compact balanced comparison requires all four phases')
    fields=('width','band','support','support_treatment','family','strategy','metric')
    groups=defaultdict(dict)
    for row in data['rows']:
        key=tuple(row[f] for f in fields)
        ident=(row['quartet'],row['comparison'])
        if ident in groups[key]:
            raise ValueError(f'Duplicate compact input {key} {ident}')
        groups[key][ident]=row
    output=[]
    for key,rows in sorted(groups.items()):
        if len(rows)!=36:
            raise ValueError(f'Incomplete compact input {key}')
        result=dict(zip(fields,key))
        for name,comparisons in (('balanced',('balanced',)),
                                 ('two_baselines_combined',('baseline_low','baseline_high'))):
            selected=[rows[q,c] for q in range(12) for c in comparisons]
            crop=sum(r['crop_mean_squared'] for r in selected)
            reference=sum(r['between_place_reference_mean_squared'] for r in selected)
            place=sum(r['grand_polarized_place_contrast'] for r in selected)
            repeat=sum((r['A']['repeat_mean_squared']+r['B']['repeat_mean_squared'])/2
                       for r in selected)
            per_quartet=[float(np.mean([rows[q,c]['grand_polarized_place_contrast']
                                       for c in comparisons])) for q in range(12)]
            result[name]={'crop_mean_squared':crop/len(selected),
                          'reference_mean_squared':reference/len(selected),
                          'repeat_mean_squared':repeat/len(selected),
                          'grand_polarized_place_contrast_mean':place/len(selected),
                          'crop_to_reference_ratio_of_sums':crop/reference if reference>0 else None,
                          'grand_place_contrast_to_reference_ratio_of_sums':place/reference if reference>0 else None,
                          'place_contrast_positive_quartets':sum(v>0 for v in per_quartet),
                          'place_contrast_zero_quartets':sum(v==0 for v in per_quartet),
                          'place_contrast_negative_quartets':sum(v<0 for v in per_quartet),
                          'assignment_reference_terms_per_quartet':8*len(comparisons)}
        output.append(result)
    return {'schema':'step9_augmentation_visual_compact/1','scope':'Descriptive twelve-quartet panel; all metrics and channels retained.',
            'baseline_rule':'Equal weight for 0 versus 22.5 and 45 versus 67.5; each reference recomputed from all eight role/assignment terms.',
            'aggregation':'Equal quartet and baseline weight; ratio of sums; signs counted after averaging the two baseline contrasts within quartet.',
            'rows':output,'row_count':len(output)}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('development','full'),required=True)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--summarize-existing',action='store_true')
    p.add_argument('--compact-existing',action='store_true')
    args=p.parse_args()
    if args.preflight:
        print(json.dumps(preflight(args.mode),indent=2));return
    if args.summarize_existing:
        source=OUT/f'{args.mode}.json'
        data=json.loads(source.read_text())
        result=summarize_existing(data)
        path=OUT/f'{args.mode}_summary.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        os.replace(tmp,path)
        print(json.dumps({'output':str(path),'aggregates':result['aggregate_count']}))
        return
    if args.compact_existing:
        data=json.loads((OUT/f'{args.mode}.json').read_text())
        result=compact_existing(data)
        path=OUT/f'{args.mode}_compact.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        os.replace(tmp,path)
        print(json.dumps({'output':str(path),'rows':result['row_count']}))
        return
    data=analyze(args.mode)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'{args.mode}.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    os.replace(tmp,path)
    print(json.dumps({'output':str(path),'rows':data['row_count'],'elapsed_seconds':data['elapsed_seconds']}))


if __name__=='__main__':
    main()
