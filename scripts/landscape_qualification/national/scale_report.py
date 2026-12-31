#!/usr/bin/env python3
"""Step 13 complete-run H/Q scale report from retained full-coordinate moments.

This consumer opens numerical work only when invoked after the coordinator's
admission. It does not fit a model or alter the production moment bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np

from scale_moments import (Moments, SCALES_METRES, cell_key, equal_base_cell_mass,
                           equal_provider_base_support, merge_groups)
from scale_uncertainty import bootstrap_block_partitions

WORK = Path('/media/jubooz/DISK_1/landscape_step13_work_20261231')
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231')
SOURCES = ('google','mapillary_pano','mapillary_pano_ch','apple','commons','flickr',
           'mapillary_sequence','mapillary_expansion')
SLICES = {'H':slice(0,2048),'Q':slice(2048,2112)}
MAX_RSS_BYTES = 45*1024**3
MAX_OUTPUT_BYTES = 10*1024**2


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def _atomic_text(path: Path, value: str) -> None:
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,path)


def _guard() -> None:
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > MAX_RSS_BYTES:
        raise RuntimeError('Report process exceeded 45 GiB RSS guard')


def _check_complete(work: Path, evidence: Path) -> tuple[dict,dict,dict]:
    complete = json.loads((evidence/'run/complete.json').read_text())
    progress = json.loads((work/'progress.json').read_text())
    admitted = json.loads((evidence/'population/admitted_population.json').read_text())
    if (complete.get('complete') is not True or progress.get('next_shard') != 256 or
            complete.get('capture_count') != progress.get('global_n') or
            admitted.get('feature_access_admitted') is not True):
        raise RuntimeError('Complete, admitted 256-shard pass required')
    outputs = {Path(item['path']).name:item for item in complete['outputs']}
    expected = {'mean.npy','m2.npy','n.npy','groups.npz','progress.json','binding.json'}
    if set(outputs) != expected:
        raise RuntimeError('Complete receipt output set differs')
    for name in expected:
        item = outputs[name]
        path = work/name
        if item['path'] != str(path) or path.stat().st_size != item['bytes']:
            raise RuntimeError(f'Complete receipt path/size differs: {name}')
    binding = json.loads((work/'binding.json').read_text())
    if binding != complete['binding'] or binding['roster_sha256'] != admitted['eligible']['sha256']:
        raise RuntimeError('Frozen binding/admitted roster differs')
    if _sha(work/'progress.json') != outputs['progress.json']['sha256']:
        raise RuntimeError('Independent global progress receipt changed')
    return complete,progress,admitted


def _open_base(work: Path, complete: dict) -> tuple[dict,dict]:
    means = np.load(work/'mean.npy',mmap_mode='r')
    m2 = np.load(work/'m2.npy',mmap_mode='r')
    n = np.load(work/'n.npy',mmap_mode='r')
    with np.load(work/'groups.npz',allow_pickle=False) as z:
        if set(z.files) != {'key','expected_n'}:
            raise RuntimeError('Group-index members differ')
        encoded = z['key']
        expected_n = z['expected_n']
    if (means.dtype != np.float64 or m2.dtype != np.float64 or n.dtype != np.int64 or
            means.shape != m2.shape or means.ndim != 2 or means.shape[1] != 2112 or
            len(n) != len(encoded) or len(n) != len(expected_n) or
            not np.array_equal(n,expected_n) or np.any(n<=0)):
        raise RuntimeError('Full-coordinate group shape/count contract changed')
    key = encoded.astype(np.int64,copy=False)
    block = key%100_000_000
    temp = key//100_000_000
    source = temp%8
    temp //= 8
    col = temp%702
    row = temp//702
    if np.any((row<0)|(row>=456)|(col<0)|(col>=702)|(source<0)|(source>=8)):
        raise RuntimeError('Encoded 500 m geography/source out of bounds')
    rebuilt = ((row*702+col)*8+source)*100_000_000+block
    if not np.array_equal(rebuilt,key):
        raise RuntimeError('Group key decode/encode mismatch')
    base = {}
    for i in range(len(n)):
        base[(int(col[i]),int(row[i]),int(source[i]),int(block[i]))] = Moments(
            float(n[i]),means[i],m2[i])
    if len(base) != len(n) or len(base) != complete['group_count']:
        raise RuntimeError('Duplicate or missing decoded base groups')
    return base,{'group_count':len(n),'capture_count':int(np.sum(n,dtype=np.int64)),
                 'coordinate_count':means.shape[1], 'group_index_sha256':next(
                     x['sha256'] for x in complete['outputs'] if Path(x['path']).name=='groups.npz')}


def _roster_views(evidence: Path, admitted: dict, expected_captures: int) -> dict:
    path = evidence/'population/eligible.npz'
    binding = admitted['eligible']
    if path.stat().st_size != binding['bytes'] or binding['rows'] != expected_captures:
        raise RuntimeError('Admitted roster size/count differs')
    with np.load(path,allow_pickle=False) as z:
        if not {'capture_id','source_code','n_views'}.issubset(z.files):
            raise RuntimeError('Admitted roster view members missing')
        source = z['source_code']
        views = z['n_views']
        ids = z['capture_id']
    if len(ids) != expected_captures or len(source) != len(ids) or len(views) != len(ids):
        raise RuntimeError('Admitted roster row count differs')
    hist = {}
    for code,name in enumerate(SOURCES):
        values,counts = np.unique(views[source==code],return_counts=True)
        hist[name] = {'capture_count':int(np.sum(counts)),
                      'view_count_histogram':{str(int(v)):int(c) for v,c in zip(values,counts)}}
    if sum(v['capture_count'] for v in hist.values()) != expected_captures:
        raise RuntimeError('View histogram count differs from admitted population')
    return {'roster_sha256_from_admission':binding['sha256'],
            'roster_bytes_from_admission':binding['bytes'],
            'roster_rehash':'not repeated; complete producer and admitted population already bind identity',
            'by_source':hist}


def _merge_all(groups: dict) -> Moments:
    iterator = iter(groups.values())
    total = next(iterator)
    for part in iterator:
        total = total.merge(part)
    return total


def _partition(groups: dict, *, global_check: tuple[np.ndarray,np.ndarray,int] | None = None) -> dict:
    if not groups:
        raise ValueError('Empty scale partition')
    grand = _merge_all(groups)
    within = np.zeros(grand.mean.size,np.float64)
    between = np.zeros(grand.mean.size,np.float64)
    sizes = np.empty(len(groups),np.float64)
    for i,part in enumerate(groups.values()):
        within += part.m2
        offset = part.mean-grand.mean
        between += part.n*offset*offset
        sizes[i] = part.n
    total = within+between
    independent_drift = np.abs(grand.m2-total)
    largest_mean = max(float(np.max(np.abs(grand.mean))),1.0)
    allowance = np.maximum(1e-9*np.maximum(total,1.0),
                           8*grand.n*np.spacing(largest_mean)*np.sqrt(total/max(grand.n,1.0)))
    if not np.isfinite(total).all() or np.any(independent_drift>allowance):
        raise RuntimeError('Scale partition fails centered full-coordinate conservation')
    global_comparison = None
    if global_check is not None:
        global_mean,global_m2,global_n = global_check
        if grand.n != global_n:
            raise RuntimeError('Scale mass differs from independent global count')
        mean_difference = np.abs(grand.mean-global_mean)
        m2_difference = np.abs(total-global_m2)
        if (not np.allclose(grand.mean,global_mean,rtol=1e-10,atol=1e-10) or
                not np.allclose(total,global_m2,rtol=1e-10,atol=1e-8)):
            raise RuntimeError('Scale grand moments differ from independent label-free accumulator')
        global_comparison = {'max_abs_mean_difference':float(mean_difference.max()),
                             'max_abs_m2_difference':float(m2_difference.max()),
                             'independent_global_n':global_n}
    result = {'capture_mass':grand.n, 'cell_count':len(groups),
              'singleton_cell_count':int(np.count_nonzero(sizes==1)),
              'cell_size_quantiles_0_25_50_75_100':np.quantile(sizes,[0,.25,.5,.75,1]).tolist(),
              'max_abs_centered_merge_drift':float(independent_drift.max()),
              'independent_global_comparison':global_comparison, 'families':{}}
    for name,columns in SLICES.items():
        w = float(np.sum(within[columns],dtype=np.float64))
        b = float(np.sum(between[columns],dtype=np.float64))
        t = w+b
        per_coordinate_total = total[columns]
        positive = per_coordinate_total > 0
        shares = between[columns][positive]/per_coordinate_total[positive]
        result['families'][name] = {'within_trace':w,'between_trace':b,'total_trace':t,
            'within_over_total':w/t if t else None,'between_over_total':b/t if t else None,
            'coordinate_between_share_quartiles_0_25_50_75_100':np.quantile(shares,[0,.25,.5,.75,1]).tolist() if len(shares) else None,
            'positive_total_coordinates':int(np.count_nonzero(positive)),
            'zero_total_coordinates':int(np.count_nonzero(~positive)),
            'coordinate_count':columns.stop-columns.start}
    return result


def _weighted_random_reference(original: dict, weighted: dict, scale: int) -> dict:
    if set(weighted)-set(original):
        raise ValueError('Weighted sensitivity contains unknown base groups')
    cell_mass: dict[tuple,float] = {}
    cell_w2: dict[tuple,float] = {}
    for key,part in weighted.items():
        raw = original[key]
        factor = part.n/raw.n
        cell = cell_key(key,scale)
        cell_mass[cell] = cell_mass.get(cell,0.0)+part.n
        cell_w2[cell] = cell_w2.get(cell,0.0)+raw.n*factor*factor
    W = math.fsum(cell_mass.values())
    sumw2 = math.fsum(cell_w2.values())
    denominator = W-sumw2/W
    numerator = math.fsum(cell_w2[c]/cell_mass[c] for c in cell_mass)-sumw2/W
    return {'ratio_of_expected_between_to_expected_total':numerator/denominator if denominator>0 else None,
            'weight_mass':W,'sum_capture_weight_squared':sumw2,
            'cell_count':len(cell_mass),
            'meaning':'ratio of expected energies under exchangeable reassignment to fixed weights; not expected ratio or correction'}


def _source_curves(base: dict) -> dict:
    source_base: dict[int,dict] = {i:{} for i in range(8)}
    for key,part in base.items():
        source_base[key[2]][key] = part
    result = {}
    for code,name in enumerate(SOURCES):
        own = source_base[code]
        if not own:
            result[name] = {'capture_count':0,'scales':{}}
            continue
        scales = {}
        for scale in SCALES_METRES:
            cells = merge_groups(own,scale)
            part = _partition(cells)
            part['random_label_reference'] = ((len(cells)-1)/(part['capture_mass']-1)
                                               if part['capture_mass']>1 else None)
            scales[scale] = part
            del cells
            _guard()
        result[name] = {'capture_count':int(sum(v.n for v in own.values())),'scales':scales,
                        'support':'source-specific occupied cells; differing curves alone are not provider effects'}
    return result


def _variant(base: dict, weighted: dict, support: dict) -> dict:
    result = {'support':support,'scales':{}}
    for scale in SCALES_METRES:
        cells = merge_groups(weighted,scale)
        part = _partition(cells)
        raw_counts = {}
        for key in weighted:
            cell=cell_key(key,scale)
            raw_counts[cell]=raw_counts.get(cell,0.0)+base[key].n
        raw_sizes=np.asarray(list(raw_counts.values()))
        part['effective_cell_mass_quantiles_0_25_50_75_100']=part['cell_size_quantiles_0_25_50_75_100']
        part['cell_size_quantiles_0_25_50_75_100']=np.quantile(raw_sizes,[0,.25,.5,.75,1]).tolist()
        part['singleton_cell_count']=int(np.count_nonzero(raw_sizes==1))
        part['random_label_reference'] = _weighted_random_reference(base,weighted,scale)
        result['scales'][scale] = part
        del cells
        _guard()
    return result


def _write_figure(evidence: Path, results: dict) -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.asarray(SCALES_METRES)/1000
    fig,ax = plt.subplots(1,2,figsize=(10.2,4.2),sharey=True)
    for panel,family in zip(ax,('H','Q')):
        primary = [results['primary']['scales'][s]['families'][family]['between_over_total'] for s in SCALES_METRES]
        common = [results['common_google_apple']['scales'][s]['families'][family]['between_over_total'] for s in SCALES_METRES]
        density = [results['equal_base_cell_mass']['scales'][s]['families'][family]['between_over_total'] for s in SCALES_METRES]
        interval = [results['primary_bootstrap']['families'][s][family]['between_interval_2p5_97p5'] for s in SCALES_METRES]
        panel.plot(x,primary,'o-',label='Capture equal',color='#164a5f')
        panel.plot(x,common,'s--',label='Google/Apple, shared cells',color='#ad622e')
        panel.plot(x,density,'^:',label='Equal 500 m cell mass',color='#688047')
        panel.fill_between(x,[a[0] if a else np.nan for a in interval],
                           [a[1] if a else np.nan for a in interval],color='#164a5f',alpha=.14)
        panel.set_title('Content (H)' if family=='H' else 'Positional configuration (Q)')
        panel.set_xlabel('Geographic cell width (km)')
        panel.set_xticks(x)
        panel.grid(alpha=.2)
    ax[0].set_ylabel('Between-cell trace / total trace')
    ax[0].legend(fontsize=8,loc='best')
    fig.text(.5,.005,'Band: 199 conditional 5 km block resamples; coarse percentile tails. The 2 km and 5 km grids are not nested.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1))
    png=evidence/'scale_variation.png';svg=evidence/'scale_variation.svg'
    fig.savefig(png,dpi=170);fig.savefig(svg)
    plt.close(fig)
    return [png,svg]


def _markdown(results: dict) -> str:
    lines = ['# Frozen H/Q coefficient variation across geographic scales','',
             'Capture-equal primary population: '+str(results['population']['capture_count'])+
             ' admitted captures. H and Q ratios each use their own trace denominator; do not rank their numerical energies.',
             '', '| Cell width | H within / total | H between / total | Q within / total | Q between / total | Cells | Singletons |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for scale in SCALES_METRES:
        row=results['primary']['scales'][scale]
        h=row['families']['H'];q=row['families']['Q']
        lines.append(f"| {scale:,} m | {h['within_over_total']:.4f} | {h['between_over_total']:.4f} | "
                     f"{q['within_over_total']:.4f} | {q['between_over_total']:.4f} | "
                     f"{row['cell_count']:,} | {row['singleton_cell_count']:,} |")
    lines += ['', 'The shaded figure bands and JSON percentile ranges summarize 199 conditional 5 km block resamples; they are not independent confidence intervals. The 2.5% and 97.5% tails have coarse resolution with 199 draws.',
              '', 'The source-specific, common Google/Apple and equal-500 m-cell-mass curves have different explicit support or weights. They describe sensitivity to capture source mix and density. The random-label references are descriptive ratios of expected energies under fixed weights, not geography tests or corrections.',
              '', 'These October regional-atom model coefficients describe variation associated with photographed grid locations. They are not native DINOv3-7B embeddings or the new panorama operator. Within-cell variation includes direction, season and acquisition differences; capture view counts vary by source. The result does not estimate land-area prevalence, repeat-visit invariance or an isolated landscape-resolution limit.', '']
    return '\n'.join(lines)


def run(work: Path = WORK, evidence: Path = EVIDENCE) -> dict:
    if (evidence/'results.json').exists():
        raise RuntimeError('Results already published; refuse duplicate full-array report pass')
    started = time.monotonic()
    complete,progress,admitted = _check_complete(work,evidence)
    base,inventory = _open_base(work,complete)
    print(json.dumps({'phase':'moments_opened','groups':len(base),'seconds':time.monotonic()-started}),flush=True)
    if inventory['capture_count'] != complete['capture_count']:
        raise RuntimeError('Group capture count differs from completed pass')
    global_mean = np.asarray(progress['global_mean'],np.float64)
    global_m2 = np.asarray(progress['global_m2'],np.float64)
    if global_mean.shape != (2112,) or global_m2.shape != (2112,):
        raise RuntimeError('Independent global full-coordinate arrays differ')
    views = _roster_views(evidence,admitted,inventory['capture_count'])
    result = {'schema':'step13_scale_report/1',
              'population':{'capture_count':inventory['capture_count'],
                            'base_group_count':inventory['group_count'],
                            'admitted_status':admitted['status'],
                            'excluded_unique':admitted['excluded_unique'],
                            'source_code_names':SOURCES,
                            'model':complete['binding']['model'],
                            'coordinate_lineage':'October regional-atom model frozen affine theta; H 0:2048, Q 2048:2112',
                            'groups_index_sha256':inventory['group_index_sha256'],
                            'roster_sha256':views['roster_sha256_from_admission']},
              'view_counts':views,'primary':{'scales':{}},'source_specific':None,
              'common_google_apple':None,'equal_base_cell_mass':None,'primary_bootstrap':None,
              'methods':{'primary':'same admitted captures, each weight one, across all scales',
                         'global_check':'independent label-free global n/mean/M2 from progress.json',
                         'random_label_primary':'(K-1)/(N-1)',
                         'h_q_comparison':'separate within-block trace denominators; no H versus Q energy ranking'}}
    global_check = (global_mean,global_m2,int(progress['global_n']))
    for scale in SCALES_METRES:
        cells=merge_groups(base,scale)
        partition=_partition(cells,global_check=global_check)
        partition['random_label_reference'] = ((len(cells)-1)/(partition['capture_mass']-1)
                                                 if partition['capture_mass']>1 else None)
        result['primary']['scales'][scale]=partition
        print(json.dumps({'phase':'primary_scale','scale_m':scale,'seconds':time.monotonic()-started}),flush=True)
        del cells
        _guard()
    result['source_specific']=_source_curves(base)
    print(json.dumps({'phase':'source_curves_complete','seconds':time.monotonic()-started}),flush=True)
    balanced,support=equal_provider_base_support(base,(0,3),2)
    support['provider_names']=['google','apple']
    support['overlap_capture_loss_from_primary']=inventory['capture_count']-support['raw_capture_count']
    result['common_google_apple']=_variant(base,balanced,support)
    print(json.dumps({'phase':'common_support_complete','seconds':time.monotonic()-started}),flush=True)
    del balanced
    _guard()
    density,density_support=equal_base_cell_mass(base)
    result['equal_base_cell_mass']=_variant(base,density,density_support)
    print(json.dumps({'phase':'density_sensitivity_complete','seconds':time.monotonic()-started}),flush=True)
    del density
    _guard()
    boot=bootstrap_block_partitions(base,SLICES,replicates=199,seed=20261231)
    print(json.dumps({'phase':'bootstrap_complete','seconds':time.monotonic()-started}),flush=True)
    for scale in SCALES_METRES:
        for family in SLICES:
            primary=result['primary']['scales'][scale]['families'][family]
            observed=boot['families'][scale][family]['observed']
            for field in ('within_trace','between_trace','total_trace'):
                if not np.isclose(primary[field],observed[field],rtol=1e-10,atol=1e-8):
                    raise RuntimeError('Bootstrap observed energy differs from primary partition')
    counts=np.asarray(boot.pop('draw_counts'),dtype=np.int16)
    boot['draw_counts_sha256_int16_row_major']=hashlib.sha256(counts.tobytes()).hexdigest()
    boot['draw_count_shape']=list(counts.shape)
    boot['draw_counts_retention']='regenerate from seed and ordered block_ids; full matrix omitted from report size cap'
    result['primary_bootstrap']=boot
    result['resources']={'elapsed_seconds':time.monotonic()-started,
                         'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         'numeric_work_storage':'existing full-coordinate read-only memmaps; no new national tensor'}
    figures=_write_figure(evidence,result)
    markdown=evidence/'scale_variation.md'
    _atomic_text(markdown,_markdown(result))
    _atomic_text(evidence/'results.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    outputs=[evidence/'results.json',markdown,*figures]
    size=sum(p.stat().st_size for p in outputs)
    if size > MAX_OUTPUT_BYTES:
        raise RuntimeError('Report outputs exceed 10 MiB coordinator admission')
    print(json.dumps({'status':'complete','capture_count':inventory['capture_count'],
                      'output_bytes':size,'seconds':time.monotonic()-started}))
    return result


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=WORK)
    ap.add_argument('--evidence',type=Path,default=EVIDENCE)
    args=ap.parse_args()
    run(args.work,args.evidence)


if __name__=='__main__':
    main()
