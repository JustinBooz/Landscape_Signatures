#!/usr/bin/env python3
"""Report the admitted native dense Task 13 scale companion from retained moments.

This is a read-only numerical consumer. Run it only after all three native
producer complete receipts and the coordinator's report admission are present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time

import numpy as np

import scale_report as sr
from scale_moments import Moments, SCALES_METRES, equal_base_cell_mass, equal_provider_base_support, merge_groups
from scale_uncertainty import bootstrap_block_partitions

E = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_remaining_families_20261231')
H = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231/results.json')
WORK = Path('/media/jubooz/DISK_1/landscape_native_scale_work_20261231')
ASSETS = Path('/home/jubooz/landscape_signatures/v2/assets')
VARIANTS = ('7b_v2', 'aim_v2', 'vjepa2_v2')
DIMENSIONS = {'7b_v2':4096, 'aim_v2':4096, 'vjepa2_v2':1664}
MAX_RSS = 60 * 1024**3
MAX_OUTPUT = 10 * 1024**2


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def stamp(path: Path) -> dict:
    s=path.stat()
    return dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns,dev=s.st_dev,ino=s.st_ino)


def guard() -> None:
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 >= MAX_RSS:
        raise MemoryError('Native report exceeded 60 GiB process peak RSS')


def decode_old_key(key: int) -> tuple[int,int,int,int]:
    block = key % 100_000_000
    temp = key // 100_000_000
    source = temp % 8
    temp //= 8
    col = temp % 702
    row = temp // 702
    if not (0 <= row < 456 and 0 <= col < 702 and 0 <= source < 8):
        raise ValueError('Native base key geography/source is out of bounds')
    if ((row*702+col)*8+source)*100_000_000+block != key:
        raise ValueError('Native base key does not round-trip')
    return int(col),int(row),int(source),int(block)


def collapse_flag_groups(keys: np.ndarray, n: np.ndarray, mean: np.ndarray,
                         m2: np.ndarray) -> tuple[dict,dict]:
    """Merge single/multiview moments by exact old base key; keep flag-1 alone."""
    if (keys.ndim != 1 or n.shape != keys.shape or mean.shape != m2.shape or
            mean.ndim != 2 or mean.shape[0] != len(keys) or np.any(n <= 0) or
            np.any(np.diff(keys) <= 0)):
        raise ValueError('Native group array shape/order/count differs')
    all_groups: dict[tuple,Moments] = {}
    single_groups: dict[tuple,Moments] = {}
    for i, encoded in enumerate(keys):
        flag = int(encoded % 2)
        key = decode_old_key(int(encoded // 2))
        part = Moments(float(n[i]),mean[i],m2[i])
        if flag == 1:
            if key in single_groups:
                raise ValueError('Duplicate single-view native base key')
            single_groups[key] = part
        if key in all_groups:
            all_groups[key] = all_groups[key].merge(part)
        else:
            all_groups[key] = part
    if not single_groups or not all_groups:
        raise ValueError('Native primary or single-view population is empty')
    return all_groups,single_groups


def check_complete(variant: str, work: Path, evidence: Path, mapping_sha: str,
                   binding_sha: str, protocol_sha: str) -> tuple[dict,dict]:
    complete_path=evidence/'native_run'/variant/'complete.json'
    complete=json.loads(complete_path.read_text())
    progress=json.loads((work/'progress.json').read_text())
    binding=json.loads((work/'binding.json').read_text())
    if (complete.get('complete') is not True or complete.get('variant') != variant or
            complete.get('captures') != 2_829_796 or complete.get('views') != 5_047_131 or
            progress.get('global_n') != 2_829_796 or binding.get('variant') != variant or
            binding.get('mapping_sha256') != mapping_sha or
            binding.get('source_binding_sha256') != binding_sha or
            binding.get('protocol_sha256') != protocol_sha):
        raise ValueError(f'{variant}: complete producer/population binding differs')
    expected={'mean.npy','m2.npy','n.npy','groups.npz','progress.json','binding.json'}
    outputs={Path(x['path']).name:x for x in complete['outputs']}
    if set(outputs)!=expected:
        raise ValueError(f'{variant}: complete output set differs')
    verified_bytes=0
    for name in expected:
        item=outputs[name]
        path=work/name
        if item['path']!=str(path) or path.stat().st_size!=item['bytes']:
            raise ValueError(f'{variant}: complete output stat differs: {name}')
        if sha(path)!=item['sha256']:
            raise ValueError(f'{variant}: complete output digest differs: {name}')
        verified_bytes+=item['bytes']
    if progress.get('next_batch') != (2_829_796+8191)//8192:
        raise ValueError(f'{variant}: incomplete producer batch count')
    if complete['source_stat_before_after'] != binding['source_stat']:
        raise ValueError(f'{variant}: producer source stat changed')
    complete['report_verified_output_bytes']=verified_bytes
    return complete,progress


def open_groups(variant: str, work: Path, complete: dict) -> tuple[dict,dict,dict]:
    mean=np.load(work/'mean.npy',mmap_mode='r')
    m2=np.load(work/'m2.npy',mmap_mode='r')
    n=np.load(work/'n.npy',mmap_mode='r')
    with np.load(work/'groups.npz',allow_pickle=False) as z:
        if set(z.files)!={'key','expected_n'}:
            raise ValueError(f'{variant}: group index members differ')
        key=z['key']
        expected=z['expected_n']
    dim=DIMENSIONS[variant]
    if (mean.dtype!=np.float64 or m2.dtype!=np.float64 or n.dtype!=np.int64 or
            key.dtype!=np.int64 or mean.shape!=m2.shape or mean.ndim!=2 or
            mean.shape!=(complete['groups'],dim) or n.shape!=key.shape or
            not np.array_equal(n,expected) or int(n.sum())!=complete['captures']):
        raise ValueError(f'{variant}: native group shape/count differs')
    base,single=collapse_flag_groups(key,n,mean,m2)
    return base,single,{'raw_group_count':len(key),'collapsed_group_count':len(base),
                        'single_group_count':len(single),'group_index_sha256':next(
                            x['sha256'] for x in complete['outputs'] if Path(x['path']).name=='groups.npz')}


def source_counts(groups: dict) -> dict:
    out={str(i):0 for i in range(8)}
    for key,part in groups.items():
        out[str(key[2])]+=int(part.n)
    return out


def curve(base: dict, *, global_check=None) -> dict:
    result={'scales':{}}
    for scale in SCALES_METRES:
        cells=merge_groups(base,scale)
        part=sr._partition(cells,global_check=global_check)
        part['random_label_reference']=(len(cells)-1)/(part['capture_mass']-1) if part['capture_mass']>1 else None
        result['scales'][scale]=part
        del cells
        guard()
    result['B_5km_over_B_500m']=coarse_between_ratio(result)
    return result


def coarse_between_ratio(result: dict) -> float | None:
    fine=result['scales'][500]['families']['native']['between_trace']
    coarse=result['scales'][5000]['families']['native']['between_trace']
    return coarse/fine if fine>0 else None


def compare_h_support(model: dict, h: dict) -> None:
    if model['population']['capture_count']!=h['population']['capture_count']:
        raise ValueError('Native and H/Q capture populations differ')
    for scale in SCALES_METRES:
        a=model['primary']['scales'][scale];b=h['primary']['scales'][str(scale)]
        if a['capture_mass']!=b['capture_mass'] or a['cell_count']!=b['cell_count'] or a['singleton_cell_count']!=b['singleton_cell_count']:
            raise ValueError(f'Native and H/Q primary support differs at {scale} m')
    for field in ('base_common_cell_count','raw_capture_count','raw_captures_by_provider','selected_base_group_count'):
        a=model['common_google_apple']['support'][field]
        b=h['common_google_apple']['support'][field]
        if field=='raw_captures_by_provider':
            a={str(k):v for k,v in a.items()}
            b={str(k):v for k,v in b.items()}
        if a!=b:
            raise ValueError(f'Native and H/Q common provider support differs: {field}')
    for field in ('base_cell_count','raw_capture_count'):
        if model['equal_base_cell_mass']['support'][field]!=h['equal_base_cell_mass']['support'][field]:
            raise ValueError(f'Native and H/Q equal-cell support differs: {field}')
    for name in sr.SOURCES:
        if model['source_specific'][name]['capture_count']!=h['source_specific'][name]['capture_count']:
            raise ValueError(f'Native and H/Q source capture count differs: {name}')
        expected_single=h['view_counts']['by_source'][name]['view_count_histogram'].get('1',0)
        code=sr.SOURCES.index(name)
        if model['population']['source_single_view_counts'][str(code)]!=expected_single:
            raise ValueError(f'Native single-view capture count differs from H/Q roster: {name}')


def bootstrap_same_draws(boot: dict, h: dict) -> dict:
    hb=h['primary_bootstrap']
    counts=np.asarray(boot.pop('draw_counts'),dtype=np.int16)
    digest=hashlib.sha256(counts.tobytes(order='C')).hexdigest()
    if (boot['seed']!=hb['seed'] or boot['replicates']!=hb['replicates'] or
            boot['block_ids']!=hb['block_ids'] or boot['block_count']!=hb['block_count'] or
            list(counts.shape)!=hb['draw_count_shape'] or digest!=hb['draw_counts_sha256_int16_row_major']):
        raise ValueError('Native block ordering/draw counts differ from accepted H/Q bootstrap')
    boot['draw_counts_sha256_int16_row_major']=digest
    boot['draw_count_shape']=list(counts.shape)
    boot['draw_counts_retention']='same H/Q seed, ordered block IDs and exact int16 draw digest; full matrix omitted'
    return boot


def check_report_admission(evidence: Path, mapping_sha: str, binding_sha: str,
                           protocol_sha: str, h_sha: str) -> dict:
    """Coordinator-issued, exact-input permission for the numerical report pass."""
    path=evidence/'report_admission.json'
    admission=json.loads(path.read_text())
    required={'schema':'native_scale_report_admission/1','admitted':True,
              'feature_access_admitted':True,'mapping_sha256':mapping_sha,
              'source_binding_sha256':binding_sha,'protocol_sha256':protocol_sha,
              'h_q_report_sha256':h_sha,'script_sha256':sha(Path(__file__))}
    for name,value in required.items():
        if admission.get(name)!=value:
            raise PermissionError(f'Native report admission differs: {name}')
    complete_hashes=admission.get('producer_complete_sha256')
    if not isinstance(complete_hashes,dict) or set(complete_hashes)!=set(VARIANTS):
        raise PermissionError('Native report admission producer receipt set differs')
    for variant in VARIANTS:
        if sha(evidence/'native_run'/variant/'complete.json')!=complete_hashes[variant]:
            raise PermissionError(f'Native report admission complete receipt differs: {variant}')
    return admission


def one_variant(variant: str, h: dict, mapping_sha: str, binding_sha: str,
                protocol_sha: str, work_root: Path, evidence: Path) -> dict:
    started=time.monotonic()
    work=work_root/variant
    complete,progress=check_complete(variant,work,evidence,mapping_sha,binding_sha,protocol_sha)
    base,single,inventory=open_groups(variant,work,complete)
    if sum(int(p.n) for p in base.values())!=2_829_796:
        raise ValueError(f'{variant}: collapsed group mass differs')
    dim=DIMENSIONS[variant]
    sr.SLICES={'native':slice(0,dim)}
    global_check=(np.asarray(progress['global_mean'],np.float64),
                  np.asarray(progress['global_m2'],np.float64),int(progress['global_n']))
    if global_check[0].shape!=(dim,) or global_check[1].shape!=(dim,):
        raise ValueError(f'{variant}: independent global moment dimensions differ')
    result={'population':{'capture_count':2_829_796,'view_count':5_047_131,
                          'dimension':dim,'source_capture_counts':source_counts(base),
                          'source_single_view_counts':source_counts(single),**inventory},
            'primary':curve(base,global_check=global_check),
            'source_specific':None,'common_google_apple':None,
            'equal_base_cell_mass':None,'single_view':None,
            'primary_bootstrap':None}
    result['source_specific']=sr._source_curves(base)
    for source in sr.SOURCES:
        own=result['source_specific'][source]
        own['B_5km_over_B_500m']=coarse_between_ratio(own) if own['scales'] else None
    balanced,support=equal_provider_base_support(base,(0,3),2)
    support['provider_names']=['google','apple']
    support['overlap_capture_loss_from_primary']=2_829_796-support['raw_capture_count']
    result['common_google_apple']=sr._variant(base,balanced,support)
    result['common_google_apple']['B_5km_over_B_500m']=coarse_between_ratio(result['common_google_apple'])
    del balanced
    density,density_support=equal_base_cell_mass(base)
    result['equal_base_cell_mass']=sr._variant(base,density,density_support)
    result['equal_base_cell_mass']['B_5km_over_B_500m']=coarse_between_ratio(result['equal_base_cell_mass'])
    del density
    result['single_view']=curve(single)
    result['single_view']['support']={'capture_count':sum(int(p.n) for p in single.values()),
                                      'source_capture_counts':source_counts(single),
                                      'base_group_count':len(single),
                                      'occupied_500m_cells':result['single_view']['scales'][500]['cell_count'],
                                      'meaning':'native-only single admitted view; own geographic/source support'}
    boot=bootstrap_block_partitions(base,sr.SLICES,replicates=199,seed=20261231)
    for scale in SCALES_METRES:
        primary=result['primary']['scales'][scale]['families']['native']
        observed=boot['families'][scale]['native']['observed']
        for field in ('within_trace','between_trace','total_trace'):
            if not np.isclose(primary[field],observed[field],rtol=1e-10,atol=1e-8):
                raise ValueError(f'{variant}: bootstrap observed {field} differs at {scale} m')
    result['primary_bootstrap']=bootstrap_same_draws(boot,h)
    compare_h_support(result,h)
    result['resources']={'elapsed_seconds':time.monotonic()-started,
                         'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         'producer_selected_fp16_bytes':complete['selected_fp16_bytes'],
                         'producer_wall_seconds_batches':complete['wall_seconds_batches'],
                         'producer_peak_rss_kib':complete['peak_rss_kib'],
                         'report_verified_producer_output_bytes':complete['report_verified_output_bytes'],
                         'moment_work':'read-only full-coordinate FP64 arrays'}
    result['binding']={'producer_complete':stamp(evidence/'native_run'/variant/'complete.json'),
                       'producer_group_index_sha256':inventory['group_index_sha256'],
                       'source_digest_scope':complete['source_digest_scope'],
                       'source_chain_sha256':complete['source_chain_sha256']}
    print(json.dumps({'phase':'native_variant_reported','variant':variant,
                      'seconds':time.monotonic()-started}),flush=True)
    return result


def write_figure(results: dict, h: dict, assets: Path) -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.asarray(SCALES_METRES,dtype=np.float64)/1000
    fig,ax=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    panels=[('primary','Capture equal'),('common_google_apple','Google/Apple common cells'),
            ('equal_base_cell_mass','Equal 500 m cell mass'),('single_view','Single admitted view')]
    colors={'7b_v2':'#144b63','aim_v2':'#a35d29','vjepa2_v2':'#547b55'}
    labels={'7b_v2':'DINOv3-7B','aim_v2':'AIM','vjepa2_v2':'V-JEPA2'}
    for panel,(scope,title) in zip(ax.flat,panels):
        for variant in VARIANTS:
            v=results['variants'][variant][scope]
            y=[v['scales'][s]['families']['native']['between_over_total'] for s in SCALES_METRES]
            panel.plot(x,y,'o-',color=colors[variant],label=labels[variant])
            if scope=='primary':
                bands=[results['variants'][variant]['primary_bootstrap']['families'][s]['native']['between_interval_2p5_97p5']
                       for s in SCALES_METRES]
                panel.fill_between(x,[b[0] for b in bands],[b[1] for b in bands],color=colors[variant],alpha=.10)
        if scope!='single_view':
            for family,style,color,label in (('H','--','#777777','Content H'),
                                             ('Q',':','#222222','Configuration Q')):
                y=[h[scope]['scales'][str(s)]['families'][family]['between_over_total'] for s in SCALES_METRES]
                panel.plot(x,y,style,color=color,linewidth=1.2,label=label)
        panel.set_title(title)
        panel.grid(alpha=.2)
        panel.set_xticks(x)
    for panel in ax[1]: panel.set_xlabel('Cell width (km)')
    for panel in ax[:,0]: panel.set_ylabel('Between-cell trace / total trace')
    ax[0,0].legend(fontsize=7,loc='best')
    fig.text(.5,.01,'Primary bands: 199 conditional 5 km block resamples. Single-view panel has different support.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.03,1,1))
    png=assets/'step13_native_scale_20261231.png'
    svg=assets/'step13_native_scale_20261231.svg'
    fig.savefig(png,dpi=160);fig.savefig(svg);plt.close(fig)
    return [png,svg]


def run(evidence: Path=E, work: Path=WORK, assets: Path=ASSETS, h_path: Path=H) -> dict:
    started=time.monotonic()
    target=evidence/'results.json'
    if target.exists():
        raise RuntimeError('Native report already exists; refuse duplicate production report')
    h=json.loads(h_path.read_text())
    if h.get('schema')!='step13_scale_report/1' or h['population']['capture_count']!=2_829_796:
        raise ValueError('Accepted H/Q report population/schema differs')
    mapping_sha=sha(evidence/'native_population/mapping.npz')
    binding_sha=sha(evidence/'native_source_binding.json')
    protocol_sha=sha(Path('/home/jubooz/landscape_signatures/v2/step13_native_scale_protocol_20261231.md'))
    h_sha=sha(h_path)
    admission=check_report_admission(evidence,mapping_sha,binding_sha,protocol_sha,h_sha)
    variants={}
    old_slices=sr.SLICES
    try:
        for variant in VARIANTS:
            variants[variant]=one_variant(variant,h,mapping_sha,binding_sha,protocol_sha,work,evidence)
            guard()
    finally:
        sr.SLICES=old_slices
    result={'schema':'step13_native_scale_report/1',
            'population':{'capture_count':2_829_796,'view_count':5_047_131,
                          'same_admitted_hq_population':True,'model_names':VARIANTS,
                          'mapping_sha256':mapping_sha,'h_q_report_sha256':h_sha},
            'view_counts':h['view_counts'],
            'variants':variants,
            'methods':{'primary':'FP64 equal-view native capture means, no renormalization; each capture mass one',
                       'comparison':'per-model trace ratios; raw trace energies across spaces are not ranked',
                       'bootstrap':'same 199 conditional 5 km block draws as accepted H/Q',
                       'single_view':'native-only single-view captures on their own support',
                       'coarse_between_ratio':'B(5 km)/B(500 m) descriptive; no noise cancellation claim'},
            'resources':{'report_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    result['binding']={'report_admission_sha256':sha(evidence/'report_admission.json'),
                       'producer_complete_sha256':admission['producer_complete_sha256']}
    assets.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.native_scale_report_',dir=assets) as staged:
        stage=Path(staged)
        figures=write_figure(result,h,stage)
        result['resources']['report_elapsed_seconds_to_serialization']=time.monotonic()-started
        result['resources']['report_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        figure_bytes=sum(p.stat().st_size for p in figures)
        result['resources']['output_bytes']=0
        for _ in range(5):
            serial=json.dumps(result,indent=2,allow_nan=False)+'\n'
            updated=figure_bytes+2*len(serial.encode())
            if updated==result['resources']['output_bytes']:
                break
            result['resources']['output_bytes']=updated
        serial=json.dumps(result,indent=2,allow_nan=False)+'\n'
        output_size=figure_bytes+2*len(serial.encode())
        if output_size>MAX_OUTPUT or output_size!=result['resources']['output_bytes']:
            raise RuntimeError('Native report output byte accounting/ceiling differs')
        staged_json=stage/'step13_native_scale_20261231.json'
        sr._atomic_text(staged_json,serial)
        staged_evidence=evidence/'results.json.tmp'
        with staged_evidence.open('w') as f:
            f.write(serial);f.flush();os.fsync(f.fileno())
        if staged_json.stat().st_size!=len(serial.encode()) or staged_evidence.stat().st_size!=len(serial.encode()):
            raise RuntimeError('Native report staged JSON readback size differs')
        for figure in figures:
            os.replace(figure,assets/figure.name)
        os.replace(staged_json,assets/staged_json.name)
        os.replace(staged_evidence,target)
    print(json.dumps({'status':'native_report_complete','output_bytes':output_size,
                      'elapsed_seconds':time.monotonic()-started}),flush=True)
    return result


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence',type=Path,default=E)
    ap.add_argument('--work',type=Path,default=WORK)
    ap.add_argument('--assets',type=Path,default=ASSETS)
    ap.add_argument('--hq-results',type=Path,default=H)
    args=ap.parse_args()
    run(args.evidence,args.work,args.assets,args.hq_results)


if __name__=='__main__':
    main()
