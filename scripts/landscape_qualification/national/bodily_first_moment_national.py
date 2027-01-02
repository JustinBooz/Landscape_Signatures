"""Registered one-phase national original-fit first-moment CSR build.

Preparation binds metadata only.  Run requires the frozen registration and
builds exactly F on the completed compact observation nodes, checking F1=R1
and a staged original H0 column against the saved full-graph H0 RHS.  It does
not multiply other H columns, fit a model, or open protected outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .bodily_fit_inputs import FullGraphFitInputs, BASE, _identity
from .bodily_first_moment_map import build_first_moment_map, _sha, _save_json


OUT=BASE/'first_moment_build_v1'
CELL=BASE/'cell_observation_build_v1'
H0=BASE/'union_rhs_v1'
R=BASE/'union_domain_operator_v1/observation/R_network.npz'
FIT_BINDING='3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d'
START_AVAILABLE=(24+16)<<30  # 24 GiB host floor plus 16 GiB launch allowance
FLOOR_AVAILABLE=24<<30
RSS_LIMIT=12<<30
DISK_FLOOR=100_000_000_000


def _available():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def _rss():
    with open('/proc/self/statm') as f:return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')


def _proc_io():
    result={}
    with open('/proc/self/io') as f:
        for line in f:
            key,value=line.split(':',1)
            if key in ('read_bytes','write_bytes'):
                result[key]=int(value.strip())
    return result


def _guard(*,initial=False):
    available,rss=_available(),_rss()
    if available<(START_AVAILABLE if initial else FLOOR_AVAILABLE) or rss>RSS_LIMIT:
        raise MemoryError(f'first-moment resource guard available={available} rss={rss}')
    return dict(available_bytes=available,rss_bytes=rss)


def _receipt(path,limit=64_000):
    p=Path(path)
    if p.stat().st_size>limit:raise ValueError(f'oversized binding receipt {p}')
    return json.loads(p.read_text())


def _off_support_zero(full_rhs,observed,*,tile=1_000_000):
    """Check every full-graph node, not only extracted compact entries."""
    if full_rhs.ndim!=1 or observed.ndim!=1 or np.any(np.diff(observed)<=0):
        raise ValueError('invalid H0/off-support check dimensions')
    nonzero=0;max_abs=0.
    for lo in range(0,len(full_rhs),tile):
        hi=min(lo+tile,len(full_rhs))
        a=np.searchsorted(observed,lo,side='left')
        b=np.searchsorted(observed,hi,side='left')
        mask=np.ones(hi-lo,bool);mask[observed[a:b]-lo]=False
        outside=np.asarray(full_rhs[lo:hi])[mask]
        nonzero+=int(np.count_nonzero(outside))
        max_abs=max(max_abs,float(np.max(np.abs(outside),initial=0.)))
    if nonzero:raise ValueError(f'original H0 RHS has {nonzero} nonzero off-support nodes')
    return dict(checked_nodes=len(full_rhs)-len(observed),nonzero_nodes=0,max_absolute=0.)


def _h0_payload_sha(full_rhs,*,tile=1_000_000):
    if full_rhs.ndim!=2 or full_rhs.shape[1]!=1 or full_rhs.dtype!=np.float64:
        raise ValueError('original H0 RHS must be float64 n×1')
    digest=hashlib.sha256()
    for lo in range(0,len(full_rhs),tile):
        digest.update(np.ascontiguousarray(full_rhs[lo:lo+tile]).tobytes())
    return digest.hexdigest()


def _spec(adapter,*,cell_root=CELL,h0_root=H0,r_path=R,expected_binding=FIT_BINDING):
    if adapter.binding_sha256!=expected_binding:
        raise ValueError('full fit input binding differs')
    cell_root,h0_root,r_path=Path(cell_root),Path(h0_root),Path(r_path)
    cell_path=cell_root/'complete.json';h0_path=h0_root/'h0.json'
    cell=_receipt(cell_path);h0=_receipt(h0_path)
    if (cell.get('status')!='complete' or
            cell.get('registration',{}).get('fit_binding_sha256')!=expected_binding or
            cell.get('registration',{}).get('R_sha256')!=cell.get('processed',{}).get('source_binding',{}).get('R_sha256') or
            cell.get('registration',{}).get('global_nodes')!=adapter.nodes):
        raise ValueError('completed cell/R binding differs')
    observed=int(cell['compact_structural_nodes'])
    opath=cell_root/'cache/global_nodes.npy'
    if (cell['pattern_sha256']['global_nodes'] is None or
            Path(cell['pattern_files']['global_nodes']).resolve()!=opath.resolve()):
        raise ValueError('compact node file differs from cell receipt')
    if (h0.get('status')!='complete' or h0.get('columns')!=[0] or
            h0.get('shape')!=[adapter.nodes,1] or
            h0.get('registration',{}).get('fit_input_binding_sha256')!=expected_binding or
            h0.get('registration',{}).get('stage_logical_sha256')!=adapter.binding['stage_logical_sha256'] or
            h0.get('scatter',{}).get('chunks')!=adapter.chunks):
        raise ValueError('completed original H0 RHS binding differs')
    h0file=h0_root/'h0.npy'
    if Path(h0['output']).resolve()!=h0file.resolve():
        raise ValueError('saved H0 RHS path differs')
    r_receipt=adapter.paths['observation']
    original_r=_receipt(r_receipt)
    if (original_r.get('R_sha256')!=cell['registration']['R_sha256'] or
            original_r.get('R_nnz')!=cell['registration']['R_nnz'] or
            original_r.get('original_G')!=adapter.G or
            original_r.get('original_fit_rows')!=adapter.fit_rows):
        raise ValueError('original R source differs from completed cell cache')
    files={name:_identity(path) for name,path in
           [('R',r_path),('observed',opath),('H0_rhs',h0file),
            ('staged_H',adapter.paths['stage_target'])]}
    if (files['R']['bytes']!=original_r['R_bytes'] or
            files['observed']['bytes']!=observed*8+128 or
            files['H0_rhs']['bytes']!=adapter.nodes*8+128 or
            files['staged_H']!=adapter.file_identities['stage_target']):
        raise ValueError('bound first-moment source size/identity differs')
    fit_chunk_bytes=sum(adapter.file_identities[f'moment_{i:05d}']['bytes']+
                        adapter.file_identities[f'fit_rows_{i:05d}']['bytes']
                        for i in range(adapter.chunks))
    fit_meta_bytes=sum(adapter.file_identities[k]['bytes'] for k in ('cells','weight','delta'))
    candidates=int(h0['scatter']['candidates'])
    max_entries=2*candidates
    output_upper=(max_entries*12+(observed*2+1)*8+4*128)
    return dict(schema='bodily_first_moment_national/1',status='registered_before_run',
        fit_binding_sha256=expected_binding,graph_sha256=adapter.binding['graph_sha256'],
        stage_logical_sha256=adapter.binding['stage_logical_sha256'],
        fit_rows=adapter.fit_rows,global_nodes=adapter.nodes,observed_nodes=observed,
        original_G=adapter.G,candidates_expected=candidates,
        source_receipt_sha256=dict(cell=_sha(cell_path),H0=_sha(h0_path),R=_sha(r_receipt)),
        source_sha256=dict(R=original_r['R_sha256'],
                           observed=cell['pattern_sha256']['global_nodes'],
                           H0_rhs=h0['verification']['payload_sha256']),
        source_files=files,
        code_sha256={name:_sha(Path(__file__).with_name(name)) for name in
                     ('bodily_first_moment_national.py','bodily_first_moment_map.py',
                      'bodily_fit_inputs.py')},
        forecast=dict(two_fit_chunk_logical_bytes=2*fit_chunk_bytes,
                      two_fit_metadata_logical_upper_bytes=2*fit_meta_bytes,
                      R_hash_and_load_logical_bytes=2*files['R']['bytes'],
                      observed_hash_and_load_logical_bytes=2*files['observed']['bytes'],
                      H0_hash_and_full_offsupport_scan_logical_bytes=2*files['H0_rhs']['bytes'],
                      staged_H0_column_bytes=adapter.fit_rows*4,
                      output_upper_bytes=output_upper,
                      output_write_and_hash_upper_bytes=2*output_upper,
                      start_available_bytes=START_AVAILABLE,
                      host_available_floor_bytes=FLOOR_AVAILABLE,
                      process_rss_limit_bytes=RSS_LIMIT,disk_floor_bytes=DISK_FLOOR),
        acceptance=dict(all_original_fit_rows=True,all_candidates=True,
                        exact_zero_nonobserved_endpoint_omission_only=True,
                        column_sum_g_over_G_absolute=2e-12,
                        F1_original_R1_absolute=2e-12,
                        H0_compact_absolute=1e-12,H0_compact_relative=1e-10,
                        H0_global_relative_l2=1e-10,
                        H0_full_offsupport_exact_zero=True,
                        full_precision_float64=True,no_GPU_or_full_H_multiply=True))


def prepare(adapter,output_dir=OUT,**kwargs):
    spec=_spec(adapter,**kwargs)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    reg=out/'registration.json';prep=out/'preparation.json'
    if reg.exists():
        if _receipt(reg)!=spec:raise ValueError('first-moment national registration differs')
    elif any(out.iterdir()):raise FileExistsError('unregistered output exists')
    else:_save_json(reg,spec)
    prepared=dict(status='prepared_not_launched',registration_sha256=_sha(reg),
                  reason='root admission required before national payload read')
    if prep.exists():
        if _receipt(prep)!=prepared:raise ValueError('preparation differs')
    else:_save_json(prep,prepared)
    return spec


def run(adapter,output_dir=OUT,**kwargs):
    out=Path(output_dir);spec=_spec(adapter,**kwargs)
    reg=out/'registration.json';prep=out/'preparation.json'
    if _receipt(reg)!=spec or _receipt(prep).get('registration_sha256')!=_sha(reg):
        raise ValueError('frozen first-moment registration differs')
    if sorted(p.name for p in out.iterdir())!=['preparation.json','registration.json']:
        raise FileExistsError('existing first-moment output must be preserved')
    started=time.monotonic();cpu_started=time.process_time();io_started=_proc_io()
    minimum_available=2**63-1;peak_rss=0
    def watch(*,initial=False):
        nonlocal minimum_available,peak_rss
        health=_guard(initial=initial)
        minimum_available=min(minimum_available,health['available_bytes'])
        peak_rss=max(peak_rss,health['rss_bytes'])
        return health
    watch(initial=True)
    free=os.statvfs(out);available_disk=free.f_bavail*free.f_frsize
    if available_disk-spec['forecast']['output_upper_bytes']<DISK_FLOOR:
        raise OSError('first-moment output would breach disk floor')
    paths=dict(R=Path(kwargs.get('r_path',R)),
               observed=Path(kwargs.get('cell_root',CELL))/'cache/global_nodes.npy',
               H0_rhs=Path(kwargs.get('h0_root',H0))/'h0.npy',
               staged_H=adapter.paths['stage_target'])
    for key in ('R','observed'):
        if _sha(paths[key])!=spec['source_sha256'][key]:
            raise ValueError(f'bound {key} payload hash differs')
    Rfull=sp.load_npz(paths['R'])
    observed=np.load(paths['observed'],mmap_mode='r',allow_pickle=False)
    h0=np.load(paths['H0_rhs'],mmap_mode='r',allow_pickle=False)
    stage=np.load(paths['staged_H'],mmap_mode='r',allow_pickle=False)
    if (Rfull.shape!=(adapter.nodes,adapter.nodes) or
            Rfull.nnz!=_receipt(adapter.paths['observation'])['R_nnz'] or
            observed.shape!=(spec['observed_nodes'],) or observed.dtype!=np.int64 or
            h0.shape!=(adapter.nodes,1) or h0.dtype!=np.float64 or
            stage.shape!=(adapter.fit_rows,adapter.width) or stage.dtype!=np.float32 or
            not stage.flags.f_contiguous):
        raise ValueError('bound R/O/H0 source arrays differ')
    if _h0_payload_sha(h0)!=spec['source_sha256']['H0_rhs']:
        raise ValueError('bound H0 payload hash differs')
    offsupport=_off_support_zero(h0[:,0],observed)
    r_mass=np.asarray(Rfull.sum(axis=1)).ravel()[observed].astype(np.float64)
    h0_source=np.asarray(stage[:,0],np.float64)
    saved_compact=np.asarray(h0[observed,0],np.float64)
    watch()
    result=build_first_moment_map(adapter._fit_chunks,observed,n_nodes=adapter.nodes,
        fit_rows=adapter.fit_rows,G=adapter.G,output_dir=out,
        source_binding=dict(registration_sha256=_sha(reg),fit_binding_sha256=adapter.binding_sha256,
                            R_sha256=spec['source_sha256']['R'],
                            H0_rhs_sha256=spec['source_sha256']['H0_rhs']),
        r_row_mass=r_mass,seed_h0=h0_source,seed_rhs_compact=saved_compact,
        write_complete=False,guard=watch)
    if result['candidates']!=spec['candidates_expected']:
        raise ValueError('first-moment fit candidate count differs')
    for key,path in paths.items():
        if _identity(path)!=spec['source_files'][key]:
            raise ValueError(f'bound {key} source changed during build')
    result['off_support_H0']=offsupport
    result['national_registration_sha256']=_sha(reg)
    result['wall_seconds']=time.monotonic()-started
    result['cpu_seconds']=time.process_time()-cpu_started
    io_ended=_proc_io()
    result['physical_io_bytes']={key:io_ended[key]-io_started[key]
                                 for key in ('read_bytes','write_bytes')}
    result['minimum_mem_available_bytes']=min(minimum_available,_available())
    result['peak_rss_bytes']=max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    _save_json(out/'complete.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','run'))
    p.add_argument('--output',type=Path,default=OUT)
    a=p.parse_args()
    adapter=FullGraphFitInputs()
    result=prepare(adapter,a.output) if a.mode=='prepare' else run(adapter,a.output)
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':main()
