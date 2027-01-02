"""Bound original selection attachments and compact projected-fit H8 RHS.

Selection capture IDs are mapped exactly to the completed 96 release moment
chunks. Candidate first/second moments are filtered without replacing the
uncertain attachment by a mean. The fitting RHS is F @ fitted projected H8 on
compact observation nodes. No selection outcomes or model scores are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import zipfile

import numpy as np
import scipy.sparse as sp

from .bodily_fit_inputs import BASE, FIT, UNION, _identity
from .bodily_q_action import AttachmentChunk


OUT=BASE/'first_estimator_selection_inputs_v1'
POLICY=Path(__file__).resolve().parents[3]/'v2/national_bodily_first_estimator_20270102.json'
SEL=Path('/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002/trials/_geographic_cache/'
         '96c84c3e98e471287c257aaff883e564d41a29d6a752f22a814bf4c61f88d5f6')
PROJECTION=BASE/'first_estimator_projection_cpu_v1'
F=BASE/'first_moment_build_v1'
MOMENTS=UNION/'moments'
FITMAP=UNION/'observation'
CHUNKS=96
FIT_ROWS=6_707_421
SELECTION_ROWS=965_185
NODES=23_816_751
OBS_NODES=4_214_114
RSS_LIMIT=12<<30
HOST_FLOOR=24<<30
START_AVAILABLE=40<<30
DISK_FLOOR=100_000_000_000
NEEDED_MOMENT=('capture_id','candidate_ptr','u','v','first','second')


def sha(path,tile=8<<20):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(tile):h.update(block)
    return h.hexdigest()


def read_json(path,max_bytes=64_000):
    p=Path(path)
    if p.stat().st_size>max_bytes:raise ValueError(f'oversized metadata receipt: {p}')
    return json.loads(p.read_text())


def save_new(path,data):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    tmp=path.with_name(path.name+'.tmp')
    if tmp.exists():raise FileExistsError(tmp)
    with tmp.open('x') as stream:
        json.dump(data,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.link(tmp,path);tmp.unlink()


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')


def io():
    fields=dict(line.split(':',1) for line in Path('/proc/self/io').read_text().splitlines())
    return {key:int(fields[key]) for key in ('read_bytes','write_bytes')}


def guard(*,initial=False):
    a,r=available(),rss()
    if a<(START_AVAILABLE if initial else HOST_FLOOR) or r>RSS_LIMIT:
        raise MemoryError(f'selection input resource guard available={a} rss={r}')
    return a,r


def _zip_logical(path):
    with zipfile.ZipFile(path) as z:
        members={item.filename:item.file_size for item in z.infolist()}
    names={name+'.npy' for name in NEEDED_MOMENT}
    if not names.issubset(members):raise ValueError(f'moment schema differs: {path}')
    return sum(members[name] for name in names)


def _source_spec():
    policy=read_json(POLICY,16_000)
    if (policy.get('population',{}).get('selection')!=SELECTION_ROWS or
            policy['population'].get('fit')!=FIT_ROWS or
            policy['population'].get('graph_nodes')!=NODES or
            policy['selection']['H_projection']['columns']!=8):
        raise ValueError('frozen first-estimator population or H projection differs')
    projection=read_json(PROJECTION/'complete.json')
    if (projection.get('status')!='complete' or
            projection.get('registration',{}).get('scientific_policy_sha256')!=sha(POLICY) or
            projection['populations']['fit']['rows']!=FIT_ROWS or
            projection['populations']['selection']['rows']!=SELECTION_ROWS):
        raise ValueError('completed CPU projection differs')
    f=read_json(F/'complete.json')
    if (f.get('status')!='complete' or f.get('fit_rows')!=FIT_ROWS or
            f.get('observed_nodes')!=OBS_NODES or
            f.get('source_binding',{}).get('fit_binding_sha256')!=
                policy['population']['frozen_fit_binding'] or
            f.get('seeded_H0',{}).get('relative_l2',1.)>1e-10):
        raise ValueError('completed exact first-moment F differs')
    moments=read_json(MOMENTS/'complete.json')
    if moments.get('status')!='complete' or moments.get('chunks')!=CHUNKS:
        raise ValueError('national moment chunks incomplete')
    manifest=read_json(SEL/'manifest.json')
    if (manifest.get('identity',{}).get('stream')!='selection' or
            manifest.get('meta',{}).get('H')!=2048 or
            manifest.get('meta',{}).get('Q')!=64):
        raise ValueError('selection cache identity differs')
    sel_files={name:Path(manifest['files'][name]['path']) for name in
               ('capture','weight','delta','cells')}
    sel_id={name:_identity(path) for name,path in sel_files.items()}
    for name,identity in sel_id.items():
        expected=manifest['files'][name]
        if identity['bytes']!=expected['bytes'] or identity['mtime_ns']!=expected['mtime_ns']:
            raise ValueError(f'selection {name} cache changed')
    pfiles={name:Path(projection['populations'][name]['output']) for name in ('fit','selection')}
    pidentity={name:_identity(path) for name,path in pfiles.items()}
    ffiles={name:F/'cache'/f'{name}.npy' for name in ('global_nodes','indptr','indices','values')}
    fidentity={name:_identity(path) for name,path in ffiles.items()}
    mid=[]; fmap=[]; moment_logical=0
    for i in range(CHUNKS):
        m=MOMENTS/f'chunk_{i:05d}.npz';q=FITMAP/f'fit_rows_{i:05d}.npy'
        mid.append(_identity(m));fmap.append(_identity(q));moment_logical+=_zip_logical(m)
    metadata_logical=(sum(x['bytes'] for x in sel_id.values())+
                      sum(x['bytes'] for x in fmap)+
                      _identity(FIT/'weight.npy')['bytes']+_identity(FIT/'delta.npy')['bytes'])
    # Selection H8 is header/identity-bound here. Its payload is reserved for
    # later scoring; this build multiplies only fitting H8 through F.
    projection_f_logical=(sum(x['bytes'] for x in fidentity.values())+
                          pidentity['fit']['bytes'])
    if moment_logical+metadata_logical>5_000_000_000 or projection_f_logical>1_000_000_000:
        raise ValueError('bound source read forecast exceeds selected allowance')
    return dict(schema='bodily_selection_inputs/1',status='registered_before_run',
        scientific_policy_sha256=sha(POLICY),selection_manifest_sha256=sha(SEL/'manifest.json'),
        projected_complete_sha256=sha(PROJECTION/'complete.json'),
        F_complete_sha256=sha(F/'complete.json'),moments_complete_sha256=sha(MOMENTS/'complete.json'),
        source_identities=dict(selection=sel_id,projection=pidentity,F=fidentity,
            moments=mid,fit_maps=fmap,fit_weight=_identity(FIT/'weight.npy'),
            fit_delta=_identity(FIT/'delta.npy')),
        source_output_sha256=dict(projection={name:projection['populations'][name]['file_sha256']
                                               for name in ('fit','selection')},F=f['output_sha256']),
        rows=dict(selection=SELECTION_ROWS,fit=FIT_ROWS,release=9_570_939,
                  compact_nodes=OBS_NODES),chunks=CHUNKS,projected_width=8,
        normalizer_G=read_json(F/'registration.json')['original_G'],
        moment_logical_read_bytes=moment_logical,
        metadata_logical_read_upper_bytes=metadata_logical,
        projected_F_logical_read_upper_bytes=projection_f_logical,
        output_upper_bytes=2_000_000_000,
        rss_limit_bytes=RSS_LIMIT,host_floor_bytes=HOST_FLOOR,
        start_available_bytes=START_AVAILABLE,disk_floor_bytes=DISK_FLOOR,
        cpu_threads=8,one_original_moment_pass=True,
        code_sha256=sha(__file__),
        acceptance=dict(all_original_selection_capture_IDs_once=True,
            no_duplicate_or_omitted_selection_row=True,
            candidate_first_and_second_moments_preserved=True,
            original_weight_times_delta_preserved=True,
            compact_H8_rhs='F @ completed fit_H8 float64',
            independent_oracle='64 fixed observed nodes, direct original candidate scatter in same one-pass moment stream',
            no_selection_outcomes_or_scores=True))


def prepare():
    spec=_source_spec()
    OUT.mkdir(exist_ok=False)
    save_new(OUT/'registration.json',spec)
    return spec


def _map_selection(capture,ptr,u,v,first,second,sorted_ids,sorted_index,seen,offset):
    capture=np.asarray(capture);ptr=np.asarray(ptr)
    if (capture.ndim!=1 or capture.dtype!=np.int64 or
            ptr.shape!=(len(capture)+1,) or ptr[0]!=0 or
            ptr[-1]!=len(u) or np.any(np.diff(ptr)<=0) or
            len(v)!=len(u) or first.shape!=(len(u),2) or
            second.shape!=(len(u),3) or
            np.any(capture[1:]<=capture[:-1])):
        raise ValueError('invalid or unsorted original moment chunk')
    pos=np.searchsorted(sorted_ids,capture)
    matched=pos<len(sorted_ids)
    matched[matched]=sorted_ids[pos[matched]]==capture[matched]
    local=np.flatnonzero(matched)
    selected=sorted_index[pos[matched]]
    if np.any(seen[selected]):raise ValueError('selection capture ID repeated across release moments')
    seen[selected]=True
    counts=np.diff(ptr)
    cp=np.empty(len(selected)+1,np.int64);cp[0]=0
    np.cumsum(counts[matched],out=cp[1:])
    keep=np.repeat(matched,counts)
    result=dict(selection_index=selected.astype(np.int32),
                release_row=(offset+local).astype(np.int32),
                capture_id=capture[matched],candidate_ptr=cp,
                u=u[keep],v=v[keep],first=first[keep],second=second[keep])
    if len(result['u'])!=cp[-1]:raise ValueError('selection candidate filtering differs')
    return result


def _oracle_update(oracle,oracle_nodes,fitmap,ptr,u,v,first,fit_h8,fit_weight,fit_delta,G):
    """Independent direct moment scatter at 64 fixed nodes, no F access."""
    row=np.searchsorted(ptr[1:],np.arange(len(u)),side='right')
    fit_id=fitmap[row]
    active=fit_id>=0
    for endpoints,contribution in ((u,first[:,0]),(v,first[:,1])):
        pos=np.searchsorted(oracle_nodes,endpoints)
        keep=active & (pos<len(oracle_nodes))
        keep[keep]=oracle_nodes[pos[keep]]==endpoints[keep]
        if np.any(keep):
            ids=fit_id[keep]
            weight=np.asarray(fit_weight[ids],np.float64)*np.asarray(fit_delta[ids],np.float64)
            values=(weight*contribution[keep]/G)[:,None]*np.asarray(fit_h8[ids],np.float64)
            np.add.at(oracle,pos[keep],values)


def run():
    reg=read_json(OUT/'registration.json',128_000)
    if reg!=_source_spec():raise ValueError('frozen selection-input registration differs')
    if sorted(x.name for x in OUT.iterdir())!=['registration.json']:
        raise FileExistsError('selection-input output already started; preserve it')
    if os.environ.get('OPENBLAS_NUM_THREADS')!='8':
        raise ValueError('set OPENBLAS_NUM_THREADS=8 for registered RHS multiply')
    first_available,_=guard(initial=True)
    disk=os.statvfs(OUT)
    if disk.f_bavail*disk.f_frsize-reg['output_upper_bytes']<DISK_FLOOR:
        raise OSError('selection-input output would breach disk floor')
    started=time.monotonic();cpu=time.process_time();io_before=io()
    minimum_available=first_available;peak_rss=0
    def watch():
        nonlocal minimum_available,peak_rss
        a,r=guard();minimum_available=min(minimum_available,a);peak_rss=max(peak_rss,r)
    try:
        manifest=read_json(SEL/'manifest.json')
        cache={name:np.load(manifest['files'][name]['path'],mmap_mode='r',allow_pickle=False)
               for name in ('capture','weight','delta','cells')}
        ids=np.asarray(cache['capture'])
        if ids.shape!=(SELECTION_ROWS,) or ids.dtype!=np.int64 or len(np.unique(ids))!=len(ids):
            raise ValueError('selection capture IDs are not exactly unique')
        order=np.argsort(ids,kind='stable');sorted_ids=ids[order]
        if (cache['weight'].shape!=(SELECTION_ROWS,) or cache['weight'].dtype!=np.float64 or
                cache['delta'].shape!=(SELECTION_ROWS,) or cache['delta'].dtype!=np.bool_ or
                cache['cells'].shape!=(SELECTION_ROWS,64) or cache['cells'].dtype!=np.float64):
            raise ValueError('selection original weight/delta/cells headers differ')
        selection_to_release=np.full(SELECTION_ROWS,-1,np.int32)
        seen=np.zeros(SELECTION_ROWS,bool)
        fit_h8=np.load(PROJECTION/'fit_H8.npy',mmap_mode='r',allow_pickle=False)
        select_h8=np.load(PROJECTION/'selection_H8.npy',mmap_mode='r',allow_pickle=False)
        fit_weight=np.load(FIT/'weight.npy',mmap_mode='r',allow_pickle=False)
        fit_delta=np.load(FIT/'delta.npy',mmap_mode='r',allow_pickle=False)
        if (fit_h8.shape!=(FIT_ROWS,8) or fit_h8.dtype!=np.float64 or
                select_h8.shape!=(SELECTION_ROWS,8) or select_h8.dtype!=np.float64 or
                fit_weight.shape!=(FIT_ROWS,) or fit_delta.shape!=(FIT_ROWS,)):
            raise ValueError('fitting projected target or weight headers differ')
        obs=np.load(F/'cache/global_nodes.npy',mmap_mode='r',allow_pickle=False)
        positions=np.linspace(0,OBS_NODES-1,64,dtype=np.int64)
        oracle_nodes=np.asarray(obs[positions]);oracle=np.zeros((64,8),np.float64)
        offset=0;rows_total=0;candidates_total=0;moment_input_logical=0;files=[]
        for i in range(CHUNKS):
            watch()
            moment=MOMENTS/f'chunk_{i:05d}.npz'
            with np.load(moment,allow_pickle=False) as source:
                arrays={name:source[name] for name in NEEDED_MOMENT}
            fmap=np.load(FITMAP/f'fit_rows_{i:05d}.npy',mmap_mode='r',allow_pickle=False)
            if fmap.shape!=(len(arrays['capture_id']),):
                raise ValueError(f'fit row map differs at moment chunk {i}')
            selected=_map_selection(arrays['capture_id'],arrays['candidate_ptr'],
                arrays['u'],arrays['v'],arrays['first'],arrays['second'],
                sorted_ids,order,seen,offset)
            selection_to_release[selected['selection_index']]=selected['release_row']
            _oracle_update(oracle,oracle_nodes,fmap,arrays['candidate_ptr'],arrays['u'],
                           arrays['v'],arrays['first'],fit_h8,fit_weight,fit_delta,
                           reg['normalizer_G'])
            if len(selected['selection_index']):
                cp=selected['candidate_ptr'][:-1]
                first_mass=np.add.reduceat(selected['first'].sum(axis=1),cp)
                second=selected['second']
                second_mass=np.add.reduceat(second[:,0]+2*second[:,1]+second[:,2],cp)
                if (np.any(np.abs(first_mass-1.)>1e-10) or
                        np.any(np.abs(second_mass-1.)>1e-10)):
                    raise ValueError('selection original first/second moment mass differs')
            target=OUT/f'chunk_{i:05d}.npz'
            if target.exists():raise FileExistsError(target)
            np.savez(target,**selected)
            files.append(dict(path=str(target),sha256=sha(target),identity=_identity(target),
                              rows=len(selected['selection_index']),candidates=len(selected['u'])))
            rows_total+=len(selected['selection_index']);candidates_total+=len(selected['u'])
            offset+=len(arrays['capture_id']);moment_input_logical+=_zip_logical(moment)
            del arrays,selected,fmap
            watch()
        if (offset!=9_570_939 or rows_total!=SELECTION_ROWS or not seen.all() or
                np.any(selection_to_release<0)):
            raise ValueError('selection-to-release mapping incomplete')
        if not np.array_equal(ids,sorted_ids[np.searchsorted(sorted_ids,ids)]):
            raise ValueError('selection capture identity differs after mapping')
        np.save(OUT/'selection_to_release.npy',selection_to_release)
        p,j,x=(np.load(F/'cache'/f'{name}.npy',mmap_mode='r',allow_pickle=False)
               for name in ('indptr','indices','values'))
        matrix=sp.csr_matrix((x,j,p),shape=(OBS_NODES,FIT_ROWS))
        rhs=matrix@fit_h8
        if rhs.shape!=(OBS_NODES,8) or rhs.dtype!=np.float64 or not np.isfinite(rhs).all():
            raise ValueError('projected fitting RHS differs')
        difference=rhs[positions]-oracle
        max_abs=float(np.max(np.abs(difference),initial=0.))
        max_scaled=float(np.max(np.abs(difference)/
            (1e-12+1e-10*np.maximum(np.abs(rhs[positions]),np.abs(oracle))),initial=0.))
        relative=float(np.linalg.norm(difference)/np.linalg.norm(oracle))
        if not np.isfinite(relative) or max_scaled>1. or relative>1e-10:
            raise ValueError(f'independent original moment scatter RHS differs: {max_scaled}, {relative}')
        rhs_file=OUT/'fit_H8_rhs_compact.npy'
        np.save(rhs_file,rhs)
        output_bytes=(sum(entry['identity']['bytes'] for entry in files)+
                      _identity(OUT/'selection_to_release.npy')['bytes']+_identity(rhs_file)['bytes'])
        if output_bytes>reg['output_upper_bytes']:
            raise OSError('selection-input output exceeded registered allowance')
        for name,identity in reg['source_identities']['selection'].items():
            if _identity(Path(manifest['files'][name]['path']))!=identity:
                raise ValueError(f'selection {name} source changed')
        for name,identity in reg['source_identities']['projection'].items():
            if _identity(PROJECTION/f'{name}_H8.npy')!=identity:
                raise ValueError(f'{name} projected source changed')
        current_io=io()
        receipt=dict(status='complete',registration_sha256=sha(OUT/'registration.json'),
                     selection_rows=rows_total,selection_candidates=candidates_total,
                     release_rows=offset,selection_to_release_sha256=sha(OUT/'selection_to_release.npy'),
                     projected_fit_rhs_sha256=sha(rhs_file),moment_chunk_outputs=files,
                     independent_oracle=dict(nodes=oracle_nodes.tolist(),max_absolute=max_abs,
                         max_scaled=max_scaled,relative_l2=relative),
                     moment_logical_read_bytes=moment_input_logical,
                     output_bytes=output_bytes,wall_s=time.monotonic()-started,
                     cpu_s=time.process_time()-cpu,
                     peak_rss_bytes=max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
                     minimum_host_available_bytes=min(minimum_available,available()),
                     physical_io={key:current_io[key]-io_before[key] for key in current_io})
        save_new(OUT/'complete.json',receipt)
        return receipt
    except Exception as error:
        save_new(OUT/'failure.json',dict(status='failed',error=repr(error),
            wall_s=time.monotonic()-started,peak_rss_bytes=max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
        raise


def register_recovery():
    """Freeze one post-write recovery; never revise the original receipt."""
    original=read_json(OUT/'registration.json',128_000)
    current=_source_spec()
    old=dict(original);old.pop('code_sha256')
    new=dict(current);new.pop('code_sha256')
    if old!=new:
        raise ValueError('original scientific/source registration changed')
    failure=read_json(OUT/'failure.json')
    if failure.get('error')!="AttributeError(\"'str' object has no attribute 'stat'\")":
        raise ValueError('recovery only applies to diagnosed final Path error')
    expected=({'registration.json','failure.json','selection_to_release.npy',
               'fit_H8_rhs_compact.npy'}|
              {f'chunk_{i:05d}.npz' for i in range(CHUNKS)})
    if {p.name for p in OUT.iterdir()}!=expected:
        raise ValueError('retained partial output differs')
    fitmap_bytes=sum(x['bytes'] for x in original['source_identities']['fit_maps'])
    cumulative=(2*original['moment_logical_read_bytes']+
                original['metadata_logical_read_upper_bytes']+fitmap_bytes+
                original['source_identities']['selection']['capture']['bytes']+
                original['source_identities']['fit_weight']['bytes']+
                original['source_identities']['fit_delta']['bytes'])
    if cumulative>5_000_000_000 or original['projected_F_logical_read_upper_bytes']>1_000_000_000:
        raise ValueError('targeted recovery exceeds cumulative read allowance')
    receipt=dict(schema='bodily_selection_inputs_recovery/1',
        status='registered_before_recovery',original_registration_sha256=sha(OUT/'registration.json'),
        first_failure_sha256=sha(OUT/'failure.json'),
        original_code_sha256=original['code_sha256'],recovery_code_sha256=sha(__file__),
        diagnosed_error='post-write manifest path passed as str instead of Path',
        no_full_F_or_projection_rebuild=True,
        second_moment_logical_read_bytes=original['moment_logical_read_bytes'],
        second_fitmap_bytes=fitmap_bytes,
        second_fit_weight_delta_upper_bytes=(
            original['source_identities']['fit_weight']['bytes']+
            original['source_identities']['fit_delta']['bytes']),
        cumulative_moment_metadata_upper_bytes=cumulative,
        cumulative_projected_F_upper_bytes=original['projected_F_logical_read_upper_bytes'],
        acceptance='exact retained chunk readback against source and 64-node original-moment RHS oracle')
    save_new(OUT/'recovery_registration.json',receipt)
    return receipt


def recover():
    """Verify existing outputs using one bounded source pass; do not rebuild."""
    recovery=read_json(OUT/'recovery_registration.json')
    reg=read_json(OUT/'registration.json',128_000)
    if (recovery.get('original_registration_sha256')!=sha(OUT/'registration.json') or
            recovery.get('first_failure_sha256')!=sha(OUT/'failure.json') or
            recovery.get('recovery_code_sha256')!=sha(__file__)):
        raise ValueError('frozen recovery binding differs')
    expected=({'registration.json','failure.json','recovery_registration.json',
               'selection_to_release.npy','fit_H8_rhs_compact.npy'}|
              {f'chunk_{i:05d}.npz' for i in range(CHUNKS)})
    if {p.name for p in OUT.iterdir()}!=expected:
        raise ValueError('retained partial output differs before recovery')
    started=time.monotonic();cpu=time.process_time();io_before=io()
    minimum_available,_=guard(initial=True);peak_rss=0
    manifest=read_json(SEL/'manifest.json')
    ids=np.load(manifest['files']['capture']['path'],mmap_mode='r',allow_pickle=False)
    order=np.argsort(ids,kind='stable');sorted_ids=np.asarray(ids[order])
    if len(np.unique(sorted_ids))!=SELECTION_ROWS:
        raise ValueError('selection capture IDs changed or duplicate')
    seen=np.zeros(SELECTION_ROWS,bool)
    mapping=np.load(OUT/'selection_to_release.npy',mmap_mode='r',allow_pickle=False)
    if mapping.shape!=(SELECTION_ROWS,) or mapping.dtype!=np.int32:
        raise ValueError('retained selection mapping header differs')
    fit_h8=np.load(PROJECTION/'fit_H8.npy',mmap_mode='r',allow_pickle=False)
    fit_weight=np.load(FIT/'weight.npy',mmap_mode='r',allow_pickle=False)
    fit_delta=np.load(FIT/'delta.npy',mmap_mode='r',allow_pickle=False)
    observed=np.load(F/'cache/global_nodes.npy',mmap_mode='r',allow_pickle=False)
    positions=np.linspace(0,OBS_NODES-1,64,dtype=np.int64)
    oracle_nodes=np.asarray(observed[positions]);oracle=np.zeros((64,8),np.float64)
    files=[];offset=0;rows_total=0;candidates_total=0
    for i in range(CHUNKS):
        a,r=guard();minimum_available=min(minimum_available,a);peak_rss=max(peak_rss,r)
        moment=MOMENTS/f'chunk_{i:05d}.npz'
        if _identity(moment)!=reg['source_identities']['moments'][i]:
            raise ValueError(f'original moment {i} identity changed')
        with np.load(moment,allow_pickle=False) as z:
            source={name:z[name] for name in NEEDED_MOMENT}
        fitmap_path=FITMAP/f'fit_rows_{i:05d}.npy'
        if _identity(fitmap_path)!=reg['source_identities']['fit_maps'][i]:
            raise ValueError(f'fit row mapping {i} identity changed')
        fitmap=np.load(fitmap_path,mmap_mode='r',allow_pickle=False)
        selected=_map_selection(source['capture_id'],source['candidate_ptr'],
            source['u'],source['v'],source['first'],source['second'],
            sorted_ids,order,seen,offset)
        if not np.array_equal(mapping[selected['selection_index']],selected['release_row']):
            raise ValueError(f'retained selection-to-release mapping differs at chunk {i}')
        target=OUT/f'chunk_{i:05d}.npz'
        with np.load(target,allow_pickle=False) as z:
            if set(z.files)!=set(selected) or any(not np.array_equal(z[key],value)
                                                    for key,value in selected.items()):
                raise ValueError(f'retained selection moments differ at chunk {i}')
        _oracle_update(oracle,oracle_nodes,fitmap,source['candidate_ptr'],
                       source['u'],source['v'],source['first'],fit_h8,
                       fit_weight,fit_delta,reg['normalizer_G'])
        files.append(dict(path=str(target),sha256=sha(target),identity=_identity(target),
                          rows=len(selected['selection_index']),candidates=len(selected['u'])))
        rows_total+=len(selected['selection_index']);candidates_total+=len(selected['u'])
        offset+=len(source['capture_id'])
    if offset!=reg['rows']['release'] or rows_total!=SELECTION_ROWS or not seen.all():
        raise ValueError('retained selection population incomplete')
    rhs_path=OUT/'fit_H8_rhs_compact.npy'
    rhs=np.load(rhs_path,mmap_mode='r',allow_pickle=False)
    if rhs.shape!=(OBS_NODES,8) or rhs.dtype!=np.float64:
        raise ValueError('retained compact RHS header differs')
    difference=rhs[positions]-oracle
    max_abs=float(np.max(np.abs(difference),initial=0.))
    max_scaled=float(np.max(np.abs(difference)/
        (1e-12+1e-10*np.maximum(np.abs(rhs[positions]),np.abs(oracle))),initial=0.))
    relative=float(np.linalg.norm(difference)/np.linalg.norm(oracle))
    if not np.isfinite(relative) or max_scaled>1. or relative>1e-10:
        raise ValueError(f'original-moment RHS oracle differs: {max_scaled}, {relative}')
    for name,identity in reg['source_identities']['selection'].items():
        if _identity(Path(manifest['files'][name]['path']))!=identity:
            raise ValueError(f'selection {name} source changed')
    for name,identity in reg['source_identities']['projection'].items():
        if _identity(PROJECTION/f'{name}_H8.npy')!=identity:
            raise ValueError(f'{name} projected source changed')
    for name,identity in reg['source_identities']['F'].items():
        if _identity(F/'cache'/f'{name}.npy')!=identity:
            raise ValueError(f'first-moment {name} source changed')
    output_bytes=(sum(item['identity']['bytes'] for item in files)+
                  _identity(OUT/'selection_to_release.npy')['bytes']+_identity(rhs_path)['bytes'])
    if output_bytes>reg['output_upper_bytes']:
        raise OSError('retained output exceeds registered allowance')
    current_io=io()
    result=dict(status='complete_after_targeted_recovery',
        original_registration_sha256=sha(OUT/'registration.json'),
        recovery_registration_sha256=sha(OUT/'recovery_registration.json'),
        retained_failure_sha256=sha(OUT/'failure.json'),
        selection_rows=rows_total,selection_candidates=candidates_total,release_rows=offset,
        selection_to_release_sha256=sha(OUT/'selection_to_release.npy'),
        projected_fit_rhs_sha256=sha(rhs_path),moment_chunk_outputs=files,
        independent_oracle=dict(nodes=oracle_nodes.tolist(),max_absolute=max_abs,
                                max_scaled=max_scaled,relative_l2=relative),
        first_attempt_failure='post-write Path type error, preserved',
        cumulative_input_bounds=recovery,output_bytes=output_bytes,
        wall_s=time.monotonic()-started,cpu_s=time.process_time()-cpu,
        peak_rss_bytes=max(peak_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        minimum_host_available_bytes=min(minimum_available,available()),
        physical_io={key:current_io[key]-io_before[key] for key in current_io})
    save_new(OUT/'complete.json',result)
    return result


class SelectionInputs:
    """Read completed filtered attachment chunks and original selection metadata."""
    def __init__(self,root=OUT):
        self.root=Path(root)
        self.receipt=read_json(self.root/'complete.json',128_000)
        if self.receipt.get('status') not in ('complete','complete_after_targeted_recovery') or self.receipt.get('selection_rows')!=SELECTION_ROWS:
            raise ValueError('completed selection attachment stream required')
        self.manifest=read_json(SEL/'manifest.json')
        self.cells=np.load(self.manifest['files']['cells']['path'],mmap_mode='r',allow_pickle=False)
        self.weight=np.load(self.manifest['files']['weight']['path'],mmap_mode='r',allow_pickle=False)
        self.delta=np.load(self.manifest['files']['delta']['path'],mmap_mode='r',allow_pickle=False)
    def chunks_factory(self):
        for item in self.receipt['moment_chunk_outputs']:
            path=Path(item['path'])
            if _identity(path)!=item['identity']:
                raise ValueError('filtered selection chunk changed')
            with np.load(path,allow_pickle=False) as z:
                ids=z['selection_index']
                moments={name:z[name] for name in ('candidate_ptr','u','v','first','second')}
            cells=np.asarray(self.cells[ids],np.float64)
            g=np.asarray(self.weight[ids],np.float64)*np.asarray(self.delta[ids],np.float64)
            yield AttachmentChunk.from_mapping(moments,cells,g),ids
    def compact_fit_rhs(self):
        path=self.root/'fit_H8_rhs_compact.npy'
        if sha(path)!=self.receipt['projected_fit_rhs_sha256']:
            raise ValueError('compact H8 RHS changed')
        return np.load(path,mmap_mode='r',allow_pickle=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','run','register-recovery','recover'))
    action=parser.parse_args().mode
    result=(prepare() if action=='prepare' else run() if action=='run' else
            register_recovery() if action=='register-recovery' else recover())
    print(json.dumps(result,sort_keys=True,indent=2))
