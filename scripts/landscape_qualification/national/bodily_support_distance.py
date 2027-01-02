"""Exact node distance to positive-weight training attachment intervals.

The graph is undirected for the bodily-navigation proxy, but only actual OSM
node identities connect segments. Interval positions use saved physical t0/t1
and each segment's original length_m. A virtual source initializes endpoint
distances; one sparse Dijkstra propagates them through every component.
Disconnected nodes remain +inf. This module never opens visual outcomes.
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
from scipy.sparse.csgraph import dijkstra

from scripts.landscape_qualification.national.bodily_attachment_moments import KIND_INTERVAL, KIND_ATOMIC
from scripts.landscape_qualification.national.bodily_fit_inputs import BASE, FullGraphFitInputs


OUT=BASE/'support_distance_v1'
GRAPH=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
           'bodily_network_field_20270101/graph_union_v1')
EXPECTED_BINDING='3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d'
INTERVAL_DTYPE=np.dtype([('segment_row','<i4'),('t0','<f8'),('t1','<f8')])
START_AVAILABLE=32<<30
FLOOR_AVAILABLE=16<<30
RSS_LIMIT=32<<30
DISK_FLOOR=100_000_000_000
BELLMAN_ABS_M=1e-7
BELLMAN_REL=1e-10


def _sha(path: Path, block=8<<20):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(block):h.update(b)
    return h.hexdigest()


def _atomic(path: Path, obj: dict):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def _identity(path: Path):
    s=path.stat()
    return dict(path=str(path.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns,
                device=s.st_dev,inode=s.st_ino)


def _available():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def _rss():
    with open('/proc/self/statm') as f:return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')


def _guard(initial=False):
    a,r=_available(),_rss()
    if a<(START_AVAILABLE if initial else FLOOR_AVAILABLE) or r>RSS_LIMIT:
        raise MemoryError(f'support-distance resource guard: available={a}, rss={r}')
    return dict(available_bytes=a,rss_bytes=r)


def endpoint_seeds(n_nodes,segments,intervals):
    """Initialize shortest physical distance from each endpoint to support."""
    seed=np.full(n_nodes,np.inf,np.float64)
    if not len(intervals):return seed
    row=np.asarray(intervals['segment_row'],np.int64)
    if np.any(row<0) or np.any(row>=len(segments)):
        raise ValueError('support segment outside graph')
    seg=segments[row]
    t0=np.asarray(intervals['t0'],np.float64)
    t1=np.asarray(intervals['t1'],np.float64)
    L=np.asarray(seg['length_m'],np.float64)
    if (np.any(~np.isfinite(t0)) or np.any(~np.isfinite(t1)) or
            np.any(t0<0) or np.any(t1>1) or np.any(t0>t1) or
            np.any(~np.isfinite(L)) or np.any(L<=0)):
        raise ValueError('invalid physical support interval')
    np.minimum.at(seed,seg['u'],L*t0)
    np.minimum.at(seed,seg['v'],L*(1-t1))
    return seed


def virtual_source_distances(n_nodes,segments,seed):
    """Single-source sparse Dijkstra; duplicate parallel CSR entries are kept."""
    seed=np.asarray(seed,np.float64)
    if seed.shape!=(n_nodes,) or np.any(seed<0) or np.any(np.isnan(seed)):
        raise ValueError('invalid node seed distances')
    u=np.asarray(segments['u'],np.int32);v=np.asarray(segments['v'],np.int32)
    L=np.asarray(segments['length_m'],np.float64)
    if (np.any(u<0) or np.any(v<0) or np.any(u>=n_nodes) or np.any(v>=n_nodes) or
            np.any(~np.isfinite(L)) or np.any(L<=0)):
        raise ValueError('invalid original graph endpoint or physical length')
    finite=np.flatnonzero(np.isfinite(seed)).astype(np.int32)
    if not len(finite):return np.full(n_nodes,np.inf,np.float64)
    # CSR's three-array constructor retains parallel edges; a COO conversion
    # would sum duplicate weights and would give wrong shortest paths.
    src=np.concatenate((u,v))
    dst=np.concatenate((v,u))
    w=np.concatenate((L,L))
    order=np.argsort(src,kind='stable')
    count=np.bincount(src,minlength=n_nodes)
    ptr=np.empty(n_nodes+2,np.int64);ptr[0]=0
    np.cumsum(count,out=ptr[1:-1])
    ptr[-1]=ptr[-2]+len(finite)
    indices=np.empty(len(dst)+len(finite),np.int32)
    data=np.empty(len(w)+len(finite),np.float64)
    indices[:len(dst)]=dst[order];data[:len(w)]=w[order]
    indices[len(dst):]=finite;data[len(w):]=seed[finite]
    graph=sp.csr_matrix((data,indices,ptr),shape=(n_nodes+1,n_nodes+1))
    if graph.nnz!=2*len(segments)+len(finite):
        raise ValueError('parallel or virtual edges were lost')
    distances=np.asarray(dijkstra(graph,directed=True,indices=n_nodes),np.float64)[:n_nodes]
    if np.any(distances<0) or np.any(np.isnan(distances)):
        raise FloatingPointError('invalid shortest-path distance')
    if np.any(distances[finite]>seed[finite]+1e-9):
        raise ValueError('virtual-source seed not respected')
    return distances


def verify_bellman_distances(segments,seed,saved_distance,*,tile=250_000):
    """Independently check every saved node against all incident segments.

    For a nonnegative undirected graph with virtual-source endpoint costs, the
    shortest-distance vector is the unique finite solution of this recurrence
    in every seeded component. Unseeded components must remain infinite.
    """
    d=np.asarray(saved_distance,np.float64)
    s=np.asarray(seed,np.float64)
    if d.ndim!=1 or s.shape!=d.shape or np.any(np.isnan(d)) or np.any(d<0):
        raise ValueError('invalid saved node distance for Bellman check')
    rhs=s.copy()
    for lo in range(0,len(segments),tile):
        hi=min(len(segments),lo+tile)
        part=segments[lo:hi]
        u=np.asarray(part['u'],np.int64);v=np.asarray(part['v'],np.int64)
        length=np.asarray(part['length_m'],np.float64)
        if (np.any(u<0) or np.any(v<0) or np.any(u>=len(d)) or np.any(v>=len(d)) or
                np.any(~np.isfinite(length)) or np.any(length<=0)):
            raise ValueError('invalid graph segment in Bellman check')
        np.minimum.at(rhs,u,d[v]+length)
        np.minimum.at(rhs,v,d[u]+length)
    finite=np.isfinite(d)
    if not np.array_equal(finite,np.isfinite(rhs)):
        raise ValueError('Bellman finite/infinite component consistency failed')
    err=np.abs(d[finite]-rhs[finite])
    limit=BELLMAN_ABS_M+BELLMAN_REL*np.maximum(np.abs(d[finite]),np.abs(rhs[finite]))
    scaled=np.divide(err,limit,out=np.zeros_like(err),where=limit>0)
    max_abs=float(np.max(err,initial=0.))
    max_scaled=float(np.max(scaled,initial=0.))
    if max_scaled>1.:
        raise ValueError(f'Bellman optimality failed: max absolute {max_abs} m, '
                         f'max scaled {max_scaled}')
    return dict(max_absolute_error_m=max_abs,max_scaled_error=max_scaled,
                finite_nodes=int(finite.sum()),infinite_nodes=int((~finite).sum()),
                checked_segments=len(segments),absolute_tolerance_m=BELLMAN_ABS_M,
                relative_tolerance=BELLMAN_REL)


def query_interval_distance(segment_row,t0,t1,segments,node_distance,
                            sorted_support,support_ptr):
    """Exact distance from a query interval, including same-segment shortcuts."""
    s=int(segment_row);a=float(t0);b=float(t1)
    if s<0 or s>=len(segments) or not np.isfinite([a,b]).all() or not 0<=a<=b<=1:
        raise ValueError('invalid query interval')
    seg=segments[s];L=float(seg['length_m'])
    if not np.isfinite(L) or L<=0:raise ValueError('invalid segment length')
    result=min(a*L+node_distance[int(seg['u'])],
               (1-b)*L+node_distance[int(seg['v'])])
    for item in sorted_support[int(support_ptr[s]):int(support_ptr[s+1])]:
        gap=max(0.,float(item['t0'])-b,a-float(item['t1']))
        result=min(result,L*gap)
    return float(result)


def _spec(adapter,graph_root,expected_binding):
    if adapter.binding_sha256!=expected_binding:
        raise ValueError('fit input binding differs')
    root=Path(graph_root);manifest=root/'manifest.json'
    if _sha(manifest)!=adapter.binding['graph_sha256']:
        raise ValueError('graph manifest SHA differs from fit binding')
    if manifest.stat().st_size>32_000:raise ValueError('oversized graph manifest')
    graph=json.loads(manifest.read_text())
    n=int(graph['nodes']);m=int(graph['segments'])
    if n!=adapter.nodes or m<1:raise ValueError('graph dimensions differ')
    files={name:_identity(root/name) for name in ('nodes.npy','segments.npy')}
    for name in files:
        if files[name]['bytes']!=graph['outputs'][name]['bytes']:
            raise ValueError(f'graph {name} size differs')
    moments=sum(adapter.file_identities[f'moment_{i:05d}']['bytes'] for i in range(adapter.chunks))
    maps=sum(adapter.file_identities[f'fit_rows_{i:05d}']['bytes'] for i in range(adapter.chunks))
    max_intervals=int(json.loads((adapter.union_root/'moments/complete.json').read_text())['candidates'])
    outputs=dict(node_distance_bytes=n*8,support_intervals_upper_bytes=max_intervals*INTERVAL_DTYPE.itemsize,
                 temporary_unsorted_intervals_upper_bytes=max_intervals*INTERVAL_DTYPE.itemsize,
                 support_ptr_bytes=(m+1)*8)
    return dict(schema='bodily_support_distance/1',status='registered_before_run',
        fit_binding_sha256=expected_binding,graph_sha256=adapter.binding['graph_sha256'],
        graph_files=files,graph_output_sha256={name:graph['outputs'][name]['sha256'] for name in files},
        fit_rows=adapter.fit_rows,nodes=n,segments=m,chunk_count=adapter.chunks,
        interval_policy='all positive-g original fit candidates with kind interval or atomic; exact saved t0/t1',
        topology_policy='undirected actual node IDs; parallel segments retained; no XY joins or access filter',
        metric='shortest physical segment arclength in metres to nearest saved fit interval',
        code_sha256={name:_sha(Path(__file__).with_name(name)) for name in
            ('bodily_support_distance.py','bodily_fit_inputs.py','bodily_attachment_moments.py')},
        forecast=dict(input_graph_bytes=sum(v['bytes'] for v in files.values()),
                      graph_hash_action_bellman_logical_upper_bytes=3*sum(v['bytes'] for v in files.values()),
                      input_moments_bytes=moments,input_fit_map_bytes=maps,
                      input_fit_weight_delta_bytes=sum(adapter.file_identities[k]['bytes']
                                                       for k in ('weight','delta')),
                      output=outputs,graph_directed_entries=2*m,
                      csr_indices_bytes=4*(2*m+2*n),
                      csr_weights_bytes=8*(2*m+2*n),
                      csr_ptr_bytes=8*(n+2),
                      sorting_index_bytes=8*(2*m),bellman_rhs_bytes=n*8,
                      node_distance_readback_and_hash_bytes=2*n*8,
                      rss_limit_bytes=RSS_LIMIT,global_available_floor_bytes=FLOOR_AVAILABLE,
                      disk_floor_bytes=DISK_FLOOR),
        acceptance=dict(all_fit_maps_used=True,all_components=True,disconnected_inf=True,
                        no_outcomes=True,one_virtual_source_dijkstra=True,
                        endpoint_seed_exact_interval_arclength=True,
                        long_edge_interior_fixture=True,parallel_fixture=True,
                        full_graph_bellman_optimality=True,
                        bellman_absolute_tolerance_m=BELLMAN_ABS_M,
                        bellman_relative_tolerance=BELLMAN_REL))


def prepare(adapter,output_dir,*,graph_root=GRAPH,expected_binding=EXPECTED_BINDING):
    spec=_spec(adapter,graph_root,expected_binding)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    reg=output_dir/'registration.json'
    if reg.exists():
        if json.loads(reg.read_text())!=spec:raise ValueError('support registration differs')
    elif any(output_dir.iterdir()):raise ValueError('unregistered output present')
    else:_atomic(reg,spec)
    prep=dict(status='prepared_not_launched',registration_sha256=_sha(reg),
              reason='root must review national resources and exact source binding')
    q=output_dir/'preparation.json'
    if q.exists():
        if json.loads(q.read_text())!=prep:raise ValueError('preparation differs')
    else:_atomic(q,prep)
    return spec


def _fit_support(adapter,segments,raw,seed):
    """One bound moment/mapping pass; return the number of saved support rows."""
    adapter._assert_file('weight');adapter._assert_file('delta')
    weight=np.load(adapter.paths['weight'],mmap_mode='r',allow_pickle=False)
    delta=np.load(adapter.paths['delta'],mmap_mode='r',allow_pickle=False)
    if weight.shape!=(adapter.fit_rows,) or delta.shape!=(adapter.fit_rows,):
        raise ValueError('fit weight/delta shape differs')
    used=0;fit_rows_seen=0;positive_fit_rows=0;min_available=2**63-1;peak_rss=0
    seen=np.zeros(adapter.fit_rows,bool)
    for i in range(adapter.chunks):
        mk=f'moment_{i:05d}';fk=f'fit_rows_{i:05d}'
        adapter._assert_file(mk);adapter._assert_file(fk)
        fitmap=np.load(adapter.paths[fk],mmap_mode='r',allow_pickle=False)
        with np.load(adapter.paths[mk],allow_pickle=False) as z:
            ptr=np.asarray(z['candidate_ptr'],np.int64)
            edge=np.asarray(z['source_segment_row'],np.int32)
            t0=np.asarray(z['t0'],np.float64)
            t1=np.asarray(z['t1'],np.float64)
            kind=np.asarray(z['kind'],np.uint8)
        if (fitmap.shape!=(len(ptr)-1,) or ptr[0]!=0 or ptr[-1]!=len(edge) or
                np.any(np.diff(ptr)<0) or any(len(a)!=len(edge) for a in (t0,t1,kind))):
            raise ValueError(f'moment/map shape differs in chunk {i}')
        fit_row=np.asarray(fitmap>=0)
        ids=np.asarray(fitmap[fit_row],np.int64)
        if len(ids) and (ids.min()<0 or ids.max()>=adapter.fit_rows):
            raise ValueError('mapped fit row outside registered population')
        if np.any(seen[ids]) or len(np.unique(ids))!=len(ids):
            raise ValueError('duplicated original fit row')
        seen[ids]=True
        fit_rows_seen+=len(ids)
        positive=np.zeros(len(fitmap),bool)
        g=np.asarray(weight[ids],np.float64)*np.asarray(delta[ids],np.float64)
        if np.any(~np.isfinite(g)) or np.any(g<0):
            raise ValueError('invalid original fit weight')
        positive[fit_row]=g>0
        positive_fit_rows+=int(positive.sum())
        capture=np.searchsorted(ptr[1:],np.arange(len(edge)),side='right')
        active=positive[capture] & ((kind==KIND_INTERVAL)|(kind==KIND_ATOMIC))
        if np.any(positive & (np.bincount(capture[active],minlength=len(fitmap))==0)):
            raise ValueError('positive original fit row lacks a support interval')
        for lo in range(0,len(edge),8192):
            hi=min(len(edge),lo+8192);keep=active[lo:hi]
            if not np.any(keep):continue
            rows=edge[lo:hi][keep]
            a=t0[lo:hi][keep];b=t1[lo:hi][keep]
            if np.any(rows<0) or np.any(rows>=len(segments)):
                raise ValueError('fit interval segment outside graph')
            seg=segments[rows]
            L=np.asarray(seg['length_m'],np.float64)
            if (np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)) or
                    np.any(a<0) or np.any(a>b) or np.any(b>1) or
                    np.any(~np.isfinite(L)) or np.any(L<=0)):
                raise ValueError('invalid saved positive-weight physical interval')
            count=len(rows)
            raw[used:used+count]['segment_row']=rows
            raw[used:used+count]['t0']=a
            raw[used:used+count]['t1']=b
            used+=count
            np.minimum.at(seed,seg['u'],a*L)
            np.minimum.at(seed,seg['v'],(1-b)*L)
        adapter._assert_file(mk);adapter._assert_file(fk)
        health=_guard();min_available=min(min_available,health['available_bytes'])
        peak_rss=max(peak_rss,health['rss_bytes'])
        print(json.dumps(dict(phase='support_intervals',chunk=i+1,total_chunks=adapter.chunks,
                              saved_intervals=used,**health)),flush=True)
    if fit_rows_seen!=adapter.fit_rows or not seen.all() or not used:
        raise ValueError('original fit population/support not fully represented')
    return dict(fit_rows_seen=fit_rows_seen,positive_fit_rows=positive_fit_rows,
                saved_intervals=used,seeded_nodes=int(np.isfinite(seed).sum()),
                minimum_available_bytes=min_available,peak_rss_bytes=peak_rss)


def run(adapter,output_dir,*,graph_root=GRAPH,expected_binding=EXPECTED_BINDING):
    output_dir=Path(output_dir);graph_root=Path(graph_root)
    spec=_spec(adapter,graph_root,expected_binding)
    reg=output_dir/'registration.json';prep=output_dir/'preparation.json'
    if (not reg.exists() or json.loads(reg.read_text())!=spec or not prep.exists() or
            json.loads(prep.read_text()).get('registration_sha256')!=_sha(reg)):
        raise ValueError('support-distance registration/preparation differs')
    if any((output_dir/name).exists() for name in ('partial','cache','complete.json')):
        raise ValueError('partial/completed support output exists; preserve for diagnosis')
    _guard(initial=True)
    output_max=sum(spec['forecast']['output'].values())+20_000_000
    fs=os.statvfs(output_dir)
    if fs.f_bavail*fs.f_frsize-output_max<DISK_FLOOR:
        raise OSError('support output would breach disk floor')
    started=time.monotonic()
    for name in ('nodes.npy','segments.npy'):
        if _sha(graph_root/name)!=spec['graph_output_sha256'][name]:
            raise ValueError(f'graph {name} SHA differs from bound manifest')
    nodes=np.load(graph_root/'nodes.npy',mmap_mode='r',allow_pickle=False)
    segments=np.load(graph_root/'segments.npy',mmap_mode='r',allow_pickle=False)
    if len(nodes)!=spec['nodes'] or len(segments)!=spec['segments']:
        raise ValueError('bound graph shape differs')
    partial=output_dir/'partial';partial.mkdir()
    upper=int(json.loads((adapter.union_root/'moments/complete.json').read_text())['candidates'])
    raw_path=partial/'intervals_unsorted.bin'
    with raw_path.open('wb') as f:f.truncate(upper*INTERVAL_DTYPE.itemsize)
    raw=np.memmap(raw_path,mode='r+',dtype=INTERVAL_DTYPE,shape=(upper,))
    seed=np.full(adapter.nodes,np.inf,np.float64)
    meta=_fit_support(adapter,segments,raw,seed)
    count=meta['saved_intervals'];raw.flush()
    order=np.argsort(raw[:count]['segment_row'],kind='stable')
    intervals=np.lib.format.open_memmap(partial/'support_intervals.npy',mode='w+',
                                         dtype=INTERVAL_DTYPE,shape=(count,))
    for lo in range(0,count,500_000):
        hi=min(count,lo+500_000);intervals[lo:hi]=raw[order[lo:hi]]
    intervals.flush();del raw,order
    raw_path.unlink()
    counts=np.bincount(np.asarray(intervals['segment_row'],np.int64),minlength=len(segments))
    support_ptr=np.empty(len(segments)+1,np.int64);support_ptr[0]=0
    np.cumsum(counts,out=support_ptr[1:])
    if support_ptr[-1]!=count:raise ValueError('support interval index lost rows')
    np.save(partial/'support_ptr.npy',support_ptr)
    # Retain parallel segments as separate CSR entries. The virtual source is
    # the only extra graph node and is never written to the node-distance file.
    distance=virtual_source_distances(adapter.nodes,segments,seed)
    if np.any(np.isfinite(seed)&(~np.isfinite(distance))):
        raise ValueError('seeded node became disconnected')
    dist_out=np.lib.format.open_memmap(partial/'node_distance_m.npy',mode='w+',
                                        dtype=np.float64,shape=(adapter.nodes,))
    dist_out[:]=distance;dist_out.flush()
    del dist_out,intervals
    saved=np.load(partial/'node_distance_m.npy',mmap_mode='r',allow_pickle=False)
    bellman=verify_bellman_distances(segments,seed,saved)
    del saved
    for name in ('nodes.npy','segments.npy'):
        if _identity(graph_root/name)!=spec['graph_files'][name]:
            raise ValueError(f'graph {name} changed during computation')
    for key in adapter.file_identities:adapter._assert_file(key)
    hashes={name:_sha(partial/name) for name in ('support_intervals.npy','support_ptr.npy','node_distance_m.npy')}
    os.replace(partial,output_dir/'cache')
    report=dict(status='complete',registration=spec,registration_sha256=_sha(reg),
                support=meta,bellman=bellman,finite_nodes=int(np.isfinite(distance).sum()),
                disconnected_nodes=int(np.isinf(distance).sum()),
                max_finite_distance_m=float(np.max(distance[np.isfinite(distance)])),
                output_sha256=hashes,wall_seconds=time.monotonic()-started,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                minimum_available_bytes=min(meta['minimum_available_bytes'],_available()),
                output_files={name:str(output_dir/'cache'/name) for name in hashes})
    _atomic(output_dir/'complete.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','run'))
    p.add_argument('--output',type=Path,default=OUT)
    a=p.parse_args()
    fn=prepare if a.mode=='prepare' else run
    print(json.dumps(fn(FullGraphFitInputs(),a.output),sort_keys=True,indent=2))


if __name__=='__main__':main()
