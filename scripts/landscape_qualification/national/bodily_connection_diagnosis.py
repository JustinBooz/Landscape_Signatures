"""Full latent-cohort metadata and retained-graph envelope diagnosis.

No image payload, visual outcome, inferred route, or attachment is produced.
Nearest-node distance is an upper bound on nearest-segment distance, not an
exact connector distance.
"""
from __future__ import annotations

import json
import os
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
DOMAIN = ROOT/'bodily_network_field_20270101/domain'
GRAPH = ROOT/'national_network_conditioning_20261230/graph'
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/places/capture_locations.parquet')
OUT = ROOT/'bodily_network_field_20270101/solver_revision/connections'
FIELDS = ('capture_id', 'capture_e', 'capture_n', 'source_code', 'capture_track', 'status')
RELEASE_FIELDS = ('capture_id','coord_basis','coord_discrepancy_m','half',
                  'development_only','population','dev_sample','capture_supported')


def envelope(x):
    return [float(np.min(x)), float(np.max(x))]


def proc_io():
    return {k: int(v) for line in Path('/proc/self/io').read_text().splitlines()
            for k,v in [line.split(':',1)]}


def run():
    start=time.monotonic(); io0=proc_io()
    files=sorted(DOMAIN.glob('chunk_*.npz'))
    if len(files)!=96: raise RuntimeError('Domain chunk count differs')
    records=[]; chunks=Counter()
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            idx=np.flatnonzero(z['status']==4)
            if len(idx):
                records.append(np.column_stack([z[k][idx] for k in FIELDS[:5]]))
            chunks[path.name]=len(idx)
    data=np.concatenate(records)
    ids=data[:,0].astype(np.int64); xy=data[:,1:3].astype(np.float64)
    source=data[:,3].astype(np.int8); track=data[:,4].astype(np.int8)
    if len(ids)!=102946 or len(np.unique(ids))!=len(ids) or not np.isfinite(xy).all():
        raise RuntimeError('Latent cohort binding differs')
    order=np.argsort(ids); sorted_ids=ids[order]
    release_meta={k:np.empty(len(ids),dtype=np.float64 if k=='coord_discrepancy_m' else np.int8)
                  for k in RELEASE_FIELDS[1:]}
    found=np.zeros(len(ids),np.bool_)
    pf=pq.ParquetFile(RELEASE)
    for batch in pf.iter_batches(batch_size=250000,columns=RELEASE_FIELDS):
        p=batch.to_pydict(); batch_ids=np.asarray(p['capture_id'],np.int64)
        loc=np.searchsorted(sorted_ids,batch_ids)
        hit=(loc<len(ids)) & (sorted_ids[np.minimum(loc,len(ids)-1)]==batch_ids)
        if not np.any(hit): continue
        dest=order[loc[hit]]
        if np.any(found[dest]): raise RuntimeError('Duplicate release ID')
        found[dest]=True
        for k in RELEASE_FIELDS[1:]: release_meta[k][dest]=np.asarray(p[k])[hit]
    if not found.all(): raise RuntimeError('Some latent IDs absent from release')

    nodes=np.load(GRAPH/'nodes.npy',mmap_mode='r',allow_pickle=False)
    node_xy=np.column_stack((nodes['x'],nodes['y']))
    graph_e=envelope(node_xy[:,0]);graph_n=envelope(node_xy[:,1])
    tree=cKDTree(node_xy)
    node_distance,node_index=tree.query(xy,k=1,workers=4)
    del tree,node_xy
    cell=np.floor(xy/20000).astype(np.int32)
    cell_counts=Counter((int(s),int(c[0]),int(c[1])) for s,c in zip(source,cell))
    source_stats={}
    for s in np.unique(source):
        mask=source==s
        source_stats[str(int(s))]=dict(count=int(mask.sum()),e=envelope(xy[mask,0]),
            n=envelope(xy[mask,1]),track_counts={str(int(t)):int(np.sum(mask&(track==t))) for t in np.unique(track)},
            distinct_20km_cells=sum(k[0]==s for k in cell_counts),
            nearest_node_distance_m_quantiles=np.quantile(node_distance[mask],[0,.1,.25,.5,.75,.9,.99,1]).tolist())
    release_stats={}
    for k in RELEASE_FIELDS[1:]:
        v=release_meta[k]
        if k=='coord_discrepancy_m':
            release_stats[k]=dict(finite=int(np.isfinite(v).sum()),quantiles=np.quantile(v[np.isfinite(v)],[0,.5,.9,.99,1]).tolist() if np.isfinite(v).any() else [])
        else: release_stats[k]={str(int(code)):int(np.count_nonzero(v==code)) for code in np.unique(v)}
    outside=(xy[:,0]<graph_e[0])|(xy[:,0]>graph_e[1])|(xy[:,1]<graph_n[0])|(xy[:,1]>graph_n[1])
    io1=proc_io()
    report=dict(schema='bodily_connection_diagnosis/1',status='complete',population=len(ids),
        source_stats=source_stats,release_metadata=release_stats,
        latent_bbox_lv95=dict(e=envelope(xy[:,0]),n=envelope(xy[:,1])),
        graph_endpoint_bbox_lv95=dict(e=graph_e,n=graph_n),
        outside_graph_endpoint_bbox=int(outside.sum()),
        graph_segment_count=17907903,graph_node_count=len(nodes),
        graph_bounds_basis='all original nodes; every original segment endpoint is a retained node',
        nearest_node_upper_bound_m_quantiles=np.quantile(node_distance,[0,.01,.1,.25,.5,.75,.9,.99,1]).tolist(),
        nearest_node_upper_bound_le_10km=int(np.count_nonzero(node_distance<=10000)),
        nearest_node_upper_bound_gt_10km=int(np.count_nonzero(node_distance>10000)),
        distinct_source_20km_cells=len(cell_counts),
        top_source_20km_cells=[dict(source=s,cell_e=e,cell_n=n,count=c) for (s,e,n),c in cell_counts.most_common(30)],
        chunk_counts=dict(chunks),
        logical_input_upper_bytes=sum(p.stat().st_size for p in files)+RELEASE.stat().st_size+(GRAPH/'nodes.npy').stat().st_size,
        process_io_delta={k:io1[k]-io0[k] for k in io0.keys()&io1.keys()},
        wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        interpretation='All latent release locations retained. Node distances are upper bounds on exact segment distance; no connector assigned. Release flags are reported verbatim, not converted to protected model roles.')
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'diagnosis.json'; tmp=OUT/'diagnosis.json.tmp'
    if path.exists() or tmp.exists(): raise RuntimeError('Output exists')
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x))))+'\n')
    os.replace(tmp,path)
    print(json.dumps({k:report[k] for k in ('population','outside_graph_endpoint_bbox','nearest_node_upper_bound_m_quantiles','nearest_node_upper_bound_le_10km','wall_seconds','peak_rss_kib','process_io_delta')}),flush=True)


if __name__=='__main__': run()
