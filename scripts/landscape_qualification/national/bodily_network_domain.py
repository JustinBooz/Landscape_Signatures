"""All-road, body-navigation proxy attachments for the national release.

Every finite release capture coordinate is retained. The initial 10 m search is
only an index radius; it expands when needed. OSM road/path direction, foot
access, vehicle one-way, road class and barrier tags are metadata, never
admission filters. No grade-separated paths are connected by XY coincidence.
The output is geometry metadata, not visual scores or a fitted field.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq


N = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230')
R = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
D = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/domain')
COLS = ('capture_id','capture_e','capture_n','capture_track','group_id','source_code')
RADII_M = (10.,100.,500.,2000.,10000.)
AMBIGUITY_MARGIN_M = 1.
INITIAL_CANDIDATE_RADIUS_M = 10.
STATUS = {'unique':1,'multiple':2,'vertical_ambiguous':3,'latent_connector':4,'nonfinite_coordinate':5}
_WORKER_INDEX = None


def file_identity(path):
    st=path.stat()
    return dict(path=str(path),bytes=st.st_size,mtime_ns=st.st_mtime_ns)


def save_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,path)


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


class AllRoadIndex:
    """Read-only retained segment/index arrays; no routing or access policy."""
    def __init__(self,graph_root):
        self.root=Path(graph_root)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        self.segments=np.load(self.root/'segments.npy',mmap_mode='r')
        self.keys=np.load(self.root/'cell_keys.npy',mmap_mode='r')
        self.ptr=np.load(self.root/'cell_ptr.npy',mmap_mode='r')
        self.edges=np.load(self.root/'cell_edges.npy',mmap_mode='r')
        if len(self.segments)!=self.manifest['segments'] or len(self.keys)+1!=len(self.ptr):
            raise RuntimeError('Retained graph index shape differs')

    def candidates(self,x,y,radius):
        cell=self.manifest['cell_size_m']
        cx=np.arange(math.floor((x-radius)/cell),math.floor((x+radius)/cell)+1,dtype=np.int64)
        cy=np.arange(math.floor((y-radius)/cell),math.floor((y+radius)/cell)+1,dtype=np.int64)
        query=((cx[:,None]<<32)|(cy[None,:]&0xffffffff)).ravel()
        pos=np.searchsorted(self.keys,query)
        valid=(pos<len(self.keys))&(self.keys[np.minimum(pos,len(self.keys)-1)]==query)
        pos=pos[valid]
        parts=[self.edges[int(self.ptr[j]):int(self.ptr[j+1])] for j in pos if self.ptr[j+1]>self.ptr[j]]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0,np.int32)

    def project(self,xy):
        xy=np.asarray(xy,np.float64)
        n=len(xy)
        best_edge=np.full(n,-1,np.int32)
        measure=np.full(n,np.nan,np.float64)
        offset=np.full(n,np.nan,np.float64)
        status=np.full(n,STATUS['latent_connector'],np.uint8)
        radius_used=np.full(n,np.nan,np.float64)
        ptr=np.zeros(n+1,np.int64)
        all_ids=[]; all_dist=[]; all_measure=[]; examined=0
        for i,(x,y) in enumerate(xy):
            if not np.isfinite(x) or not np.isfinite(y):
                status[i]=STATUS['nonfinite_coordinate'];ptr[i+1]=ptr[i];continue
            for radius in RADII_M:
                ids=self.candidates(float(x),float(y),radius)
                if not len(ids):continue
                examined+=len(ids)
                seg=self.segments[ids]
                dx=seg['x1']-seg['x0'];dy=seg['y1']-seg['y0']
                denom=dx*dx+dy*dy
                t=np.clip(np.divide((x-seg['x0'])*dx+(y-seg['y0'])*dy,denom,
                                    out=np.zeros(len(seg),np.float64),where=denom>0),0,1)
                distance=np.hypot(x-(seg['x0']+t*dx),y-(seg['y0']+t*dy))
                inside=distance<=radius+1e-9
                if not np.any(inside):continue
                ids=ids[inside];seg=seg[inside];t=t[inside];distance=distance[inside]
                # Search radius finds the nearest edge; the ambiguity margin
                # may reach beyond that first radius. Re-query its full bound
                # so a 10.5 m alternative is retained beside a 9.8 m best.
                margin_radius=float(max(INITIAL_CANDIDATE_RADIUS_M,
                                        np.min(distance)+AMBIGUITY_MARGIN_M))
                if margin_radius>radius+1e-8:
                    ids=self.candidates(float(x),float(y),margin_radius)
                    examined+=len(ids)
                    seg=self.segments[ids]
                    dx=seg['x1']-seg['x0'];dy=seg['y1']-seg['y0']
                    denom=dx*dx+dy*dy
                    t=np.clip(np.divide((x-seg['x0'])*dx+(y-seg['y0'])*dy,denom,
                                        out=np.zeros(len(seg),np.float64),where=denom>0),0,1)
                    distance=np.hypot(x-(seg['x0']+t*dx),y-(seg['y0']+t*dy))
                    inside=distance<=margin_radius+1e-9
                    ids=ids[inside];seg=seg[inside];t=t[inside];distance=distance[inside]
                order=np.lexsort((seg['ordinal'],seg['way_id'],distance))
                ids=ids[order];seg=seg[order];t=t[order];distance=distance[order]
                candidate_threshold=max(INITIAL_CANDIDATE_RADIUS_M,
                                        float(distance[0])+AMBIGUITY_MARGIN_M)
                near=distance<=candidate_threshold+1e-9
                plausible=ids[near]
                best_edge[i]=ids[0];measure[i]=t[0]*seg['length_m'][0]
                offset[i]=distance[0];radius_used[i]=radius
                vertical_states={(raw['bridge'] not in (b'',b'no'),
                                  raw['tunnel'] not in (b'',b'no'),
                                  raw['layer'] or b'0') for raw in seg[near]}
                vertical_conflict=len(vertical_states)>1
                status[i]=STATUS['vertical_ambiguous'] if vertical_conflict else (STATUS['multiple'] if len(plausible)>1 else STATUS['unique'])
                all_ids.append(plausible.astype(np.int32,copy=False))
                all_dist.append(distance[near].astype(np.float64,copy=False))
                all_measure.append((t[near]*seg['length_m'][near]).astype(np.float64,copy=False))
                ptr[i+1]=ptr[i]+len(plausible)
                break
            else:
                ptr[i+1]=ptr[i]
        return dict(edge_index=best_edge,measure_m=measure,offset_m=offset,status=status,
                    radius_used_m=radius_used,candidate_ptr=ptr,
                    candidate_edge_index=np.concatenate(all_ids) if all_ids else np.empty(0,np.int32),
                    candidate_offset_m=np.concatenate(all_dist) if all_dist else np.empty(0,np.float64),
                    candidate_measure_m=np.concatenate(all_measure) if all_measure else np.empty(0,np.float64),
                    examined_segment_rows=np.int64(examined))


def _init_worker(index):
    global _WORKER_INDEX
    _WORKER_INDEX=index


def _project_worker(xy):
    return _WORKER_INDEX.project(xy)


def combine_parts(parts):
    """Combine ordered worker results, shifting ragged candidate pointers."""
    if len(parts)==1:return parts[0]
    keys=('edge_index','measure_m','offset_m','status','radius_used_m',
          'candidate_edge_index','candidate_offset_m','candidate_measure_m')
    result={key:np.concatenate([p[key] for p in parts]) for key in keys}
    counts=[len(p['candidate_edge_index']) for p in parts]
    offsets=np.r_[0,np.cumsum(counts)]
    result['candidate_ptr']=np.concatenate([p['candidate_ptr'][:-1]+offsets[i]
                                             for i,p in enumerate(parts)]+[np.array([offsets[-1]],np.int64)])
    result['examined_segment_rows']=np.int64(sum(int(p['examined_segment_rows']) for p in parts))
    return result


def project_parallel(index,xy,pool=None,workers=1):
    if pool is None or workers==1:return index.project(xy)
    pieces=np.array_split(xy,min(workers,len(xy)))
    return combine_parts(list(pool.map(_project_worker,pieces)))


def benchmark(source,graph,out,per_row_group=1000,workers=1):
    start=time.monotonic()
    pf=pq.ParquetFile(source)
    samples=[]
    selected_payload=0
    for row_group in range(pf.metadata.num_row_groups):
        table=pf.read_row_group(row_group,columns=COLS)
        selected_payload+=sum(pf.metadata.row_group(row_group).column(pf.schema_arrow.names.index(c)).total_compressed_size for c in COLS)
        count=min(per_row_group,table.num_rows)
        index=np.linspace(0,table.num_rows-1,count,dtype=np.int64)
        samples.append({c:table[c].to_numpy(zero_copy_only=False)[index] for c in COLS})
    data={c:np.concatenate([s[c] for s in samples]) for c in COLS}
    xy=np.column_stack((data['capture_e'],data['capture_n']))
    index=AllRoadIndex(graph)
    t_project=time.monotonic()
    if workers==1:
        result=index.project(xy)
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'),
                                 initializer=_init_worker,initargs=(index,)) as pool:
            result=project_parallel(index,xy,pool,workers)
    projection_seconds=time.monotonic()-t_project
    frequencies={name:int(np.sum(result['status']==code)) for name,code in STATUS.items()}
    radii={str(radius):int(np.sum(result['radius_used_m']==radius)) for radius in RADII_M}
    candidate_count=np.diff(result['candidate_ptr'])
    cell_e=np.floor(xy[:,0]/5000).astype(np.int32)
    cell_n=np.floor(xy[:,1]/5000).astype(np.int32)
    occupied=int(len(np.unique(np.column_stack((cell_e,cell_n)),axis=0)))
    rows=pf.metadata.num_rows
    report=dict(schema='national_bodily_network_benchmark/1',status='benchmark_only',
                policy='All retained road/path segments eligible as bidirectional body-navigation proxy; no foot/road-class/oneway/barrier admission filter.',
                candidate_policy='Retain every segment within 10 m when one exists; beyond 10 m retain every segment within 1 m of the nearest observed edge. No candidate cap, no ambiguity discard. Candidate IDs and float64 offsets/measures preserve projected positions. No weights are assigned: uniform per-segment weights would bias dense subdivision; a later protocol must bind physical arclength and attachment-uncertainty weights. These candidates are not physical probabilities.',
                source=file_identity(source),graph_manifest=file_identity(graph/'manifest.json'),
                source_rows=rows,sample_rows=len(xy),sample_method='Deterministic evenly spaced rows within every release parquet row group; engineering throughput sample, not scientific evaluation.',
                sample_occupied_lv95_5km_cells=occupied,
                sample_track_counts={str(int(k)):int(np.sum(data['capture_track']==k)) for k in np.unique(data['capture_track'])},
                status_counts=frequencies,first_successful_search_radius_counts=radii,
                candidate_count_quantiles={str(q):float(np.quantile(candidate_count,q)) for q in (0,.5,.9,.99,1)},
                candidate_total=int(len(result['candidate_edge_index'])),
                workers=workers,
                source_projected_compressed_bytes=selected_payload,
                indexed_segment_rows_examined=int(result['examined_segment_rows']),
                conservative_logical_read_bytes=(selected_payload+
                     sum(p.stat().st_size for p in (graph/'cell_keys.npy',graph/'cell_ptr.npy',graph/'cell_edges.npy'))+
                     int(result['examined_segment_rows'])*index.segments.dtype.itemsize),
                graph_array_file_sizes={p.name:p.stat().st_size for p in (graph/'segments.npy',graph/'cell_keys.npy',graph/'cell_ptr.npy',graph/'cell_edges.npy')},
                sampled_projection_seconds=projection_seconds,
                projected_full_projection_hours=projection_seconds*rows/len(xy)/3600,
                forecast_note='Linear runtime is a coordinator engineering forecast only; broad-radius tails, I/O, contention and checkpoint writes may change it. Physical I/O not metered.',
                forecast_output_bytes=dict(source_identity_bytes_per_capture=34,
                                           attachment_fixed_bytes_per_capture=25,
                                           candidate_ptr_bytes_per_capture=8,
                                           candidate_bytes_per_plausible=20,
                                           estimated_uncompressed=rows*67+int(rows*len(result['candidate_edge_index'])/len(xy))*20),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                wall_seconds=time.monotonic()-start,
                protected_score_payloads_read=False)
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'benchmark.json',report)
    print(json.dumps(dict(status='benchmark_only',sample_rows=len(xy),projection_seconds=projection_seconds,
                          projected_hours=report['projected_full_projection_hours'],status_counts=frequencies,
                          peak_rss_kib=report['peak_rss_kib'])))
    return report


def run_chunks(source,graph,out,chunk_rows=100000,start_chunk=0,stop_chunk=None,workers=12):
    """Resumable national metadata run; root launches only after benchmark review."""
    pf=pq.ParquetFile(source)
    index=AllRoadIndex(graph)
    out.mkdir(parents=True,exist_ok=True)
    binding=dict(schema='national_bodily_network_domain/1',source=file_identity(source),
                 graph_manifest=file_identity(graph/'manifest.json'),columns=list(COLS),
                 radii_m=list(RADII_M),ambiguity_margin_m=AMBIGUITY_MARGIN_M,chunk_rows=chunk_rows,
                 policy='all retained edges bidirectional body-navigation proxy; ambiguity retained',
                 candidate_policy='all within 10 m if a near edge exists, otherwise all within 1 m of nearest; no candidate cap; candidate float64 offsets/measures, no weights or physical probabilities')
    bpath=out/'binding.json'
    if bpath.exists():
        if json.loads(bpath.read_text())!=binding:raise RuntimeError('Checkpoint binding differs')
    else:save_json(bpath,binding)
    chunk=0;row_start=0;processed=0;aggregate={k:0 for k in STATUS}
    pool=None
    if workers>1:
        pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'),
                                 initializer=_init_worker,initargs=(index,))
    try:
      for batch in pf.iter_batches(batch_size=chunk_rows,columns=COLS):
        if chunk<start_chunk:
            row_start+=batch.num_rows;chunk+=1;continue
        if stop_chunk is not None and chunk>=stop_chunk:break
        path=out/f'chunk_{chunk:05d}.npz';receipt=out/f'chunk_{chunk:05d}.json'
        if path.exists() and receipt.exists():
            saved=json.loads(receipt.read_text())
            if (saved.get('binding')!=binding or saved.get('bytes')!=path.stat().st_size or
                saved.get('sha256')!=sha256(path) or saved.get('row_start')!=row_start or
                saved.get('rows')!=batch.num_rows):
                raise RuntimeError(f'Chunk {chunk} exists with changed binding, identity or checksum')
            row_start+=batch.num_rows;processed+=batch.num_rows
            for k,v in saved['status_counts'].items():aggregate[k]+=v
            chunk+=1;continue
        if path.exists() or receipt.exists():raise RuntimeError(f'Incomplete chunk {chunk}; preserve and diagnose')
        t0=time.monotonic()
        data={c:batch[c].to_numpy(zero_copy_only=False) for c in COLS}
        xy=np.column_stack((data['capture_e'],data['capture_n']))
        attached=project_parallel(index,xy,pool,workers)
        temp=path.with_suffix('.npz.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**data,**attached)
        os.replace(temp,path)
        status_counts={k:int(np.sum(attached['status']==v)) for k,v in STATUS.items()}
        save_json(receipt,dict(binding=binding,row_start=row_start,rows=len(xy),bytes=path.stat().st_size,
                               first_capture_id=int(data['capture_id'][0]),last_capture_id=int(data['capture_id'][-1]),
                               sha256=sha256(path),status_counts=status_counts,
                               indexed_segment_rows_examined=int(attached['examined_segment_rows']),
                               wall_seconds=time.monotonic()-t0,
                               protected_score_payloads_read=False))
        print(json.dumps(dict(chunk=chunk,rows=len(xy),seconds=time.monotonic()-t0)),flush=True)
        row_start+=len(xy);processed+=len(xy)
        for k,v in status_counts.items():aggregate[k]+=v
        chunk+=1
    finally:
      if pool is not None:pool.shutdown(wait=True)
    if stop_chunk is None and start_chunk==0:
        if processed!=pf.metadata.num_rows or sum(aggregate.values())!=processed:
            raise RuntimeError('Full national row/status coverage incomplete')
        save_json(out/'complete.json',dict(binding=binding,status='complete',rows=processed,
                                           chunks=chunk,status_counts=aggregate,
                                           protected_score_payloads_read=False))


def validate_graph_manifest(graph_root: Path, expected_sha256: str | None = None) -> dict:
    """Bind an explicitly registered graph generation; retain legacy default."""
    path = Path(graph_root) / 'manifest.json'
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if manifest.get('status') != 'complete':
        raise RuntimeError('Graph/index generation is not complete')
    if expected_sha256 is None:
        if manifest.get('segments') != 17_907_903:
            raise RuntimeError('New graph generation requires its registered manifest SHA256')
    else:
        if (len(expected_sha256) != 64 or
                any(c not in '0123456789abcdef' for c in expected_sha256.lower()) or
                hashlib.sha256(payload).hexdigest() != expected_sha256.lower()):
            raise RuntimeError('Registered graph manifest SHA256 differs')
        if not isinstance(manifest.get('segments'), int) or manifest['segments'] <= 0:
            raise RuntimeError('Invalid registered graph segment count')
    return manifest


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=R/'release/places/capture_locations.parquet')
    ap.add_argument('--graph',type=Path,default=N/'graph')
    ap.add_argument('--graph-manifest-sha256',help='Required registered hash for a new graph generation')
    ap.add_argument('--out',type=Path,default=D)
    ap.add_argument('--benchmark',action='store_true')
    ap.add_argument('--run',action='store_true')
    ap.add_argument('--chunk-rows',type=int,default=100000)
    ap.add_argument('--start-chunk',type=int,default=0)
    ap.add_argument('--stop-chunk',type=int)
    ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    if args.benchmark==args.run:raise SystemExit('Select exactly one of --benchmark or --run')
    # Size and schema preflight before data reads.
    files=[args.source,args.graph/'manifest.json',args.graph/'segments.npy',args.graph/'cell_keys.npy',
           args.graph/'cell_ptr.npy',args.graph/'cell_edges.npy']
    sizes={str(p):p.stat().st_size for p in files}
    manifest=validate_graph_manifest(args.graph,args.graph_manifest_sha256)
    pf=pq.ParquetFile(args.source)
    if pf.metadata.num_rows!=9_570_939 or not set(COLS).issubset(pf.schema_arrow.names):
        raise RuntimeError('Release capture population/schema differs')
    projected_bytes=sum(pf.metadata.row_group(i).column(pf.schema_arrow.names.index(c)).total_compressed_size
                        for i in range(pf.metadata.num_row_groups) for c in COLS)
    if projected_bytes>3_000_000_000:raise RuntimeError('Projected source metadata exceeds 3GB')
    if args.workers<1 or args.chunk_rows<1:raise RuntimeError('workers and chunk_rows must be positive')
    if args.benchmark:benchmark(args.source,args.graph,args.out,workers=args.workers)
    else:run_chunks(args.source,args.graph,args.out,args.chunk_rows,args.start_chunk,args.stop_chunk,args.workers)


if __name__=='__main__':main()
