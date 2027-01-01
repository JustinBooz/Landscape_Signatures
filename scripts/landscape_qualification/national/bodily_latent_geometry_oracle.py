"""Registered one-pass national geometry oracle for 32 latent rows only."""
from __future__ import annotations
import hashlib, json, os, resource, time, zipfile
from pathlib import Path
import numpy as np
from numba import njit

B = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101')
D = B/'domain'
G = B.parent/'national_network_conditioning_20261230/graph'
O = B/'solver_readiness/attachment'
TOTAL = 17_907_903
KEY = b'latent-oracle-20270101'
FIELDS = ('status','capture_id','capture_e','capture_n','source_code','capture_track')


def hash64(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode(), key=KEY, digest_size=8).digest(), 'big')


def proc_io():
    try:
        return {k: int(v) for line in Path('/proc/self/io').read_text().splitlines()
                for k,v in [line.split(':',1)]}
    except OSError:
        return {}


@njit
def scan_block(x0,y0,x1,y1,u,v,way,ordinal,pts,best2,rows,ends,ways,ords,within,offset):
    for j in range(len(x0)):
        dx=x1[j]-x0[j];dy=y1[j]-y0[j];den=dx*dx+dy*dy
        for i in range(len(pts)):
            px=pts[i,0]-x0[j];py=pts[i,1]-y0[j]
            t=0.0
            if den>0.0:
                t=(px*dx+py*dy)/den
                if t<0.0:t=0.0
                elif t>1.0:t=1.0
            ex=px-t*dx;ey=py-t*dy;d2=ex*ex+ey*ey
            if d2<=10000.0*10000.0:within[i]+=1
            if d2<best2[i]:
                best2[i]=d2;rows[i]=offset+j
                ends[i,0]=u[j];ends[i,1]=v[j]
                ways[i]=way[j];ords[i]=ordinal[j]


def main():
    start=time.monotonic(); io0=proc_io()
    files=sorted(D.glob('chunk_*.npz'))
    assert len(files)==96
    sources={0,1,3,6}
    top_by_cell={}; latent_count=0; selected_compressed=0
    for path in files:
        with zipfile.ZipFile(path) as z:
            selected_compressed+=sum(z.getinfo(k+'.npy').compress_size for k in FIELDS)
        with np.load(path,allow_pickle=False) as z:
            idx=np.flatnonzero(z['status']==4)
            latent_count+=len(idx)
            ids=z['capture_id'][idx];xx=z['capture_e'][idx];yy=z['capture_n'][idx]
            ss=z['source_code'][idx];tt=z['capture_track'][idx]
        for k in range(len(idx)):
            s=int(ss[k]);assert s in sources
            x=float(xx[k]);y=float(yy[k]);cid=int(ids[k]);track=int(tt[k])
            assert np.isfinite(x) and np.isfinite(y)
            cx=int(np.floor(x/20000));cy=int(np.floor(y/20000))
            cell=(s,cx,cy)
            rank=hash64(f'capture:{s}:{cid}')
            rec=dict(capture_id=cid,source_code=s,track=track,capture_e=x,capture_n=y,
                     cell_20km=[cx,cy],domain_chunk=path.name,row_in_chunk=int(idx[k]))
            old=top_by_cell.get(cell)
            if old is None or (rank,cid)<(old[0],old[1]['capture_id']):top_by_cell[cell]=(rank,rec)
    assert latent_count==102946
    selected=[]; cell_counts={}
    for s in sorted(sources):
        cells=[(hash64(f'cell:{s}:{cx}:{cy}'),cx,cy,top_by_cell[(s,cx,cy)][1])
               for (ss,cx,cy) in top_by_cell if ss==s]
        cells.sort(key=lambda q:(q[0],q[1],q[2]))
        cell_counts[str(s)]=len(cells)
        assert len(cells)>=8, 'pre-registered distinct-cell quota unmet'
        selected.extend(c[3] for c in cells[:8])
    assert len(selected)==32 and len({r['capture_id'] for r in selected})==32
    pts=np.array([[r['capture_e'],r['capture_n']] for r in selected],np.float64)
    seg=np.load(G/'segments.npy',mmap_mode='r',allow_pickle=False)
    ce=np.load(G/'cell_edges.npy',mmap_mode='r',allow_pickle=False)
    assert len(seg)==TOTAL
    coverage=np.zeros(TOTAL,np.bool_);bad_ids=0
    for a in range(0,len(ce),1_000_000):
        block=np.asarray(ce[a:a+1_000_000]);valid=(block>=0)&(block<TOTAL)
        bad_ids+=int(np.count_nonzero(~valid))
        coverage[block[valid]]=True
    unique=int(np.count_nonzero(coverage));del coverage,ce
    best2=np.full(32,np.inf,np.float64);rows=np.full(32,-1,np.int64)
    ends=np.full((32,2),-1,np.int64);ways=np.full(32,-1,np.int64)
    ords=np.full(32,-1,np.int64);within=np.zeros(32,np.int64)
    for a in range(0,TOTAL,100_000):
        b=min(TOTAL,a+100_000)
        block=np.array(seg[a:b],copy=True)
        scan_block(block['x0'],block['y0'],block['x1'],block['y1'],
                   block['u'],block['v'],block['way_id'],block['ordinal'],
                   pts,best2,rows,ends,ways,ords,within,a)
    for i,record in enumerate(selected):
        record.update(oracle_nearest_m=float(np.sqrt(best2[i])),
                      nearest_source_segment_row=int(rows[i]),nearest_u=int(ends[i,0]),
                      nearest_v=int(ends[i,1]),nearest_way_id=int(ways[i]),
                      nearest_ordinal=int(ords[i]),segments_within_10km=int(within[i]),
                      index_omission_or_binding_mismatch=bool(best2[i]<=10000.0**2))
    io1=proc_io();elapsed=time.monotonic()-start
    report=dict(schema='latent_oracle/1',status='complete',registration=str(O/'latent_oracle_registration.json'),
                latent_population=latent_count,selection='keyed per-source distinct 20km cells, eight each',
                selected=selected,cell_counts_by_source=cell_counts,
                segment_count=TOTAL,cell_edges_entries=len(np.load(G/'cell_edges.npy',mmap_mode='r',allow_pickle=False)),
                cell_edges_unique_segment_ids=unique,cell_edges_missing_segment_ids=TOTAL-unique,
                cell_edges_invalid_entries=bad_ids,selected_index_omissions=sum(r['index_omission_or_binding_mismatch'] for r in selected),
                selected_true_over_10km=sum(not r['index_omission_or_binding_mismatch'] for r in selected),
                input_file_sizes_bytes=dict(domain_npz=sum(p.stat().st_size for p in files),
                                            segments=(G/'segments.npy').stat().st_size,
                                            cell_edges=(G/'cell_edges.npy').stat().st_size),
                selected_domain_compressed_member_bytes=selected_compressed,
                full_segment_payload_logical_bytes=TOTAL*seg.dtype.itemsize,
                process_io_delta={k:io1[k]-io0[k] for k in io0.keys()&io1.keys()},
                wall_seconds=elapsed,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                interpretation='32 metadata-stratified engineering diagnostics only; all latent rows retained; no connectors assigned')
    output=O/'latent_oracle.json';temp=O/'latent_oracle.json.tmp'
    if output.exists() or temp.exists():raise RuntimeError('Existing oracle output; diagnose rather than overwrite')
    payload=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if len(payload.encode())>30000:raise RuntimeError('Output exceeds registered 30KB')
    temp.write_text(payload);os.replace(temp,output)
    print(json.dumps({k:report[k] for k in ('cell_edges_unique_segment_ids','cell_edges_missing_segment_ids','cell_edges_invalid_entries','selected_index_omissions','selected_true_over_10km','wall_seconds','peak_rss_kib','process_io_delta')}),flush=True)


if __name__=='__main__':main()
