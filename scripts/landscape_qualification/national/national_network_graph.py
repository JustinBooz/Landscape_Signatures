"""Compact national OSM pedestrian graph with original topology and LV95 geometry.

Two PBF passes (tagged nodes, then ways/relations). No national GeoJSON or
all-pairs paths. Source policy is imported verbatim from pedestrian_osm.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import osmium
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    from .pedestrian_osm import (EDGE_TAGS, NODE_TAGS, tags_of, foot_class,
                                 foot_direction, barrier_status)
except ImportError:  # direct command-line execution
    from pedestrian_osm import (EDGE_TAGS, NODE_TAGS, tags_of, foot_class,
                                foot_direction, barrier_status)


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/graph')
PBF = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/pedestrian_implementation/raw/switzerland-261229.osm.pbf')
PRIOR = PBF.parents[1] / 'graph_v2/manifest.json'
ACCESS = {'explicit':1,'inferred':2,'conditional':3,'prohibited':4}
DIRECTION = {'both':0,'forward':1,'backward':2,'unknown':3}
BARRIER = {'none':0,'allowed':1,'blocked':2,'unknown':3}
SEGMENT_DTYPE = np.dtype([('way_id','<i8'),('ordinal','<i4'),('u_id','<i8'),('v_id','<i8'),
    ('u','<i4'),('v','<i4'),('x0','<f8'),('y0','<f8'),('x1','<f8'),('y1','<f8'),
    ('length_m','<f8'),('access','u1'),('direction','u1'),
    ('bridge','S32'),('tunnel','S32'),('layer','S32')])
NODE_DTYPE = np.dtype([('node_id','<i8'),('x','<f8'),('y','<f8'),('barrier','u1')])
GRID_M = 100.
PARQUET_SCHEMA=pa.schema([
    pa.field(k,pa.int64()) for k in ('way_id','u_id','v_id')] +
    [pa.field('ordinal',pa.int32())] +
    [pa.field(k,pa.float64()) for k in ('x0','y0','x1','y1','length_m')] +
    [pa.field(k,pa.string()) for k in ('classification','classification_reason','foot_direction',
        'highway','foot','access','sidewalk','footway','bridge','tunnel','layer','level','crossing')])


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


class TaggedNodes(osmium.SimpleHandler):
    def __init__(self):
        super().__init__();self.tags={}
    def node(self,node):
        if any(node.tags.get(k) is not None for k in NODE_TAGS):
            self.tags[int(node.id)]=tags_of(node,NODE_TAGS)


class ParquetRows:
    def __init__(self,path):
        self.path=path;self.rows=[];self.writer=None;self.count=0
    def add(self,row):
        self.rows.append(row)
        if len(self.rows)>=50000:self.flush()
    def flush(self):
        if not self.rows:return
        table=pa.Table.from_pylist(self.rows,schema=PARQUET_SCHEMA)
        if self.writer is None:self.writer=pq.ParquetWriter(str(self.path),PARQUET_SCHEMA,compression='zstd')
        self.writer.write_table(table)
        self.count+=len(self.rows);self.rows=[]
    def close(self):
        self.flush()
        if self.writer:self.writer.close()


class NationalWays(osmium.SimpleHandler):
    def __init__(self,tagged,writer):
        super().__init__();self.tagged=tagged;self.writer=writer
        self.transform=Transformer.from_crs(4326,2056,always_xy=True)
        self.nodes={};self.counts=Counter();self.reasons=Counter();self.ways=set();self.restriction_ids=[]
    def way(self,way):
        tags=tags_of(way,EDGE_TAGS)
        if 'highway' not in tags:return
        classification,reason=foot_class(tags)
        direction=foot_direction(tags)
        if direction=='unknown' and classification!='prohibited':
            classification,reason='conditional','ambiguous_foot_direction'
        refs=list(way.nodes)
        for ordinal in range(len(refs)-1):
            left,right=refs[ordinal],refs[ordinal+1]
            if not left.location.valid() or not right.location.valid():
                self.counts['missing_location_segment']+=1;continue
            x0,y0=self.transform.transform(left.lon,left.lat)
            x1,y1=self.transform.transform(right.lon,right.lat)
            if not all(map(math.isfinite,(x0,y0,x1,y1))):
                self.counts['nonfinite_coordinate_segment']+=1;continue
            length=math.hypot(x1-x0,y1-y0)
            if length<=0:
                self.counts['zero_length_segment']+=1;continue
            u_id,v_id=int(left.ref),int(right.ref)
            for node_id,xy in ((u_id,(x0,y0)),(v_id,(x1,y1))):
                prior=self.nodes.setdefault(node_id,xy)
                if math.dist(prior,xy)>0.001:raise ValueError(f'OSM node {node_id} has inconsistent LV95 coordinates')
            self.writer.add(dict(way_id=int(way.id),ordinal=ordinal,u_id=u_id,v_id=v_id,
                x0=x0,y0=y0,x1=x1,y1=y1,length_m=length,classification=classification,
                classification_reason=reason,foot_direction=direction,
                highway=tags.get('highway'),foot=tags.get('foot'),access=tags.get('access'),
                sidewalk=tags.get('sidewalk'),footway=tags.get('footway'),
                bridge=tags.get('bridge'),tunnel=tags.get('tunnel'),layer=tags.get('layer'),
                level=tags.get('level'),crossing=tags.get('crossing')))
            self.counts['edge_'+classification]+=1;self.reasons[reason]+=1
            if direction=='unknown':self.counts['edge_unknown_foot_direction']+=1
            self.ways.add(int(way.id))
    def relation(self,relation):
        if relation.tags.get('type')!='restriction':return
        self.counts['all_osm_turn_restrictions_national']+=1
        if relation.tags.get('restriction:foot') is None and relation.tags.get('restriction:pedestrian') is None:return
        self.counts['foot_turn_restrictions_national']+=1
        if any(str(m.type)=='w' and int(m.ref) in self.ways for m in relation.members):
            self.counts['unsupported_foot_turn_restrictions_with_graph_way']+=1
            if len(self.restriction_ids)<100:self.restriction_ids.append(int(relation.id))


def materialize(root,pbf):
    """Stage 1: source scan, then persist compact source-order segment table."""
    prior=json.loads(PRIOR.read_text())
    source=pbf.stat()
    if source.st_size!=prior['binding']['source_size']:
        raise ValueError('retained source PBF size differs from prior bound graph')
    binding=dict(source_path=str(pbf.resolve()),source_size=source.st_size,
                 source_mtime_ns=source.st_mtime_ns,
                 source_sha256_inherited=prior['binding']['source_sha256'],
                 source_hash_provenance=str(PRIOR),
                 policy_sha256=sha(Path(__file__).with_name('pedestrian_osm.py')),
                 materializer_version='national_osm_source_scan/1')
    stage=root/'stage.json'
    if stage.exists():
        saved=json.loads(stage.read_text())
        # Older source checkpoints recorded a hash of this entire file. Query
        # and index fixes cannot invalidate a completed PBF extraction.
        comparable={k:v for k,v in saved['binding'].items() if k!='builder_sha256'}
        comparable.pop('materializer_version',None)
        expected={k:v for k,v in binding.items() if k!='materializer_version'}
        if comparable!=expected:raise ValueError('source stage binding changed')
        if not (root/'segments.parquet').exists() or not (root/'nodes.npy').exists():raise ValueError('stage outputs missing')
        return saved
    if (root/'segments.parquet').exists() or (root/'nodes.npy').exists():
        raise ValueError('uncommitted stage outputs exist; preserve for diagnosis')
    start=time.monotonic()
    tagged=TaggedNodes();tagged.apply_file(str(pbf))
    writer=ParquetRows(root/'segments.parquet.tmp')
    graph=NationalWays(tagged.tags,writer)
    graph.apply_file(str(pbf),locations=True,idx='flex_mem')
    writer.close()
    if writer.count==0:raise ValueError('no national highway segments')
    node_ids=np.array(sorted(graph.nodes),np.int64)
    nodes=np.lib.format.open_memmap(root/'nodes.npy.tmp',mode='w+',dtype=NODE_DTYPE,shape=(len(node_ids),))
    nodes['node_id']=node_ids
    nodes['x']=[graph.nodes[int(i)][0] for i in node_ids]
    nodes['y']=[graph.nodes[int(i)][1] for i in node_ids]
    nodes['barrier']=[BARRIER[barrier_status(tagged.tags.get(int(i),{}))] for i in node_ids]
    nodes.flush();del nodes
    os.replace(root/'segments.parquet.tmp',root/'segments.parquet')
    os.replace(root/'nodes.npy.tmp',root/'nodes.npy')
    saved=dict(status='source_scanned',binding=binding,segments=writer.count,nodes=len(node_ids),
               counts=dict(graph.counts),classification_reasons=dict(graph.reasons),
               tagged_nodes=len(tagged.tags),foot_turn_restriction_ids_sample=graph.restriction_ids,
               source_scan_passes=2,source_hash_passes=0,
               elapsed_seconds=time.monotonic()-start,
               max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save_json(stage,saved)
    return saved


def verify_source_hash(root,pbf,stage):
    """One fresh PBF read after the retained source scan; checkpointed."""
    receipt=root/'source_hash.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if (saved['source_size']!=pbf.stat().st_size or
            saved['source_mtime_ns']!=pbf.stat().st_mtime_ns or
            saved['sha256']!=stage['binding']['source_sha256_inherited']):
            raise ValueError('source hash receipt no longer binds the retained PBF')
        return saved
    start=time.monotonic();fresh=sha(pbf)
    if fresh!=stage['binding']['source_sha256_inherited']:
        raise ValueError('fresh PBF SHA-256 differs from prior graph binding')
    stat=pbf.stat()
    saved=dict(source_path=str(pbf.resolve()),source_size=stat.st_size,
               source_mtime_ns=stat.st_mtime_ns,sha256=fresh,
               hash_elapsed_seconds=time.monotonic()-start,
               prior_hash_provenance=str(PRIOR))
    save_json(receipt,saved)
    return saved


def _write_csr(root,segments,nodes,mode):
    eligible=(segments['direction']!=DIRECTION['unknown']) & (segments['access']==ACCESS['explicit'])
    if mode in ('public','permissive'):eligible|=(segments['direction']!=DIRECTION['unknown']) & (segments['access']==ACCESS['inferred'])
    if mode=='permissive':eligible|=(segments['direction']!=DIRECTION['unknown']) & (segments['access']==ACCESS['conditional'])
    edge=np.flatnonzero(eligible).astype(np.int32)
    forward=edge[segments['direction'][edge]!=DIRECTION['backward']]
    backward=edge[segments['direction'][edge]!=DIRECTION['forward']]
    src=np.concatenate([segments['u'][forward],segments['v'][backward]])
    dst=np.concatenate([segments['v'][forward],segments['u'][backward]])
    ids=np.concatenate([forward,backward])
    order=np.argsort(src,kind='stable')
    src,dst,ids=src[order],dst[order],ids[order]
    indptr=np.zeros(len(nodes)+1,np.int64)
    np.add.at(indptr,src+1,1);np.cumsum(indptr,out=indptr)
    np.savez(root/f'csr_{mode}.npz',indptr=indptr,dst=dst,edge=ids)
    passable=(nodes['barrier']!=BARRIER['blocked']) & (nodes['barrier']!=BARRIER['unknown'])
    kept=passable[src] & passable[dst]
    weak=csr_matrix((np.ones(int(kept.sum()),np.uint8),(src[kept],dst[kept])),shape=(len(nodes),len(nodes)))
    n_components,labels=connected_components(weak,directed=False)
    np.save(root/f'components_{mode}.npy',labels.astype(np.int32))
    return dict(edges=int(len(edge)),arcs=int(len(ids)),passable_weak_components=int(n_components))


def build_index(root,stage):
    """Stage 2: searchable numeric arrays, 100m spatial cell index, mode CSR."""
    manifest=root/'manifest.json'
    if manifest.exists():
        result=json.loads(manifest.read_text())
        if result['stage_binding']!=stage['binding']:raise ValueError('manifest binding changed')
        return result
    start=time.monotonic()
    nodes=np.load(root/'nodes.npy',mmap_mode='r')
    segments=np.lib.format.open_memmap(root/'segments.npy',mode='w+',dtype=SEGMENT_DTYPE,shape=(stage['segments'],))
    source=pq.ParquetFile(root/'segments.parquet');offset=0
    for batch in source.iter_batches(batch_size=100000):
        table=batch.to_pydict();n=len(table['way_id']);sl=slice(offset,offset+n)
        for col in ('way_id','ordinal','u_id','v_id','x0','y0','x1','y1','length_m'):
            segments[col][sl]=table[col]
        segments['access'][sl]=[ACCESS[x] for x in table['classification']]
        segments['direction'][sl]=[DIRECTION[x] for x in table['foot_direction']]
        for col in ('bridge','tunnel','layer'):
            values=[(x or '').encode('utf-8') for x in table[col]]
            if any(len(x)>32 for x in values):raise ValueError(f'{col} tag exceeds lossless compact width')
            segments[col][sl]=values
        offset+=n
    if offset!=stage['segments']:raise ValueError('segment count changed')
    for col,index_col in (('u_id','u'),('v_id','v')):
        index=np.searchsorted(nodes['node_id'],segments[col])
        if np.any(index>=len(nodes)) or not np.array_equal(nodes['node_id'][index],segments[col]):
            raise ValueError('edge endpoint missing from node array')
        segments[index_col]=index
    segments.flush()
    counts={mode:_write_csr(root,segments,nodes,mode) for mode in ('strict','public','permissive')}
    # Persist an inverted 100m cell lookup. A segment is entered in every
    # cell touched by its bounding box, so query-box lookup cannot miss it.
    xmin=np.floor(np.minimum(segments['x0'],segments['x1'])/GRID_M).astype(np.int32)
    xmax=np.floor(np.maximum(segments['x0'],segments['x1'])/GRID_M).astype(np.int32)
    ymin=np.floor(np.minimum(segments['y0'],segments['y1'])/GRID_M).astype(np.int32)
    ymax=np.floor(np.maximum(segments['y0'],segments['y1'])/GRID_M).astype(np.int32)
    repeats=(xmax.astype(np.int64)-xmin+1)*(ymax.astype(np.int64)-ymin+1)
    if np.any(repeats<=0) or repeats.sum()>100_000_000:raise ValueError('spatial cell index size unreasonable')
    cells=np.empty(int(repeats.sum()),np.int64);edges=np.empty(len(cells),np.int32)
    cursor=0
    for i in range(len(segments)):
        for cx in range(int(xmin[i]),int(xmax[i])+1):
            cy=np.arange(ymin[i],ymax[i]+1,dtype=np.int64)
            n=len(cy);cells[cursor:cursor+n]=(np.int64(cx)<<32)|(cy&0xffffffff)
            edges[cursor:cursor+n]=i;cursor+=n
    order=np.argsort(cells,kind='stable');cells,edges=cells[order],edges[order]
    unique,starts=np.unique(cells,return_index=True)
    np.save(root/'cell_keys.npy',unique)
    np.save(root/'cell_ptr.npy',np.r_[starts,len(cells)].astype(np.int64))
    np.save(root/'cell_edges.npy',edges)
    del segments
    verified=json.loads((root/'source_hash.json').read_text()) if (root/'source_hash.json').exists() else None
    result=dict(status='complete',schema='national_pedestrian_compact/2',stage_binding=stage['binding'],
        query_code_sha256=sha(Path(__file__)),
        source_sha256_verified=verified['sha256'] if verified else None,
        segments=stage['segments'],nodes=stage['nodes'],csr=counts,
        cell_size_m=GRID_M,cell_entries=len(cells),occupied_cells=len(unique),
        barrier_counts={k:int(np.sum(nodes['barrier']==v)) for k,v in BARRIER.items()},
        turn_restrictions=dict(all=stage['counts'].get('all_osm_turn_restrictions_national',0),
            foot=stage['counts'].get('foot_turn_restrictions_national',0),
            with_graph_way=stage['counts'].get('unsupported_foot_turn_restrictions_with_graph_way',0),
            sample=stage['foot_turn_restriction_ids_sample'],implemented=False),
        warnings=['Foot turn restrictions counted, not enforced; routing is provisional.',
                  'Unknown and blocked node barriers stop traversal in all modes.',
                  'Conditional access enters only permissive mode; unknown direction never enters routing.',
                  'Original OSM nodes alone connect segments; no geometric crossing or sidewalk links invented.',
                  'PBF SHA-256 freshly checked against prior bound graph when source_hash.json is present.'],
        stage_elapsed_seconds=stage['elapsed_seconds'],index_elapsed_seconds=time.monotonic()-start,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        outputs={p.name:dict(bytes=p.stat().st_size) for p in root.iterdir() if p.is_file()})
    save_json(manifest,result)
    return result


class CompactNetwork:
    """Memory-mapped national graph; edge indices follow source segment order."""
    def __init__(self,root=ROOT):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['status']!='complete':raise ValueError('graph incomplete')
        self.nodes=np.load(self.root/'nodes.npy',mmap_mode='r')
        self.edges=np.load(self.root/'segments.npy',mmap_mode='r')
        self.cell_keys=np.load(self.root/'cell_keys.npy',mmap_mode='r')
        self.cell_ptr=np.load(self.root/'cell_ptr.npy',mmap_mode='r')
        self.cell_edges=np.load(self.root/'cell_edges.npy',mmap_mode='r')
        self.csr={}
        self.components={}
        for mode in ('strict','public','permissive'):
            with np.load(self.root/f'csr_{mode}.npz') as z:
                self.csr[mode]={k:z[k] for k in ('indptr','dst','edge')}
            self.components[mode]=np.load(self.root/f'components_{mode}.npy',mmap_mode='r')
    def admitted(self,indices,mode):
        if mode not in self.csr:raise ValueError('unknown mode')
        if np.any((indices<0)|(indices>=len(self.edges))):raise ValueError('edge index out of range')
        e=self.edges[indices]
        return (e['direction']!=DIRECTION['unknown']) & ((e['access']==ACCESS['explicit']) |
               ((mode in ('public','permissive'))&(e['access']==ACCESS['inferred'])) |
               ((mode=='permissive')&(e['access']==ACCESS['conditional'])))
    @staticmethod
    def _key(cx,cy):return (int(cx)<<32)|(int(cy)&0xffffffff)
    def _candidates(self,x,y,radius):
        result=[]
        for cx in range(math.floor((x-radius)/GRID_M),math.floor((x+radius)/GRID_M)+1):
            for cy in range(math.floor((y-radius)/GRID_M),math.floor((y+radius)/GRID_M)+1):
                key=self._key(cx,cy);where=int(np.searchsorted(self.cell_keys,key))
                if where<len(self.cell_keys) and self.cell_keys[where]==key:
                    result.extend(self.cell_edges[self.cell_ptr[where]:self.cell_ptr[where+1]])
        return np.unique(np.asarray(result,np.int32))
    def project_many(self,xy,*,mode='public',max_offset_m=10.,ambiguity_margin_m=1.,
                     junction_tolerance_m=2.,adjacent_way_equivalence_m=20.):
        xy=np.asarray(xy,np.float64)
        if xy.ndim!=2 or xy.shape[1]!=2:raise ValueError('xy must be [N,2] EPSG:2056')
        if not np.isfinite(xy).all() or min(max_offset_m,ambiguity_margin_m,junction_tolerance_m,adjacent_way_equivalence_m)<0:
            raise ValueError('invalid positions or radii')
        n=len(xy);edge_index=np.full(n,-1,np.int32);measure=np.full(n,np.nan);offset=np.full(n,np.nan)
        status=np.full(n,'unmatched',dtype='<U20');candidate_count=np.zeros(n,np.int32)
        for i,(x,y) in enumerate(xy):
            ids=self._candidates(x,y,max_offset_m)
            if not len(ids):continue
            e=self.edges[ids];dx=e['x1']-e['x0'];dy=e['y1']-e['y0']
            t=np.clip(((x-e['x0'])*dx+(y-e['y0'])*dy)/(dx*dx+dy*dy),0.,1.)
            px=e['x0']+t*dx;py=e['y0']+t*dy
            distances=np.hypot(x-px,y-py)
            keep=np.flatnonzero(distances<=max_offset_m+1e-9)
            if not len(keep):continue
            # Exact offset filtering precedes access classification. An
            # eligible segment elsewhere in a searched cell must not hide a
            # nearby prohibited or unresolved segment.
            admissible=self.admitted(ids[keep],mode)
            if not np.any(admissible):
                policy=e['access'][keep]
                status[i]='prohibited' if np.all(policy==ACCESS['prohibited']) else 'unknown'
                candidate_count[i]=len(keep)
                continue
            close=keep
            keep=keep[admissible]
            order=sorted(keep,key=lambda j:(distances[j],int(e['way_id'][j]),int(e['ordinal'][j])))
            best=order[0];best_edge=int(ids[best]);best_offset=float(distances[best])
            near=[j for j in order if distances[j]<=best_offset+ambiguity_margin_m+1e-9]
            ambiguous=False
            for j in near[1:]:
                other=int(ids[j]);a=self.edges[best_edge];b=self.edges[other]
                shared={int(a['u']),int(a['v'])}&{int(b['u']),int(b['v'])}
                equivalent=False
                for node in shared:
                    node_xy=self.nodes[node]
                    da=math.hypot(px[best]-node_xy['x'],py[best]-node_xy['y'])
                    db=math.hypot(px[j]-node_xy['x'],py[j]-node_xy['y'])
                    if da<=junction_tolerance_m and db<=junction_tolerance_m:equivalent=True
                    arc_a=t[best]*a['length_m'] if node==a['u'] else (1-t[best])*a['length_m']
                    arc_b=t[j]*b['length_m'] if node==b['u'] else (1-t[j])*b['length_m']
                    if a['way_id']==b['way_id'] and arc_a+arc_b<=adjacent_way_equivalence_m:equivalent=True
                if not equivalent:ambiguous=True;break
            edge_index[i]=best_edge;measure[i]=float(t[best]*e['length_m'][best]);offset[i]=best_offset
            # LV95 2-D proximity cannot resolve grade-separated alternatives.
            # Missing layer is treated as 0; any bridge/tunnel tag other than
            # empty or "no" is a vertical structure. Preserve raw tags in
            # the compact array for audit.
            def vertical(j):
                edge=e[j]
                bridge=edge['bridge'] not in (b'',b'no')
                tunnel=edge['tunnel'] not in (b'',b'no')
                layer=edge['layer'] or b'0'
                return bridge,tunnel,layer
            vertical_conflict=any(vertical(j)!=vertical(best) for j in close if j!=best)
            status[i]='vertical_ambiguous' if vertical_conflict else ('ambiguous' if ambiguous else 'matched')
            candidate_count[i]=len(close)
        return dict(edge_index=edge_index,measure_m=measure,offset_m=offset,status=status,candidate_count=candidate_count)
    def neighbors(self,edge_index,measure_m,radius_m,*,mode='public'):
        """Directed radius search; return reached edges with endpoint-route costs.

        `to_u_m`/`to_v_m` are costs from source position to those endpoint
        nodes, with infinity when unreachable. A caller can add a destination
        measure along a direction-admitted edge. Same-edge direct travel is
        handled by `distance_to_positions`.
        """
        eidx=int(edge_index)
        if eidx<0 or eidx>=len(self.edges):raise ValueError('source edge index out of range')
        length=float(self.edges['length_m'][eidx])
        if (not self.admitted(np.array([eidx]),mode)[0] or
            not math.isfinite(measure_m) or not math.isfinite(radius_m) or
            not 0<=measure_m<=length or radius_m<0):
            raise ValueError('invalid source edge, measure, mode or radius')
        edge=self.edges[eidx];frontier=[]
        if edge['direction']!=DIRECTION['forward'] or measure_m==0:
            frontier.append((float(measure_m),int(edge['u'])))
        if edge['direction']!=DIRECTION['backward'] or measure_m==length:
            frontier.append((length-float(measure_m),int(edge['v'])))
        heapq.heapify(frontier);settled={};csr=self.csr[mode]
        censored=False
        while frontier:
            dist,node=heapq.heappop(frontier)
            if dist>radius_m:censored=True;break
            if node in settled:continue
            settled[node]=dist
            if self.nodes['barrier'][node] in (BARRIER['blocked'],BARRIER['unknown']):continue
            for p in range(csr['indptr'][node],csr['indptr'][node+1]):
                eid=int(csr['edge'][p]);nxt=int(csr['dst'][p]);candidate=dist+float(self.edges['length_m'][eid])
                if candidate<=radius_m and nxt not in settled:heapq.heappush(frontier,(candidate,nxt))
                elif candidate>radius_m:censored=True
        reached={eidx:(math.inf,math.inf)}
        for node,dist in settled.items():
            if self.nodes['barrier'][node] in (BARRIER['blocked'],BARRIER['unknown']):continue
            for p in range(csr['indptr'][node],csr['indptr'][node+1]):
                eid=int(csr['edge'][p]);edge=self.edges[eid]
                u,v=int(edge['u']),int(edge['v'])
                old_u,old_v=reached.get(eid,(math.inf,math.inf))
                if node==u:old_u=min(old_u,dist)
                else:old_v=min(old_v,dist)
                reached[eid]=(old_u,old_v)
        ids=np.fromiter(sorted(reached),np.int32)
        return dict(edge_index=ids,to_u_m=np.array([reached[int(i)][0] for i in ids]),
                    to_v_m=np.array([reached[int(i)][1] for i in ids]),
                    source_edge=eidx,source_measure_m=float(measure_m),
                    status='radius_censored' if censored else 'complete_within_radius',
                    settled_nodes=len(settled))
    def distance_to_positions(self,source_edge,source_measure,dest_edges,dest_measures,radius_m,*,mode='public',return_status=False):
        dest_edges=np.asarray(dest_edges,np.int32);dest_measures=np.asarray(dest_measures,np.float64)
        if dest_edges.shape!=dest_measures.shape or dest_edges.ndim!=1:
            raise ValueError('destination arrays must be equal-length vectors')
        if np.any((dest_edges<0)|(dest_edges>=len(self.edges))):raise ValueError('destination edge index out of range')
        if not np.isfinite(dest_measures).all() or np.any(dest_measures<0) or np.any(dest_measures>self.edges['length_m'][dest_edges]):
            raise ValueError('destination measure out of edge range')
        nearby=self.neighbors(source_edge,source_measure,radius_m,mode=mode)
        lookup={int(e):(u,v) for e,u,v in zip(nearby['edge_index'],nearby['to_u_m'],nearby['to_v_m'])}
        distances=np.full(len(dest_edges),np.inf)
        for i,(eid,m) in enumerate(zip(dest_edges,dest_measures)):
            e=self.edges[eid];length=float(e['length_m']);u,v=lookup.get(int(eid),(math.inf,math.inf))
            if e['direction']!=DIRECTION['backward']:distances[i]=min(distances[i],u+m)
            if e['direction']!=DIRECTION['forward']:distances[i]=min(distances[i],v+length-m)
            if int(eid)==int(source_edge):
                delta=m-source_measure
                if (delta>=0 and e['direction']!=DIRECTION['backward']) or (delta<=0 and e['direction']!=DIRECTION['forward']):
                    distances[i]=min(distances[i],abs(delta))
        distances[distances>radius_m]=np.inf
        if not return_status:return distances
        status=np.full(len(dest_edges),'radius_censored',dtype='<U20')
        status[np.isfinite(distances)]='reached'
        labels=self.components[mode]
        source=self.edges[int(source_edge)]
        source_components={int(labels[n]) for n in (int(source['u']),int(source['v']))
                           if self.nodes['barrier'][n] not in (BARRIER['blocked'],BARRIER['unknown'])}
        for i,eid in enumerate(dest_edges):
            if status[i]=='reached':continue
            if not self.admitted(np.array([eid]),mode)[0]:status[i]='unknown';continue
            e=self.edges[eid]
            destination_components={int(labels[n]) for n in (int(e['u']),int(e['v']))
                                    if self.nodes['barrier'][n] not in (BARRIER['blocked'],BARRIER['unknown'])}
            if not source_components.intersection(destination_components):status[i]='disconnected'
        return dict(distance_m=distances,status=status)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pbf',type=Path,default=PBF)
    parser.add_argument('--output',type=Path,default=ROOT);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    stage=materialize(args.output,args.pbf)
    print(json.dumps({k:stage[k] for k in ('status','segments','nodes','elapsed_seconds')}),flush=True)
    verified=verify_source_hash(args.output,args.pbf,stage)
    print(json.dumps({'source_sha256_verified':verified['sha256'],'hash_elapsed_seconds':verified['hash_elapsed_seconds']}),flush=True)
    result=build_index(args.output,stage)
    print(json.dumps({k:result[k] for k in ('status','segments','nodes','csr','occupied_cells')}),flush=True)


if __name__=='__main__':main()
