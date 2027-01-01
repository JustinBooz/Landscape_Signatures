"""Outcome-blind source geometry audit for unsupported bodily-field captures.

No graph, attachment, visual outcome, or field coefficient is modified.  Source
ways are examined with original OSM nodes, including segments whose endpoints
both fall outside the audit polygon.  The polygon limits the audit, not the
national field domain.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import time

import numpy as np
import osmium
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely.geometry import LineString, Point, box, mapping, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep


DOMAIN = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/domain')
SOURCE_RECEIPT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/solver_revision/connections/source_extension/acquisition_receipt.json')
SWISS = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/pedestrian_implementation/raw/switzerland-261229.osm.pbf')
SWISS_SHA = 'af158681faa9d471da1f2b797a7ebe2cf449af636ad69a811e26a037e32312f1'
SOURCE_ORDER = ('switzerland', 'france', 'italy', 'germany', 'austria', 'liechtenstein')
CELL_M = 20_000
BUFFER_M = 10_000
FREE_FLOOR = 50_000_000_000
MAX_TRANSIENT = 40_000_000_000
MAX_RSS = 16_000_000_000
BULK = Path('/media/jubooz/DISK_1/landscape_qualification_20270101/bodily_source_audit_20270101_v1')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2) + '\n')
    os.replace(temp, path)


def source_binding():
    rec = json.loads(SOURCE_RECEIPT.read_text())
    assert rec['complete'] and all(rec['files'][k]['verified'] for k in SOURCE_ORDER[1:])
    out = {'switzerland': {'path': str(SWISS), 'bytes': 554_469_515, 'sha256': SWISS_SHA}}
    for k in SOURCE_ORDER[1:]:
        src = rec['files'][k]
        out[k] = {p: src[p] for p in ('path', 'bytes', 'sha256')}
    for k, row in out.items():
        if Path(row['path']).stat().st_size != row['bytes']:
            raise RuntimeError(f'{k} source size changed; preserve sources')
    return out


def control_indices(status, source, e, n, nmax=1000):
    """One supported capture per source/cell stratum, then stable even fill."""
    supported = np.flatnonzero((status >= 1) & (status <= 3))
    if len(supported) <= nmax:
        return supported
    ce = np.floor(e[supported] / CELL_M).astype(np.int64)
    cn = np.floor(n[supported] / CELL_M).astype(np.int64)
    keys = np.column_stack((source[supported], ce, cn))
    _, first = np.unique(keys, axis=0, return_index=True)
    chosen = supported[np.sort(first)]
    if len(chosen) >= nmax:
        return chosen[np.linspace(0, len(chosen)-1, nmax, dtype=np.int64)]
    remain = np.setdiff1d(supported, chosen, assume_unique=True)
    fill = remain[np.linspace(0, len(remain)-1, nmax-len(chosen), dtype=np.int64)]
    return np.sort(np.concatenate((chosen, fill)))


def prepare(out,bulk=BULK):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    bulk = Path(bulk)
    bulk.mkdir(parents=True, exist_ok=False)
    binding = source_binding()
    rows = []
    cells = set()
    domain_receipts = []
    for i in range(96):
        cp = DOMAIN / f'chunk_{i:05d}.npz'
        rp = DOMAIN / f'chunk_{i:05d}.json'
        receipt = json.loads(rp.read_text())
        if cp.stat().st_size != receipt['bytes']:
            raise RuntimeError(f'domain chunk {i} changed size')
        domain_receipts.append((i, receipt['sha256']))
        with np.load(cp) as z:
            status, e, n, ids, source = (z[k] for k in ('status','capture_e','capture_n','capture_id','source_code'))
            unsupported = np.flatnonzero(status == 4)
            controls = control_indices(status, source, e, n)
            chosen = np.sort(np.concatenate((unsupported, controls)))
            for j in chosen:
                x, y = float(e[j]), float(n[j])
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise RuntimeError('nonfinite audit coordinate')
                ce, cn = math.floor(x / CELL_M), math.floor(y / CELL_M)
                if status[j] == 4:
                    cells.add((ce, cn))
                rows.append((int(ids[j]), x, y, int(status[j]), int(source[j]), i, int(j), ce, cn))
    unsupported_n = sum(r[3] == 4 for r in rows)
    if unsupported_n != 102_946 or len(rows) != unsupported_n + 96_000:
        raise RuntimeError(f'audit population changed: {unsupported_n}/{len(rows)}')
    lv95 = unary_union([box(cx*CELL_M, cy*CELL_M, (cx+1)*CELL_M, (cy+1)*CELL_M) for cx,cy in sorted(cells)]).buffer(BUFFER_M)
    if not all(lv95.covers(Point(r[1], r[2])) for r in rows if r[3] == 4):
        raise RuntimeError('unsupported capture outside audit polygon')
    to_wgs = Transformer.from_crs(2056, 4326, always_xy=True)
    wgs = transform(to_wgs.transform, lv95)
    captures = out / 'capture_audit_population.parquet'
    names = ('capture_id','e','n','status','source_code','chunk','row','cell_e','cell_n')
    table = pa.Table.from_pydict({k:[r[j] for r in rows] for j,k in enumerate(names)})
    pq.write_table(table, captures, compression='zstd')
    save_json(out/'audit_polygon_lv95.geojson', {'type':'Feature','geometry':mapping(lv95),'properties':{'crs':'EPSG:2056'}})
    save_json(out/'audit_polygon_wgs84.geojson', {'type':'Feature','geometry':mapping(wgs),'properties':{'crs':'EPSG:4326'}})
    save_json(out/'unsupported_cells.json', {'cell_size_m':CELL_M,'buffer_m':BUFFER_M,'cells':sorted(cells)})
    # A local coordinate/domain fingerprint is independent of generated file serialization.
    coord_hash = hashlib.sha256(np.asarray(rows, dtype=np.float64).tobytes()).hexdigest()
    registration = dict(schema='bodily_connection_source_audit_registration/1',
        created_utc=datetime.now(timezone.utc).isoformat(), source_binding=binding,
        bulk_dir=str(bulk),
        domain_binding_sha256=digest(DOMAIN/'binding.json'), domain_complete_sha256=digest(DOMAIN/'complete.json'),
        domain_chunk_sha256=domain_receipts, capture_population_sha256=digest(captures),
        coordinate_row_sha256=coord_hash, unsupported_count=unsupported_n, supported_controls=96_000,
        control_rule='Within each of 96 frozen chunks, first row of each (source_code,20 km cell) supported stratum, then evenly spaced remaining rows; at most 1000 per chunk. No outcomes.',
        unsupported_cells=len(cells), polygon_lv95_sha256=digest(out/'audit_polygon_lv95.geojson'),
        polygon_wgs84_sha256=digest(out/'audit_polygon_wgs84.geojson'),
        all_highway_policy='Every highway way examined irrespective of foot/access/oneway class; exact segment-polygon intersection including both endpoints outside.',
        metrics=['source object counts','identical and conflicting duplicate node/way identities, versions and content','missing referenced nodes','positive finite segments and parser rejection reasons','per-cell geometry','exact nearest original way/segment/node IDs and distance for all audit captures','distance quantiles and support/censor flags'],
        resources={'full_source_compressed_bytes_per_pass':sum(s['bytes'] for s in binding.values()),
                   'forecast_passes':2, 'forecast_full_source_read_bytes':2*sum(s['bytes'] for s in binding.values()),
                   'cpu_max':4,'ram_max_bytes':16_000_000_000,'transient_disk_max_bytes':MAX_TRANSIENT,
                   'disk1_free_floor_bytes':FREE_FLOOR,
                   'note':'Coordinator forecast, not a user dollar cap; probe index growth before large-source admission.'},
        stop=['source size mismatch','duplicate ID version/content conflict','missing node for an audit-intersecting segment','nonfinite source geometry','file index or index/clip above admitted transient disk','DISK_1 below free floor','nearest cannot be certified inside audit polygon','independent exact-distance sample mismatch'],
        downstream='No graph/attachment/field replacement or full training in this audit.')
    save_json(out/'registration.json', registration)
    return registration


def connect_db(path):
    db = sqlite3.connect(path)
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
    CREATE TABLE IF NOT EXISTS ways(id INTEGER PRIMARY KEY, version INTEGER, content_sha TEXT, tags_json TEXT, refs_json TEXT, first_source TEXT, source_mask INTEGER);
    CREATE TABLE IF NOT EXISTS nodes(id INTEGER PRIMARY KEY, version INTEGER, content_sha TEXT, lon REAL, lat REAL, tags_json TEXT, first_source TEXT, source_mask INTEGER);
    CREATE TABLE IF NOT EXISTS segments(id INTEGER PRIMARY KEY, way_id INTEGER, seq INTEGER, u INTEGER, v INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, length_m REAL, UNIQUE(way_id,seq));
    CREATE VIRTUAL TABLE IF NOT EXISTS segment_bounds USING rtree(id,minx,maxx,miny,maxy);
    CREATE TABLE IF NOT EXISTS rejected_segments(way_id INTEGER, seq INTEGER, x REAL, y REAL, reason TEXT, source TEXT);
    CREATE TABLE IF NOT EXISTS source_progress(source TEXT PRIMARY KEY, ways_done INTEGER, nodes_done INTEGER, stats_json TEXT);
    ''')
    return db


def exact_distance(x,y,seg):
    _,way,seq,u,v,x0,y0,x1,y1,_ = seg
    dx,dy=x1-x0,y1-y0
    t=max(0.0,min(1.0,((x-x0)*dx+(y-y0)*dy)/(dx*dx+dy*dy)))
    return math.hypot(x-x0-t*dx,y-y0-t*dy),t


class WayAudit(osmium.SimpleHandler):
    def __init__(self, db, poly, source, source_bit, bulk=None, baseline_free=None, disk_max=MAX_TRANSIENT, ram_max=MAX_RSS):
        super().__init__()
        self.db,self.poly,self.source,self.source_bit=db,poly,source,source_bit
        self.prepared=prep(poly)
        self.bounds=poly.bounds
        self.proj=Transformer.from_crs(4326,2056,always_xy=True)
        self.stats=Counter()
        self.used_nodes=set()
        self.bulk,self.baseline_free,self.disk_max,self.ram_max=bulk,baseline_free,disk_max,ram_max

    def node(self, node):
        # The file-backed location map is populated before way callbacks.
        # Guard that first read as well as the later way and node-audit reads.
        self.stats['way_pass_nodes_seen']+=1
        if self.bulk is not None and self.stats['way_pass_nodes_seen']%100_000==0:
            live_guard(self.bulk,self.baseline_free,self.disk_max,self.ram_max)

    def way(self, way):
        self.stats['all_ways'] += 1
        if self.bulk is not None and self.stats['all_ways']%10_000==0:
            live_guard(self.bulk,self.baseline_free,self.disk_max,self.ram_max)
        if 'highway' not in way.tags:
            return
        self.stats['highway_ways'] += 1
        refs=list(way.nodes)
        hits=[]
        zero_hits=0
        for i,(a,b) in enumerate(zip(refs,refs[1:])):
            if not (a.location.valid() and b.location.valid()):
                self.stats['missing_location_segments_national'] += 1
                continue
            x0,y0=self.proj.transform(a.lon,a.lat)
            x1,y1=self.proj.transform(b.lon,b.lat)
            if not all(map(math.isfinite,(x0,y0,x1,y1))):
                self.stats['nonfinite_segments_national'] += 1
                continue
            if max(x0,x1)<self.bounds[0] or min(x0,x1)>self.bounds[2] or max(y0,y1)<self.bounds[1] or min(y0,y1)>self.bounds[3]:
                continue
            if not self.prepared.intersects(LineString(((x0,y0),(x1,y1)))):
                continue
            length=math.hypot(x1-x0,y1-y0)
            if length<=0:
                self.stats['zero_length_segments_audit'] += 1
                self.db.execute('INSERT INTO rejected_segments VALUES (?,?,?,?,?,?)',(int(way.id),i,x0,y0,'zero_length',self.source))
                zero_hits+=1
                continue
            hits.append((i,int(a.ref),int(b.ref),x0,y0,x1,y1,length))
            if not (self.poly.covers(Point(x0,y0)) or self.poly.covers(Point(x1,y1))):
                self.stats['crossings_both_endpoints_outside'] += 1
        if not hits:
            if zero_hits:self.stats['highway_ways_only_zero_segments_audit']+=1
            return
        wid=int(way.id)
        tags=sorted((str(t.k),str(t.v)) for t in way.tags)
        ids=[int(n.ref) for n in refs]
        tags_json=json.dumps(tags,separators=(',',':'))
        refs_json=json.dumps(ids,separators=(',',':'))
        # The selected way is compared as a whole, so account for every one of
        # its node objects, not only endpoints of intersecting segments.
        self.used_nodes.update(ids)
        version=int(way.version)
        content=hashlib.sha256(json.dumps([version,tags,ids],separators=(',',':')).encode()).hexdigest()
        old=self.db.execute('SELECT version,content_sha,source_mask FROM ways WHERE id=?',(wid,)).fetchone()
        if old:
            if (version,content)!=(old[0],old[1]):
                raise RuntimeError(f'conflicting OSM way {wid} in {self.source}')
            self.db.execute('UPDATE ways SET source_mask=? WHERE id=?',(old[2]|self.source_bit,wid))
            self.stats['duplicate_identical_ways']+=1
            return
        self.db.execute('INSERT INTO ways VALUES (?,?,?,?,?,?,?)',(wid,version,content,tags_json,refs_json,self.source,self.source_bit))
        self.stats['unique_highway_ways_audit']+=1
        for i,u,v,x0,y0,x1,y1,length in hits:
            cur=self.db.execute('INSERT INTO segments(way_id,seq,u,v,x0,y0,x1,y1,length_m) VALUES (?,?,?,?,?,?,?,?,?)',(wid,i,u,v,x0,y0,x1,y1,length))
            sid=cur.lastrowid
            self.db.execute('INSERT INTO segment_bounds VALUES (?,?,?,?,?)',(sid,min(x0,x1),max(x0,x1),min(y0,y1),max(y0,y1)))
            self.stats['unique_segments_audit']+=1


class NodeAudit(osmium.SimpleHandler):
    def __init__(self,db,used,source,source_bit,bulk=None,baseline_free=None,disk_max=MAX_TRANSIENT,ram_max=MAX_RSS):
        super().__init__();self.db,self.used,self.source,self.source_bit=db,used,source,source_bit
        self.seen=set();self.stats=Counter()
        self.bulk,self.baseline_free,self.disk_max,self.ram_max=bulk,baseline_free,disk_max,ram_max
    def node(self,node):
        self.stats['source_nodes_seen']+=1
        if self.bulk is not None and self.stats['source_nodes_seen']%100_000==0:
            live_guard(self.bulk,self.baseline_free,self.disk_max,self.ram_max)
        if int(node.id) not in self.used:return
        nid=int(node.id);self.seen.add(nid)
        tags=sorted((str(t.k),str(t.v)) for t in node.tags)
        tj=json.dumps(tags,separators=(',',':'))
        version=int(node.version)
        lon,lat=float(node.location.lon),float(node.location.lat)
        content=hashlib.sha256(json.dumps([version,lon,lat,tags],separators=(',',':')).encode()).hexdigest()
        old=self.db.execute('SELECT version,content_sha,source_mask FROM nodes WHERE id=?',(nid,)).fetchone()
        if old:
            if (version,content)!=(old[0],old[1]):raise RuntimeError(f'conflicting OSM node {nid} in {self.source}')
            self.db.execute('UPDATE nodes SET source_mask=? WHERE id=?',(old[2]|self.source_bit,nid))
            self.stats['duplicate_identical_nodes']+=1
        else:
            self.db.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)',(nid,version,content,lon,lat,tj,self.source,self.source_bit))
            self.stats['unique_nodes_audit']+=1


def disk_guard(out, start_free, disk_max=MAX_TRANSIENT):
    st=os.statvfs(out)
    free=st.f_bavail*st.f_frsize
    if free<FREE_FLOOR or start_free-free>disk_max:
        raise RuntimeError(f'DISK_1 audit storage bound reached: free={free}, consumed={start_free-free}')
    return free


def live_guard(bulk, baseline_free, disk_max=MAX_TRANSIENT, ram_max=MAX_RSS):
    free=disk_guard(bulk,baseline_free,disk_max)
    memory=process_memory_bytes()
    if max(memory['VmRSS_bytes'],memory['VmHWM_bytes'])>ram_max:
        raise RuntimeError(f'RAM bound exceeded: {memory} > {ram_max}')
    return free


def process_memory_bytes():
    fields={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):
            key,value,*_=line.split()
            fields[key.rstrip(':')+'_bytes']=int(value)*1024
    if set(fields)!={'VmRSS_bytes','VmHWM_bytes'}:
        raise RuntimeError('Cannot read current/peak process RSS from /proc/self/status')
    return fields


def stream(out,source,probe=False,stage_bulk=None):
    out=Path(out)
    reg=json.loads((out/'registration.json').read_text())
    if source not in SOURCE_ORDER:raise ValueError(source)
    binding=source_binding()
    if binding!=reg['source_binding']:raise RuntimeError('registered source binding changed')
    bulk=Path(stage_bulk) if stage_bulk is not None else Path(reg['bulk_dir'])
    if stage_bulk is not None:
        parent=Path(reg['bulk_dir'])
        if bulk.parent!=parent or bulk.name!=f'{source}_stage':
            raise RuntimeError('stage bulk must be source-named child of registered bulk directory')
        bulk.mkdir(parents=True,exist_ok=True)
    db=connect_db(bulk/'geometry.sqlite')
    progress=db.execute('SELECT ways_done,nodes_done,stats_json FROM source_progress WHERE source=?',(source,)).fetchone()
    if progress and progress[1]:raise RuntimeError(f'{source} already complete; no implicit replay')
    poly=shape(json.loads((out/'audit_polygon_lv95.geojson').read_text())['geometry'])
    source_bit=1<<SOURCE_ORDER.index(source)
    baseline_path=out/'resource_baseline.json'
    if not baseline_path.exists():raise RuntimeError('resource baseline must be registered before source streaming')
    free_before=int(json.loads(baseline_path.read_text())['disk1_free_bytes'])
    disk_max=1_000_000_000 if probe else MAX_TRANSIENT
    live_guard(bulk,free_before,disk_max)
    index=bulk/f'{source}.sparse_file_array.idx'
    t0=time.monotonic()
    selected_path=bulk/f'{source}_selected_node_ids.npy'
    if progress:
        if progress[0]!=1 or not selected_path.exists():raise RuntimeError('incomplete source stage binding')
        used_nodes=set(np.load(selected_path).tolist())
        way_stats=json.loads(progress[2])
        index_bytes=int(way_stats['index_peak_bytes'])
    else:
        if index.exists() or selected_path.exists():raise RuntimeError('incomplete way stage exists; diagnose before retry')
        handler=WayAudit(db,poly,source,source_bit,bulk,free_before,disk_max)
        # The sparse on-disk map is keyed by original OSM node ID; no renumbering.
        handler.apply_file(binding[source]['path'],locations=True,idx=f'sparse_file_array,{index}')
        live_guard(bulk,free_before,disk_max)
        if handler.stats['missing_location_segments_national'] or handler.stats['nonfinite_segments_national']:
            save_json(out/f'{source}_uncertified_geometry.json',dict(handler.stats))
            raise RuntimeError(f'{source}: source segment geometry cannot be certified; see receipt')
        index_bytes=index.stat().st_size
        node_temp=selected_path.with_suffix('.npy.tmp')
        with node_temp.open('wb') as f:np.save(f,np.asarray(sorted(handler.used_nodes),dtype=np.int64))
        os.replace(node_temp,selected_path)
        used_nodes=handler.used_nodes
        way_stats=dict(handler.stats)
        way_stats['index_peak_bytes']=index_bytes
        db.execute('INSERT INTO source_progress VALUES (?,?,?,?)',(source,1,0,json.dumps(way_stats,sort_keys=True)))
        db.commit()
        index.unlink()  # way stage is now durable; no replay needed for node stage
        save_json(out/f'{source}_way_stage.json',way_stats)
    # A second node-only pass records original versions and all tags for every
    # referenced node of every selected way, including overlap duplicates.
    node_handler=NodeAudit(db,used_nodes,source,source_bit,bulk,free_before,disk_max)
    node_handler.apply_file(binding[source]['path'],locations=False)
    missing=used_nodes-node_handler.seen
    if missing:raise RuntimeError(f'{source}: {len(missing)} selected way nodes absent; example {next(iter(missing))}')
    live_guard(bulk,free_before,disk_max)
    stats=dict(way_stats)
    stats.update(node_handler.stats)
    stats.update(source=source,source_bytes=binding[source]['bytes'],index_peak_bytes=index_bytes,
        elapsed_seconds=time.monotonic()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        proc_memory_bytes=process_memory_bytes(),
        selected_node_count=len(used_nodes),missing_selected_nodes=len(missing),
        disk_free_after_bytes=live_guard(bulk,free_before,disk_max),
        stage_bulk=str(bulk),merge_status='requires_original_id_content_merge' if stage_bulk is not None else 'authority')
    db.execute('UPDATE source_progress SET nodes_done=1,stats_json=? WHERE source=?',(json.dumps(stats,sort_keys=True),source))
    db.commit();save_json(out/f'{source}_stream_receipt.json',stats)
    return stats


def nearest(out):
    out=Path(out)
    reg=json.loads((out/'registration.json').read_text())
    db=connect_db(Path(reg['bulk_dir'])/'geometry.sqlite')
    done={r[0] for r in db.execute('SELECT source FROM source_progress WHERE ways_done=1 AND nodes_done=1')}
    if done!=set(SOURCE_ORDER):raise RuntimeError(f'Not all six sources streamed: {done}')
    poly=shape(json.loads((out/'audit_polygon_lv95.geojson').read_text())['geometry'])
    cap=pq.read_table(out/'capture_audit_population.parquet').to_pydict()
    results=[];hist=Counter();t0=time.monotonic()
    baseline=int(json.loads((out/'resource_baseline.json').read_text())['disk1_free_bytes'])
    bulk=Path(reg['bulk_dir'])
    # The 96,000 controls remain frozen in the registered population. Only
    # those inside the registered audit region can be used for nearest-source
    # comparisons; outside controls are explicitly labelled without a distance.
    for i in range(len(cap['capture_id'])):
        if i%1000==0:live_guard(bulk,baseline)
        x,y=float(cap['e'][i]),float(cap['n'][i])
        inside=poly.covers(Point(x,y))
        if not inside:
            if cap['status'][i]==4:raise RuntimeError('unsupported point outside registered audit polygon')
            results.append((int(cap['capture_id'][i]),int(cap['status'][i]),int(cap['source_code'][i]),
                            int(cap['cell_e'][i]),int(cap['cell_n'][i]),x,y,None,None,None,None,None,None,
                            'control_outside_audit_region',False,None))
            continue
        radius=100.0;best=None
        while True:
            if radius>1_000_000:break
            candidates=db.execute('''SELECT s.* FROM segment_bounds b JOIN segments s ON s.id=b.id
                WHERE b.minx<=? AND b.maxx>=? AND b.miny<=? AND b.maxy>=?''',(x+radius,x-radius,y+radius,y-radius))
            for seg in candidates:
                d,t=exact_distance(x,y,seg)
                if best is None or (d,seg[1],seg[2])<(best[0],best[2][1],best[2][2]):best=(d,t,seg)
            if best is not None and best[0]<radius:break
            radius*=2
        if best is None:
            results.append((int(cap['capture_id'][i]),int(cap['status'][i]),int(cap['source_code'][i]),
                            int(cap['cell_e'][i]),int(cap['cell_n'][i]),x,y,None,None,None,None,None,None,
                            'no_segment_in_audit_region',False,None))
            continue
        d,t,seg=best
        boundary_distance=poly.boundary.distance(Point(x,y))
        certified=d<boundary_distance
        status='certified_source_nearest' if certified else 'uncertified_audit_boundary'
        results.append((int(cap['capture_id'][i]),int(cap['status'][i]),int(cap['source_code'][i]),
                        int(cap['cell_e'][i]),int(cap['cell_n'][i]),x,y,d,int(seg[1]),int(seg[2]),int(seg[3]),int(seg[4]),t,
                        status,certified,boundary_distance))
        if certified:hist[int(math.floor(math.log10(max(d,1e-6))))]+=1
    names=('capture_id','status','source_code','cell_e','cell_n','e','n','nearest_m','way_id','segment_seq','node_u','node_v','fraction','support','certified','audit_boundary_distance_m')
    pq.write_table(pa.Table.from_pydict({k:[r[j] for r in results] for j,k in enumerate(names)}),out/'nearest.parquet',compression='zstd')
    support=Counter(r[13] for r in results)
    report={'schema':'bodily_connection_source_audit_result/1','capture_count':len(results),
            'unsupported_count':sum(r[1]==4 for r in results),'supported_controls':sum(r[1]!=4 for r in results),
            'support_counts':dict(support),'distance_log10_histogram':dict(hist),'nearest_quantiles_m':{},'elapsed_seconds':time.monotonic()-t0,
            'nearest_sha256':digest(out/'nearest.parquet')}
    for status in (4,0):
        ds=np.asarray([r[7] for r in results if (r[1]==4)==(status==4) and r[14]])
        report['nearest_quantiles_m']['unsupported' if status==4 else 'controls']=np.quantile(ds,[0,.01,.1,.25,.5,.75,.9,.99,1]).tolist() if len(ds) else []
    # Independent geometric arithmetic on a stratified deterministic sample;
    # this checks stored nearest distances against GEOS, with the query radius
    # large enough to include every segment whose distance could beat them.
    valid=[r for r in results if r[14]]
    sample=[valid[j] for j in np.linspace(0,len(valid)-1,min(128,len(valid)),dtype=np.int64)] if valid else []
    max_error=0.0
    for r in sample:
        x,y,d=r[5],r[6],r[7]
        rad=d+1.0
        geos=[]
        for seg in db.execute('''SELECT s.* FROM segment_bounds b JOIN segments s ON s.id=b.id
            WHERE b.minx<=? AND b.maxx>=? AND b.miny<=? AND b.maxy>=?''',(x+rad,x-rad,y+rad,y-rad)):
            geos.append(LineString(((seg[5],seg[6]),(seg[7],seg[8]))).distance(Point(x,y)))
        if not geos:raise RuntimeError('independent nearest sample has no candidate')
        err=abs(min(geos)-d);max_error=max(max_error,err)
        if err>1e-6:raise RuntimeError(f'independent nearest geometry mismatch {r[0]}: {err}')
    report['independent_distance_validation']={'sample':len(sample),'max_absolute_error_m':max_error,'method':'GEOS line distance over every RTree candidate within saved nearest distance plus 1m'}
    cells=json.loads((out/'unsupported_cells.json').read_text())['cells']
    per_cell=[]
    for cx,cy in cells:
        cell=box(cx*CELL_M,cy*CELL_M,(cx+1)*CELL_M,(cy+1)*CELL_M)
        ids=[];ways=set()
        for seg in db.execute('''SELECT s.* FROM segment_bounds b JOIN segments s ON s.id=b.id
            WHERE b.minx<=? AND b.maxx>=? AND b.miny<=? AND b.maxy>=?''',(cell.bounds[2],cell.bounds[0],cell.bounds[3],cell.bounds[1])):
            if LineString(((seg[5],seg[6]),(seg[7],seg[8]))).intersects(cell):
                ids.append(seg[0]);ways.add(seg[1])
        rejected=Counter()
        for x,y,reason in db.execute('SELECT x,y,reason FROM rejected_segments WHERE x BETWEEN ? AND ? AND y BETWEEN ? AND ?',
                                      (cell.bounds[0],cell.bounds[2],cell.bounds[1],cell.bounds[3])):
            if cell.covers(Point(x,y)):rejected[reason]+=1
        per_cell.append({'cell_e':cx,'cell_n':cy,'unique_highway_segments':len(ids),'unique_highway_ways':len(ways),
                         'parser_rejected_segments_by_reason':dict(rejected),'zero_segments':not bool(ids)})
    save_json(out/'per_cell_geometry.json',{'cells':per_cell})
    report['zero_segment_cells']=sum(c['zero_segments'] for c in per_cell)
    report['per_cell_geometry_sha256']=digest(out/'per_cell_geometry.json')
    save_json(out/'result.json',report)
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('prepare','stream','nearest'))
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--bulk',type=Path,default=BULK)
    ap.add_argument('--source',choices=SOURCE_ORDER)
    ap.add_argument('--probe',action='store_true')
    ap.add_argument('--stage-bulk',type=Path,help='Isolated source-named child of registered DISK1 bulk; requires exact-ID merge before nearest')
    a=ap.parse_args()
    if a.stage=='prepare':result=prepare(a.out,a.bulk)
    elif a.stage=='stream':
        if a.source is None:ap.error('--source required for stream')
        result=stream(a.out,a.source,a.probe,a.stage_bulk)
    else:result=nearest(a.out)
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=='__main__':main()
