"""Build a versioned candidate union of accepted and audited OSM geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import pyarrow.parquet as pq
from pyproj import Transformer

try:
    from .national_network_graph import ACCESS, BARRIER, DIRECTION, NODE_DTYPE, SEGMENT_DTYPE
    from .pedestrian_osm import barrier_status, foot_class, foot_direction
except ImportError:
    from national_network_graph import ACCESS, BARRIER, DIRECTION, NODE_DTYPE, SEGMENT_DTYPE
    from pedestrian_osm import barrier_status, foot_class, foot_direction


KEY_DTYPE = np.dtype([('way_id', '<i8'), ('ordinal', '<i4')])
RAW_TAG_FIELDS = ('highway', 'foot', 'access', 'sidewalk', 'footway',
                  'bridge', 'tunnel', 'layer', 'level', 'crossing')
CHUNK = 50_000
GRID_M = 100.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def resource_guard(work, limits):
    if limits is None: raise ValueError('registered resource limits are required')
    status = Path('/proc/self/status').read_text()
    rss_kib = int(next(line.split()[1] for line in status.splitlines() if line.startswith('VmRSS:')))
    meminfo = Path('/proc/meminfo').read_text()
    available_kib = int(next(line.split()[1] for line in meminfo.splitlines() if line.startswith('MemAvailable:')))
    fs = os.statvfs(work)
    free = fs.f_bavail * fs.f_frsize
    used_here = sum(p.stat().st_size for p in work.iterdir() if p.is_file())
    if rss_kib * 1024 > limits['max_process_rss_bytes']:
        raise RuntimeError('union builder exceeded registered process RSS guard')
    if available_kib * 1024 < limits['minimum_available_host_bytes']:
        raise RuntimeError('union builder crossed registered host-memory headroom')
    if free < limits['mount_free_floor_bytes']:
        raise RuntimeError('union builder crossed registered mount free floor')
    if used_here > limits['max_new_disk_bytes']:
        raise RuntimeError('union builder exceeded registered new-disk guard')


def allocation_guard(work, limits, forecast_bytes):
    """Check RAM before sort/index allocation."""
    resource_guard(work, limits)
    status=Path('/proc/self/status').read_text()
    rss=1024*int(next(line.split()[1] for line in status.splitlines() if line.startswith('VmRSS:')))
    info=Path('/proc/meminfo').read_text()
    available=1024*int(next(line.split()[1] for line in info.splitlines() if line.startswith('MemAvailable:')))
    if rss+forecast_bytes>limits['max_process_rss_bytes'] or available-forecast_bytes<limits['minimum_available_host_bytes']:
        raise RuntimeError('registered RAM headroom insufficient for forecast allocation')


def tags(raw):
    pairs = json.loads(raw)
    if not isinstance(pairs, list) or any(not isinstance(p, list) or len(p) != 2 for p in pairs):
        raise ValueError('invalid authority tags_json')
    result=dict(pairs)
    if len(result)!=len(pairs): raise ValueError('duplicate raw OSM tag key in authority tags_json')
    return result


def classified(t):
    access, _ = foot_class(t)
    direction = foot_direction(t)
    if direction == 'unknown' and access != 'prohibited':
        access = 'conditional'
    return ACCESS[access], DIRECTION[direction]


def coord_ok(a, b):
    if not (math.isfinite(a) and math.isfinite(b)): return False
    return abs(a-b)<=max(32*math.ulp(max(abs(a),abs(b))),1e-8)


def source_state(graph, authority, admission):
    graph, authority, admission = map(Path, (graph, authority, admission))
    meta = json.loads((graph / 'manifest.json').read_text())
    if meta.get('status') != 'complete' or meta.get('schema') != 'national_pedestrian_compact/2':
        raise ValueError('accepted graph manifest is not complete compact/2')
    parser_path=Path(__file__).with_name('pedestrian_osm.py')
    schema_path=Path(__file__).with_name('national_network_graph.py')
    if 'query_code_sha256' in meta and meta['query_code_sha256']!=digest(schema_path):
        raise ValueError('accepted graph schema code changed')
    bound_policy=meta.get('stage_binding',{}).get('policy_sha256')
    if bound_policy is not None and bound_policy!=digest(parser_path):
        raise ValueError('accepted graph pedestrian tag policy changed')
    policy = json.loads(admission.read_text())
    if policy.get('candidate_only') is not True or policy.get('audit_segment_selection') != 'all_authority_segments':
        raise ValueError('admission must explicitly select candidate-only all-authority geometry')
    if policy.get('field_domain_adopted') is not False:
        raise ValueError('admission must explicitly decline field-domain adoption')
    required=('max_process_rss_bytes','minimum_available_host_bytes','max_new_disk_bytes','mount_free_floor_bytes')
    limits=policy.get('resource_limits')
    if not isinstance(limits,dict) or any(type(limits.get(k)) is not int or limits[k]<=0 for k in required):
        raise ValueError('admission must declare positive integer resource_limits')
    files = {n: {'bytes': (graph / n).stat().st_size, 'mtime_ns': (graph / n).stat().st_mtime_ns}
             for n in ('nodes.npy', 'segments.npy', 'segments.parquet')}
    for name, state in files.items():
        if state['bytes'] != meta.get('outputs', {}).get(name, {}).get('bytes', state['bytes']):
            raise ValueError(f'accepted graph file size differs from manifest: {name}')
    dbstat = authority.stat()
    return {'graph_manifest_sha256': digest(graph / 'manifest.json'),
            'accepted_graph_files': files,
            'authority': str(authority.resolve()), 'authority_bytes': dbstat.st_size,
            'authority_mtime_ns': dbstat.st_mtime_ns,
            'admission_sha256': digest(admission), 'builder_sha256': digest(__file__),
            'graph_schema_code_sha256':digest(schema_path),
            'pedestrian_tag_policy_sha256':digest(parser_path)}


def open_authority(path):
    db = sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro&immutable=1', uri=True)
    if db.execute('SELECT COUNT(*) FROM source_progress WHERE ways_done!=1 OR nodes_done!=1').fetchone()[0]:
        raise ValueError('incomplete authority source')
    if db.execute('SELECT COUNT(*) FROM source_progress').fetchone()[0] != 6:
        raise ValueError('expected six completed source progress rows')
    return db


def old_key_index(old, work, limits=None):
    keys_path, rows_path = work / 'old_keys.npy', work / 'old_rows.npy'
    marker=work/'old_key_index.json'
    if marker.exists():
        receipt=json.loads(marker.read_text())
        for name in ('old_keys.npy','old_rows.npy'):
            path=work/name
            if not path.exists() or path.stat().st_size!=receipt[name]['bytes'] or digest(path)!=receipt[name]['sha256']:
                raise ValueError('committed old key index cache differs; new version required')
        keys = np.load(keys_path, mmap_mode='r')
        rows = np.load(rows_path, mmap_mode='r')
        if len(keys) != len(old) or len(rows) != len(old):
            raise ValueError('stale old key index')
        return keys, rows
    # Rebuild only uncommitted derived cache files.
    for path in (keys_path,rows_path,Path(str(keys_path)+'.tmp.npy'),Path(str(rows_path)+'.tmp.npy')):
        path.unlink(missing_ok=True)
    allocation_guard(work, limits, 40*len(old))
    keys = np.empty(len(old), dtype=KEY_DTYPE)
    keys['way_id'] = old['way_id']; keys['ordinal'] = old['ordinal']
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    if np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise ValueError('accepted graph has duplicate (way_id, ordinal)')
    np.save(str(keys_path) + '.tmp', sorted_keys)
    np.save(str(rows_path) + '.tmp', order.astype(np.int32))
    os.replace(str(keys_path) + '.tmp.npy', keys_path)
    os.replace(str(rows_path) + '.tmp.npy', rows_path)
    resource_guard(work, limits)
    atomic_json(marker,{name:{'bytes':(work/name).stat().st_size,'sha256':digest(work/name)}
                        for name in ('old_keys.npy','old_rows.npy')})
    return np.load(keys_path, mmap_mode='r'), np.load(rows_path, mmap_mode='r')


def lookup_old(keys, rows, ways, seqs):
    query = np.empty(len(ways), dtype=KEY_DTYPE)
    query['way_id'] = ways; query['ordinal'] = seqs
    pos = np.searchsorted(keys, query)
    hit = pos < len(keys)
    hit[hit] = keys[pos[hit]] == query[hit]
    oldrow = np.full(len(query), -1, dtype=np.int64)
    oldrow[hit] = rows[pos[hit]]
    return oldrow


def lookup_nodes(old_ids, extra_ids, ids):
    ids = np.asarray(ids, dtype=np.int64)
    pos = np.searchsorted(old_ids, ids)
    old = pos < len(old_ids)
    old[old] = old_ids[pos[old]] == ids[old]
    result = np.empty(len(ids), dtype=np.int64)
    result[old] = pos[old]
    if np.any(~old):
        extra_pos = np.searchsorted(extra_ids, ids[~old])
        if np.any(extra_pos >= len(extra_ids)) or not np.array_equal(extra_ids[extra_pos], ids[~old]):
            raise ValueError('active endpoint missing from new node index')
        result[~old] = len(old_ids) + extra_pos
    if np.any(result > np.iinfo(np.int32).max):
        raise ValueError('node row index exceeds int32 graph schema')
    return result.astype(np.int32)


def authority_rows(db, chunk=CHUNK):
    cursor = db.execute('''SELECT s.way_id,s.seq,s.u,s.v,s.x0,s.y0,s.x1,s.y1,s.length_m,w.tags_json
                           FROM segments s JOIN ways w ON w.id=s.way_id ORDER BY s.id''')
    while batch := cursor.fetchmany(chunk):
        yield batch


def validate_shared(old, old_rows, batch, tag_cache=None):
    if tag_cache is None: tag_cache = {}
    max_delta=0.0
    for i in np.flatnonzero(old_rows >= 0):
        row = old[int(old_rows[i])]
        way, seq, u, v, x0, y0, x1, y1, length, raw = batch[i]
        if int(row['u_id']) != u or int(row['v_id']) != v:
            raise ValueError(f'shared segment endpoint identity conflict: {way}/{seq}')
        if not all(coord_ok(float(row[k]), val) for k, val in
                   (('x0', x0), ('y0', y0), ('x1', x1), ('y1', y1), ('length_m', length))):
            raise ValueError(f'shared segment geometry conflict: {way}/{seq}')
        max_delta=max(max_delta,*(abs(float(row[k])-val) for k,val in
                    (('x0',x0),('y0',y0),('x1',x1),('y1',y1),('length_m',length))))
        t = tag_cache.get(way)
        if t is None:
            t = tags(raw); tag_cache[way] = t
            if len(tag_cache) > 100_000: tag_cache.clear()
        a, d = classified(t)
        if row['access'] != a or row['direction'] != d:
            raise ValueError(f'shared segment access/direction provenance conflict: {way}/{seq}')
        for key in ('bridge', 'tunnel', 'layer'):
            value = (t.get(key) or '').encode('utf-8')
            if bytes(row[key]).rstrip(b'\0') != value:
                raise ValueError(f'shared segment grade-tag conflict: {way}/{seq}/{key}')
    return max_delta


def prepare(graph, db, work, old_nodes, old_segments, keys, rows, limits=None):
    done = work / 'prepare.json'
    if done.exists(): return json.loads(done.read_text())
    stage = sqlite3.connect(work / 'active.sqlite')
    stage.execute('PRAGMA journal_mode=DELETE')
    stage.execute('CREATE TABLE IF NOT EXISTS active(id INTEGER PRIMARY KEY,minx REAL,maxx REAL,miny REAL,maxy REAL)')
    stage.execute('CREATE TABLE IF NOT EXISTS shared(old_row INTEGER PRIMARY KEY,way_id INTEGER,seq INTEGER)')
    stage.execute('DELETE FROM active'); stage.execute('DELETE FROM shared'); stage.commit()
    old_ids = old_nodes['node_id']
    counts = {'authority_segments': 0, 'shared_segments': 0, 'new_segments': 0,
              'max_shared_segment_delta_m':0.0,'max_shared_old_node_delta_m':0.0,
              'max_repeated_authority_endpoint_delta_m':0.0}
    for batch in authority_rows(db):
        ways = np.fromiter((r[0] for r in batch), np.int64, count=len(batch))
        seqs = np.fromiter((r[1] for r in batch), np.int32, count=len(batch))
        hits = lookup_old(keys, rows, ways, seqs)
        counts['max_shared_segment_delta_m']=max(counts['max_shared_segment_delta_m'],
                                                  validate_shared(old_segments, hits, batch))
        ids = np.fromiter((v for r in batch for v in (r[2], r[3])), np.int64, count=2*len(batch))
        xy = np.asarray([(v,w) for r in batch for v,w in ((r[4],r[5]),(r[6],r[7]))], dtype=np.float64)
        pos = np.searchsorted(old_ids, ids)
        shared = pos < len(old_ids)
        shared[shared] = old_ids[pos[shared]] == ids[shared]
        for k in np.flatnonzero(shared):
            row = old_nodes[int(pos[k])]
            if not coord_ok(float(row['x']), float(xy[k,0])) or not coord_ok(float(row['y']), float(xy[k,1])):
                raise ValueError(f'shared node coordinate conflict: {ids[k]}')
            counts['max_shared_old_node_delta_m']=max(counts['max_shared_old_node_delta_m'],
                abs(float(row['x'])-float(xy[k,0])),abs(float(row['y'])-float(xy[k,1])))
        stage.executemany('''INSERT INTO active VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
            minx=min(minx,excluded.minx),maxx=max(maxx,excluded.maxx),
            miny=min(miny,excluded.miny),maxy=max(maxy,excluded.maxy)''',
            ((int(ids[k]),float(xy[k,0]),float(xy[k,0]),float(xy[k,1]),float(xy[k,1]))
             for k in range(len(ids))))
        stage.executemany('INSERT INTO shared VALUES (?,?,?)',
                          ((int(hits[i]),int(ways[i]),int(seqs[i])) for i in np.flatnonzero(hits>=0)))
        counts['authority_segments'] += len(batch)
        counts['shared_segments'] += int(np.sum(hits>=0))
        counts['new_segments'] += int(np.sum(hits<0))
        stage.commit()
        resource_guard(work, limits)
    for nid,minx,maxx,miny,maxy in stage.execute('SELECT id,minx,maxx,miny,maxy FROM active WHERE maxx>minx OR maxy>miny'):
        if not coord_ok(minx,maxx) or not coord_ok(miny,maxy):
            raise ValueError(f'authority segment endpoints disagree for node ID {nid}')
        counts['max_repeated_authority_endpoint_delta_m']=max(
            counts['max_repeated_authority_endpoint_delta_m'],maxx-minx,maxy-miny)
    if stage.execute('SELECT COUNT(*) FROM active').fetchone()[0] == 0:
        raise ValueError('empty active authority geometry')
    counts['active_authority_nodes'] = stage.execute('SELECT COUNT(*) FROM active').fetchone()[0]
    stage.close()
    atomic_json(done, counts)
    return counts


def validate_retained_tags(graph, authority, work, limits=None):
    done = work / 'tags.json'
    if done.exists(): return json.loads(done.read_text())
    stage = sqlite3.connect(f'file:{(work / "active.sqlite").resolve()}?mode=ro', uri=True)
    db = open_authority(authority)
    selected = stage.execute('SELECT old_row,way_id,seq FROM shared ORDER BY old_row')
    item = selected.fetchone()
    cache = {}
    checked = 0
    offset = 0
    for batch in pq.ParquetFile(graph / 'segments.parquet').iter_batches(batch_size=CHUNK):
        if item is None: break
        data = batch.to_pydict()
        end = offset + batch.num_rows
        while item is not None and item[0] < end:
            old_row, way, seq = item
            if old_row < offset: raise ValueError('shared row order conflict')
            t = cache.get(way)
            if t is None:
                raw = db.execute('SELECT tags_json FROM ways WHERE id=?',(way,)).fetchone()
                if raw is None: raise ValueError('missing shared authority way')
                t = tags(raw[0]); cache[way] = t
                if len(cache) > 100_000: cache.clear()
            k = old_row - offset
            if data['way_id'][k] != way or data['ordinal'][k] != seq:
                raise ValueError(f'old parquet/array row mismatch: {old_row}')
            for field in RAW_TAG_FIELDS:
                if data[field][k] != t.get(field):
                    raise ValueError(f'shared retained raw-tag conflict: {way}/{seq}/{field}')
            checked += 1
            item = selected.fetchone()
        offset = end
        resource_guard(work, limits)
    if item is not None: raise ValueError('shared old row missing from accepted parquet')
    count = stage.execute('SELECT COUNT(*) FROM shared').fetchone()[0]
    if checked != count: raise ValueError('shared tag coverage mismatch')
    result = {'shared_retained_tags_checked': checked, 'raw_tag_fields': RAW_TAG_FIELDS}
    db.close(); stage.close(); atomic_json(done, result)
    return result


def build_nodes(graph, db, work, old_nodes, limits=None):
    done = work / 'nodes.json'
    if done.exists(): return json.loads(done.read_text())
    stage = sqlite3.connect(f'file:{(work / "active.sqlite").resolve()}?mode=ro', uri=True)
    cursor = stage.execute('SELECT id,minx,maxx,miny,maxy FROM active ORDER BY id')
    old_ids = old_nodes['node_id']
    extra = []
    while batch := cursor.fetchmany(CHUNK):
        ids = np.fromiter((r[0] for r in batch), np.int64, count=len(batch))
        pos = np.searchsorted(old_ids, ids)
        hit = pos < len(old_ids)
        hit[hit] = old_ids[pos[hit]] == ids[hit]
        extra.append(ids[~hit])
    extras = np.concatenate(extra) if extra else np.empty(0,np.int64)
    if len(extras) and np.any(extras[1:] <= extras[:-1]): raise ValueError('new node IDs not unique sorted')
    np.save(str(work / 'extra_ids.npy.tmp'), extras)
    os.replace(work / 'extra_ids.npy.tmp.npy', work / 'extra_ids.npy')
    path = work / 'nodes.npy'
    nodes = np.lib.format.open_memmap(str(path)+'.tmp',mode='w+',dtype=NODE_DTYPE,
                                     shape=(len(old_nodes)+len(extras),))
    for start in range(0,len(old_nodes),CHUNK):
        end=min(start+CHUNK,len(old_nodes))
        nodes[start:end] = old_nodes[start:end]
        if start % (CHUNK*20) == 0: resource_guard(work, limits)
    projection = Transformer.from_crs(4326,2056,always_xy=True)
    db.execute('ATTACH DATABASE ? AS active', (f'file:{(work / "active.sqlite").resolve()}?mode=ro',))
    cursor = db.execute('''SELECT a.id,a.minx,a.maxx,a.miny,a.maxy,n.lon,n.lat,n.tags_json
                           FROM active.active a LEFT JOIN main.nodes n ON n.id=a.id ORDER BY a.id''')
    written = 0
    max_canonical_endpoint_delta=0.0
    max_shared_old_canonical_delta=0.0
    while batch := cursor.fetchmany(CHUNK):
        if any(r[5] is None or r[6] is None or r[7] is None for r in batch):
            raise ValueError('active segment endpoint lacks canonical node record')
        ids = np.fromiter((r[0] for r in batch),np.int64,count=len(batch))
        x,y = projection.transform([r[5] for r in batch],[r[6] for r in batch])
        pos = np.searchsorted(old_ids,ids)
        hit = pos < len(old_ids)
        hit[hit] = old_ids[pos[hit]] == ids[hit]
        for k,r in enumerate(batch):
            if not all(coord_ok(float(v), float(w)) for v,w in
                       ((x[k],r[1]),(x[k],r[2]),(y[k],r[3]),(y[k],r[4]))):
                raise ValueError(f'canonical node/segment coordinate conflict: {r[0]}')
            max_canonical_endpoint_delta=max(max_canonical_endpoint_delta,
                *(abs(float(v)-float(w)) for v,w in
                  ((x[k],r[1]),(x[k],r[2]),(y[k],r[3]),(y[k],r[4]))))
            t=tags(r[7])
            barrier = BARRIER[barrier_status(t)]
            if hit[k]:
                old=old_nodes[int(pos[k])]
                if not coord_ok(float(old['x']),float(x[k])) or not coord_ok(float(old['y']),float(y[k])):
                    raise ValueError(f'shared node canonical coordinate conflict: {r[0]}')
                max_shared_old_canonical_delta=max(max_shared_old_canonical_delta,
                    abs(float(old['x'])-float(x[k])),abs(float(old['y'])-float(y[k])))
                if old['barrier'] != barrier:
                    raise ValueError(f'shared node barrier provenance conflict: {r[0]}')
            else:
                ix = np.searchsorted(extras,r[0])
                if ix >= len(extras) or extras[ix] != r[0]: raise ValueError('new node index mismatch')
                nodes[len(old_nodes)+ix] = (r[0],x[k],y[k],barrier)
                written += 1
        resource_guard(work, limits)
    db.execute('DETACH DATABASE active')
    if written != len(extras): raise ValueError('new-node output count mismatch')
    nodes.flush(); del nodes
    os.replace(str(path)+'.tmp',path)
    stage.close()
    remap = np.lib.format.open_memmap(str(work / 'old_node_remap.npy.tmp'),mode='w+',dtype='<i4',shape=(len(old_nodes),))
    for start in range(0,len(old_nodes),CHUNK): remap[start:start+CHUNK]=np.arange(start,min(start+CHUNK,len(old_nodes)),dtype=np.int32)
    remap.flush(); del remap
    os.replace(work / 'old_node_remap.npy.tmp',work / 'old_node_remap.npy')
    result={'nodes':len(old_nodes)+len(extras),'old_nodes':len(old_nodes),'new_active_nodes':len(extras),
            'old_node_row_remap':'identity_prefix', 'nodes_bytes':path.stat().st_size,
            'max_canonical_endpoint_delta_m':max_canonical_endpoint_delta,
            'max_shared_old_canonical_delta_m':max_shared_old_canonical_delta}
    atomic_json(done,result)
    return result


def build_segments(db, work, old_segments, keys, rows, old_nodes, counts, limits=None):
    done=work/'segments.json'
    if done.exists(): return json.loads(done.read_text())
    extra_ids=np.load(work/'extra_ids.npy',mmap_mode='r')
    path=work/'segments.npy'
    total=len(old_segments)+counts['new_segments']
    output=np.lib.format.open_memmap(str(path)+'.tmp',mode='w+',dtype=SEGMENT_DTYPE,shape=(total,))
    for start in range(0,len(old_segments),CHUNK):
        end=min(start+CHUNK,len(old_segments))
        output[start:end]=old_segments[start:end]
        if start % (CHUNK*20) == 0: resource_guard(work, limits)
    offset=len(old_segments)
    for batch in authority_rows(db):
        ways=np.fromiter((r[0] for r in batch),np.int64,count=len(batch))
        seqs=np.fromiter((r[1] for r in batch),np.int32,count=len(batch))
        hit=lookup_old(keys,rows,ways,seqs)
        new=[r for i,r in enumerate(batch) if hit[i]<0]
        if not new: continue
        uids=np.fromiter((r[2] for r in new),np.int64,count=len(new))
        vids=np.fromiter((r[3] for r in new),np.int64,count=len(new))
        u=lookup_nodes(old_nodes['node_id'],extra_ids,uids)
        v=lookup_nodes(old_nodes['node_id'],extra_ids,vids)
        for i,r in enumerate(new):
            way,seq,uid,vid,x0,y0,x1,y1,length,raw=r
            if not all(map(math.isfinite,(x0,y0,x1,y1,length))) or length<=0:
                raise ValueError(f'invalid authority segment geometry: {way}/{seq}')
            t=tags(raw)
            access,direction=classified(t)
            grade=[]
            for field in ('bridge','tunnel','layer'):
                value=(t.get(field) or '').encode('utf-8')
                if len(value)>32: raise ValueError(f'grade tag exceeds lossless S32: {way}/{seq}/{field}')
                grade.append(value)
            output[offset+i]=(way,seq,uid,vid,u[i],v[i],x0,y0,x1,y1,length,access,direction,*grade)
        offset+=len(new)
        resource_guard(work, limits)
    if offset!=total: raise ValueError('new segment count changed between passes')
    output.flush(); del output
    os.replace(str(path)+'.tmp',path)
    result={'segments':total,'old_segments':len(old_segments),'new_segments':counts['new_segments'],
            'shared_segments':counts['shared_segments'],'segments_bytes':path.stat().st_size}
    atomic_json(done,result)
    return result


def build_cell_index(work, limits=None):
    """All-segment 100 m bbox index without access CSR."""
    done=work/'cell_index.json'
    if done.exists(): return json.loads(done.read_text())
    segments=np.load(work/'segments.npy',mmap_mode='r')
    allocation_guard(work,limits,64*len(segments))
    xmin=np.floor(np.minimum(segments['x0'],segments['x1'])/GRID_M).astype(np.int32)
    xmax=np.floor(np.maximum(segments['x0'],segments['x1'])/GRID_M).astype(np.int32)
    ymin=np.floor(np.minimum(segments['y0'],segments['y1'])/GRID_M).astype(np.int32)
    ymax=np.floor(np.maximum(segments['y0'],segments['y1'])/GRID_M).astype(np.int32)
    repeats=(xmax.astype(np.int64)-xmin+1)*(ymax.astype(np.int64)-ymin+1)
    entries=int(repeats.sum())
    if np.any(repeats<=0) or entries>100_000_000:
        raise ValueError('union spatial cell index size unreasonable')
    allocation_guard(work,limits,64*entries)
    cells=np.empty(entries,np.int64)
    edges=np.empty(entries,np.int32)
    cursor=0
    for i in range(len(segments)):
        for cx in range(int(xmin[i]),int(xmax[i])+1):
            cy=np.arange(ymin[i],ymax[i]+1,dtype=np.int64)
            n=len(cy)
            cells[cursor:cursor+n]=(np.int64(cx)<<32)|(cy&0xffffffff)
            edges[cursor:cursor+n]=i
            cursor+=n
        if i%1_000_000==0: resource_guard(work,limits)
    if cursor!=entries: raise ValueError('cell index entry count changed')
    order=np.argsort(cells,kind='stable')
    resource_guard(work,limits)
    cells,edges=cells[order],edges[order]
    unique,starts=np.unique(cells,return_index=True)
    payload={'cell_keys.npy':unique,'cell_ptr.npy':np.r_[starts,len(cells)].astype(np.int64),
             'cell_edges.npy':edges}
    for name,array in payload.items():
        np.save(str(work/name)+'.tmp',array)
        os.replace(str(work/name)+'.tmp.npy',work/name)
        resource_guard(work,limits)
    result={'cell_size_m':GRID_M,'cell_entries':entries,'occupied_cells':len(unique),
            'index_policy':'all segments by bounding-box cells; no access or routing filter'}
    atomic_json(done,result)
    return result


def build(graph, authority, admission, output):
    graph,authority,admission,output=map(Path,(graph,authority,admission,output))
    if output.resolve()==graph.resolve() or output.resolve()==authority.parent.resolve():
        raise ValueError('output must be a separate versioned directory')
    output.mkdir(parents=True,exist_ok=True)
    state=source_state(graph,authority,admission)
    limits=json.loads(admission.read_text()).get('resource_limits')
    binding=output/'binding.json'
    if binding.exists():
        if json.loads(binding.read_text())!=state: raise ValueError('input/code binding changed; new version required')
    elif any(output.iterdir()):
        raise ValueError('nonempty unbound output directory')
    else: atomic_json(binding,state)
    resource_guard(output, limits)
    old_nodes=np.load(graph/'nodes.npy',mmap_mode='r')
    old_segments=np.load(graph/'segments.npy',mmap_mode='r')
    if old_nodes.dtype!=NODE_DTYPE or old_segments.dtype!=SEGMENT_DTYPE:
        raise ValueError('accepted array schema mismatch')
    if len(old_nodes)>np.iinfo(np.int32).max: raise ValueError('old node rows exceed int32')
    old_ids=old_nodes['node_id']
    if np.any(old_ids[1:]<=old_ids[:-1]):
        raise ValueError('accepted original node IDs are not strictly sorted and unique')
    db=open_authority(authority)
    keys,rows=old_key_index(old_segments,output,limits)
    counts=prepare(graph,db,output,old_nodes,old_segments,keys,rows,limits)
    tags_result=validate_retained_tags(graph,authority,output,limits)
    node_result=build_nodes(graph,db,output,old_nodes,limits)
    segment_result=build_segments(db,output,old_segments,keys,rows,old_nodes,counts,limits)
    cell_result=build_cell_index(output,limits)
    db.close()
    if source_state(graph,authority,admission)!=state:
        raise ValueError('graph, authority or admission changed during union build')
    resource_guard(output,limits)
    if counts['authority_segments']!=counts['shared_segments']+counts['new_segments']:
        raise ValueError('authority union count mismatch')
    result={'schema':'bodily_graph_union_candidate/1','status':'complete',
            'domain_status':'candidate_only','field_domain_adopted':False,
            'audit_clip_is_not_field_domain':True,
            'graph_binding':state,'counts':counts,'retained_tag_check':tags_result,
            'nodes':node_result['nodes'],'segments':segment_result['segments'],
            'node_accounting':node_result,'segment_accounting':segment_result,
            **cell_result,
            'topology':'original OSM node IDs only; no XY crossing joins',
            'limitations':['audit authority is clipped source geometry, not a final field boundary',
                           'all capture attachments, CSR, operators and model coefficients require new bindings',
                           'candidate graph contains no verified pedestrian route or human experience'],
            'outputs':{n:{'bytes':(output/n).stat().st_size,'sha256':digest(output/n)}
                       for n in ('nodes.npy','segments.npy','old_node_remap.npy',
                                 'cell_keys.npy','cell_ptr.npy','cell_edges.npy')}}
    atomic_json(output/'manifest.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('graph','authority','admission','output'):
        p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args()
    start=time.monotonic()
    result=build(args.graph,args.authority,args.admission,args.output)
    print(json.dumps({'manifest':str(args.output/'manifest.json'),'status':result['status'],
                      'elapsed_seconds':time.monotonic()-start}))


if __name__=='__main__': main()
