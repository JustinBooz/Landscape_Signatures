"""Independent SQL repeat overlap and corrected whole-acquisition-group metadata join.

No features or photographs. Preserve the initial worker results, including its
incorrect territory/group query. This result supersedes only that query.
"""
import collections
import gzip
import hashlib
import json
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OUT = ROOT / 'task9_city_comparison_20261230'
DB = ROOT / 'C0_join/full_city_v3_run_20261223/identity.sqlite'
VIEWS = ROOT / 'national_repeat_overlap_20261228/candidate_views_actual_v1_operation/run/candidate_views.jsonl.gz'
EDGES = ROOT / 'national_repeat_overlap_20261228/shared_support_actual_v1_operation/run/candidate_edges.npy'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    start = time.monotonic()
    before = DB.stat()
    prior = json.loads((OUT/'metadata_support.json').read_text())['input_bindings']['c0_database']
    assert (before.st_dev, before.st_ino, before.st_size) == (prior['device'], prior['inode'], prior['bytes'])
    assert not Path(str(DB)+'-wal').exists()
    c = sqlite3.connect(f'file:{DB}?mode=ro&immutable=1', uri=True)
    c.execute('PRAGMA temp_store=MEMORY')
    c.execute('PRAGMA cache_size=-16384')
    def records(sql):
        cur = c.execute(sql)
        return [dict(zip([d[0] for d in cur.description], row)) for row in cur]
    corrected = records('''SELECT cc.city,tc.role,tg.all_in_train,tg.unknown_member_coordinate,
        COUNT(*) AS n FROM observations o JOIN candidates cc USING(global_index)
        JOIN native_rows n USING(global_index) JOIN captures cp USING(capture_id)
        JOIN territory_capture tc USING(capture_id) JOIN territory_group tg USING(group_id)
        GROUP BY cc.city,tc.role,tg.all_in_train,tg.unknown_member_coordinate
        ORDER BY cc.city,tc.role,tg.all_in_train,tg.unknown_member_coordinate''')
    assert sum(x['n'] for x in corrected) == 243517
    extra = records('''SELECT m.global_index,m.image_uid FROM manifest m LEFT JOIN observations o
        USING(global_index) WHERE o.global_index IS NULL ORDER BY m.global_index''')
    assert len(extra) == 2
    c.execute('CREATE TEMP TABLE v(capture INTEGER,idx INTEGER PRIMARY KEY,uid TEXT,slot INTEGER,nviews INTEGER,date TEXT,fov REAL)')
    with gzip.open(VIEWS, 'rt') as f:
        for line in f:
            x = json.loads(line)
            m = x['original_metadata']
            c.execute('INSERT INTO v VALUES (?,?,?,?,?,?,?)', (x['capture_id'],x['global_index'],x['image_uid'],x['view_in_capture'],x['n_views_capture'],str(m.get('capture_date')),m.get('fov')))
    c.execute('''CREATE TEMP TABLE complete AS SELECT v.capture,cc.city,COUNT(*) AS views,
        COUNT(DISTINCT v.slot) AS slots,MIN(v.slot) AS minslot,MAX(v.slot) AS maxslot
        FROM v JOIN candidates cc ON cc.global_index=v.idx AND cc.image_uid=v.uid
        JOIN observations o ON o.global_index=v.idx AND o.image_uid=v.uid AND o.status='ok'
        WHERE v.nviews=4 GROUP BY v.capture,cc.city
        HAVING COUNT(*)=4 AND COUNT(DISTINCT v.slot)=4 AND MIN(v.slot)=0 AND MAX(v.slot)=3''')
    arr = np.load(EDGES, mmap_mode='r')
    c.execute('CREATE TEMP TABLE edges(a INTEGER,b INTEGER,d REAL,sa INTEGER,sb INTEGER,creator INTEGER)')
    c.executemany('INSERT INTO edges VALUES (?,?,?,?,?,?)',
        ((int(e['id_a']),int(e['id_b']),float(e['distance_m']),int(e['seq_a']),int(e['seq_b']),int(e['creator_id'])) for e in arr))
    counts = records('''SELECT a.city,COUNT(*) AS pairs FROM edges e JOIN complete a ON a.capture=e.a
        JOIN complete b ON b.capture=e.b AND b.city=a.city WHERE e.d<=10 GROUP BY a.city''')
    assert counts == [{'city':'zurich','pairs':949}], counts
    c.execute('''CREATE TEMP TABLE selected AS SELECT e.* FROM edges e JOIN complete a ON a.capture=e.a
        JOIN complete b ON b.capture=e.b AND b.city=a.city WHERE e.d<=10''')
    pairs = records('SELECT * FROM selected')
    cap_ids = {x[k] for x in pairs for k in ('a','b')}
    cap_meta = {x['capture_id']:x for x in records('''SELECT cp.capture_id,cp.capture_track,cp.group_id,
        cp.sequence_id,cp.capture_supported,cp.development_only,cp.date_resolution,tc.role,
        tg.all_in_train,tg.unknown_member_coordinate,tg.min_dist_reserved_m
        FROM captures cp JOIN territory_capture tc USING(capture_id) JOIN territory_group tg USING(group_id)
        WHERE cp.capture_id IN (SELECT a FROM selected UNION SELECT b FROM selected)''')}
    assert set(cap_meta) == cap_ids
    dates = records('''SELECT v.capture,COUNT(DISTINCT date) AS date_values,MIN(date) AS date,
        MIN(fov) AS min_fov,MAX(fov) AS max_fov FROM v WHERE capture IN
        (SELECT a FROM selected UNION SELECT b FROM selected) GROUP BY capture''')
    date_map = {x['capture']:x for x in dates}
    profile = collections.Counter()
    sequences = collections.Counter()
    creators = collections.Counter()
    elapsed_days = []
    parent = {i:i for i in cap_ids}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for p in pairs:
        a,b = cap_meta[p['a']],cap_meta[p['b']]
        parent[find(p['a'])] = find(p['b'])
        profile['track_'+str(tuple(sorted((a['capture_track'],b['capture_track']))))] += 1
        safe = all(x['all_in_train']==1 and x['unknown_member_coordinate']==0 and x['role']=='train' for x in (a,b))
        profile['both_whole_groups_known_training' if safe else 'whole_group_training_not_met'] += 1
        profile['same_group' if a['group_id']==b['group_id'] else 'different_group'] += 1
        profile['same_recorded_sequence' if p['sa']==p['sb'] else 'different_recorded_sequence'] += 1
        sequences[tuple(sorted((p['sa'],p['sb'])))] += 1
        creators[p['creator']] += 1
        da,db = date_map[p['a']],date_map[p['b']]
        assert da['date_values']==db['date_values']==1
        try:
            gap = abs(int(da['date'])-int(db['date']))/86400000
            elapsed_days.append(gap)
            for threshold in (1,30,180,365):
                if gap >= threshold: profile['recorded_date_gap_ge_'+str(threshold)+'d'] += 1
        except (ValueError,TypeError):
            profile['date_gap_unknown'] += 1
    masks = records('''SELECT o.E_bits_hex,n.usable_bits,COUNT(*) AS n FROM v
        JOIN observations o ON o.global_index=v.idx JOIN native_rows n ON n.global_index=v.idx
        WHERE v.capture IN (SELECT a FROM selected UNION SELECT b FROM selected)
        GROUP BY o.E_bits_hex,n.usable_bits''')
    cameras = records('''SELECT o.camera_json,COUNT(*) AS n FROM v JOIN observations o ON o.global_index=v.idx
        WHERE v.capture IN (SELECT a FROM selected UNION SELECT b FROM selected) GROUP BY o.camera_json''')
    after = DB.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
    assert digest(VIEWS)=='855b4a9efcbe3a3fcf31b63da2b1a385ec75bc42effd5e209f2cb5b45c10a935'
    edge_receipt = json.loads((EDGES.parent/'completion.json').read_text())
    assert digest(EDGES)==edge_receipt['output_sha256']['candidate_edges.npy']
    proc = {s.split(':')[0]:s.split(':',1)[1].strip() for s in Path('/proc/self/status').read_text().splitlines() if ':' in s}
    output = dict(schema='task9_root_metadata_check_v1',
        input_bindings=dict(db_path=str(DB),db_sha256_reused_verified_this_turn=prior['sha256'],
            db_size=before.st_size,db_mtime_ns=before.st_mtime_ns,views_sha256=digest(VIEWS),edges_sha256=digest(EDGES)),
        corrected_group_join=corrected,manifest_only_rows=extra,repeat_counts=counts,
        captures=len(cap_ids),views=4*len(cap_ids),candidate_graph_components=len({find(i) for i in cap_ids}),
        component_sizes=sorted(collections.Counter(find(i) for i in cap_ids).values(),reverse=True),
        pair_profile=dict(profile),sequence_pair_counts=[dict(sequence_pair=list(k),pairs=v) for k,v in sequences.most_common()],
        creator_pair_counts=[dict(creator=k,pairs=v) for k,v in creators.most_common()],
        recorded_gap_days_quantiles=np.percentile(elapsed_days,[0,25,50,75,100]).tolist(),
        fov_values=sorted({x[k] for x in dates for k in ('min_fov','max_fov')}),
        mask_patterns=masks,camera_patterns=cameras,
        limits=['All counts are metadata support, not independent places or scientific effects.',
          'Four views and recorded fov do not certify equal pixels, exclusion status or heading invariance.',
          'Candidate-graph components are dependence diagnostics, not certified place units.',
          'Whole-group training status uses captures.group_id, never territory number.',
          'Model capture_track is recorded exposure, not a fresh permission for outcomes.'],
        cost=dict(wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),
          proc_VmHWM=proc.get('VmHWM'),proc_VmRSS=proc.get('VmRSS'),getrusage_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    (OUT/'root_support_check.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:output[k] for k in ('corrected_group_join','repeat_counts','captures','views','candidate_graph_components','pair_profile','recorded_gap_days_quantiles','fov_values','mask_patterns','cost')}))

if __name__ == '__main__':
    main()
