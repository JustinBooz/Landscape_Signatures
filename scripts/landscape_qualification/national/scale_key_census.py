"""K0 native release key/constituent census, generated inputs only.

A bounded indexed metadata spool, not a moment/score reader or admission token.
The actual entry always refuses. Producer paths are a future input proposal.
"""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import stat
import sys
import time
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.landscape_qualification.national import identity_join as J

VERSION = 'scale_key_census_generated_v2'
FIXTURE = 'generated_scale_key_census_v1'
STAGES = ('01_sources', '02_constituents', '03_memberships', '04_summary')
LIMITS = dict(source_bytes=32<<20, rows_per_source=10000, row_group_bytes=8<<20,
              batch_rows=256, text_bytes=4096, scopes=56, output_bytes=128<<20,
              attempts=2, wall_seconds=120, cpu_seconds=90, rchar_bytes=1<<30,
              rss_bytes=4<<30, host_available_bytes=24<<30, disk_floor_bytes=40<<30)
CLOSED = dict(actual_metadata_acquired=False, feature_access_authorized=False,
              raw_image_access_authorized=False, parameter_access_authorized=False,
              national_population_qualified=False, independent_place_qualified=False,
              acquisition_independence_qualified=False, gate_B_complete=False)
PURPOSES = J.BLOCKS
# Producer schema.py / identity.run_partitions; added fields are created there.
TYPES = {
 'members':dict(capture_id='int64', n_views='int64', bucket='int16'),
 'captures':dict(capture_id='int64', capture_key='string', source_code='int8', group_id='int64',
   identity_stratum='int8', capture_track='int8', development_only='bool', capture_supported='bool', population='bool',
   n_supported_views='int8', n_sources='int8', capture_e='float64', capture_n='float64', coord_basis='int8', coord_version='string'),
 'groups':dict(group_id='int64', group_key='string', n_captures='int64', n_supported_captures='int64',
   identity_stratum='int8', mixed='bool', n_sources='int8', n_sequences='int32', capture_track='int8', development_only='bool'),
 'rows':dict(global_index='int64', capture_id='int64', canonical_row='int64', row_role='int8',
   source_code='int8', view_slot='string', retained_bits='uint64', usable_bits='uint64', n_usable='int8', support_status='int8'),
 'manifest':dict(global_index='int64', image_uid='large_string', source='large_string'),
 'views':dict(global_index='int64', capture_id='int64', group_id='int64', capture_track='int8',
   n_usable='int8', usable_bits='uint64', view_in_capture='int8', n_views_capture='int8',
   source_code='int8', identity_stratum='int8', development_only='bool')}
KEYS = {r:next(iter(cols)) for r,cols in TYPES.items()}
NULLABLE = {'captures':{'capture_e','capture_n'}}
SUPPORTED = 0
CODE_FILES = (Path(__file__),Path(J.__file__),Path(J.A.__file__),*J.HELPER_FILES[1:])
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
HEADER_EVIDENCE = {
 'national_metadata_actual_v3/preflight.json':'d6587edfb2cc7eb78bae9bfadb7e3a265f7e9aa83791cbbd87a5c175a8896628',
 'C0_join/full_city_preflight_v3_r2/preflight.json':'0db59fd9c7eea1a936455b9ee141a4024bdba8fdd84eba4da825543898689a25'}


def require(ok, message):
    if not ok: raise ValueError(message+'; actual metadata and numerical access remain closed')

def encode(x): return (json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(x): return hashlib.sha256(encode(x)).hexdigest()
def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def integer(v,lo=0,hi=(1<<63)-1): return type(v) is int and lo<=v<=hi

def regular(path):
    p=Path(path); st=p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink==1,'nonregular/symlink/hardlinked file')
    return J.A.stamp(p)

def file_state(st):
    require(stat.S_ISREG(st.st_mode) and st.st_nlink==1,'file must remain singly linked and regular')
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_nlink)

def check_scopes(scopes):
    require(isinstance(scopes,list) and 0<len(scopes)<=LIMITS['scopes'],'finite scope roster required')
    names=set()
    for s in scopes:
        require(set(s)=={'name','H','W','x0','y0','cell_m','block_m'},'scope fields differ')
        require(type(s['name']) is str and 0<len(s['name'])<=64 and s['name'] not in names,'invalid/repeated scope')
        names.add(s['name'])
        require(integer(s['H'],1,10000) and integer(s['W'],1,10000),'invalid finite grid')
        for k in ('x0','y0','cell_m','block_m'):
            require(type(s[k]) in (int,float) and math.isfinite(s[k]),'nonfinite grid coordinate')
        require(s['cell_m']>0 and s['block_m']>0,'invalid grid width')
    return scopes

def semantic(role,row):
    require(set(row)==set(TYPES[role]),'projected row schema differs')
    for k,t in TYPES[role].items():
        v=row[k]
        if v is None:
            require(k in NULLABLE.get(role,set()),'required null '+role+'.'+k); continue
        if t in ('string','large_string'):
            require(type(v) is str and 0<len(v.encode())<=LIMITS['text_bytes'] and '\0' not in v,'invalid/budget-exceeding identity text')
        elif t=='bool': require(type(v) is bool,'boolean metadata must be exact bool')
        elif t=='float64':
            require(type(v) is float,'coordinate metadata must retain float64 domain')
            require(not math.isinf(v),'infinite coordinate')
        elif t=='uint64': require(integer(v,0,(1<<64)-1),'invalid uint64 mask')
        else:
            bits=int(t[3:]);require(integer(v,-(1<<(bits-1)),(1<<(bits-1))-1),'wrong integer source domain')
    require(integer(row[KEYS[role]]),'invalid explicit primary key')
    for k in ('capture_id','group_id','canonical_row'):
        if k in row:require(integer(row[k]),'invalid foreign identity')
    for k,hi in (('source_code',7),('identity_stratum',3),('coord_basis',3),('row_role',1),('support_status',3)):
        if k in row:require(integer(row[k],0,hi),'unknown enum '+k)
    if 'capture_track' in row: require(integer(row['capture_track'],-1,3),'unknown native track')
    if 'n_usable' in row:
        require(integer(row['n_usable'],0,64) and row['usable_bits'].bit_count()==row['n_usable'],'mask/popcount mismatch')
    if role=='rows':
        require(row['usable_bits'] & ~row['retained_bits']==0,'usable outside retained')
        require((row['row_role']==0)==(row['global_index']==row['canonical_row']),'role/canonical disagreement')
        require(row['support_status']!=0 or row['n_usable']>0,'supported without usable cells')
        require(row['support_status']!=1 or row['retained_bits']==0,'fully masked with retained cells')
        require(row['support_status']!=3 or row['n_usable']==0,'all-zero code with usable cells')
    if role=='captures':
        require(integer(row['n_supported_views'],0,127) and row['capture_supported']==(row['n_supported_views']>0),'capture support/count disagreement')
        require(integer(row['n_sources'],1,8),'invalid capture source count')
    if role=='groups':
        require(integer(row['n_captures'],1) and integer(row['n_supported_captures'],0,row['n_captures']),'invalid full group counts')
        require(integer(row['n_sources'],1,8) and integer(row['n_sequences'],0),'invalid group counts')
    if role=='views':require(integer(row['n_views_capture'],1,127) and integer(row['view_in_capture'],0,row['n_views_capture']-1),'invalid view ordinal/count')
    if role=='members':require(integer(row['n_views'],1,127) and row['bucket']==row['capture_id']%256,'release member count/bucket mismatch')
    if role=='manifest':require(row['source'] in J.A.SOURCE_NAMES,'unknown manifest source')


class Audit(J.JoinAudit):
    """Reuse reviewed directory lock, DB inode and canonical checkpoint integrity."""
    def __init__(self,out):
        super().__init__(out,LIMITS['batch_rows'],LIMITS['wall_seconds'],LIMITS['output_bytes'])
        self.owned=None;self.extra_hash_bytes=0;self.receipts={};self.database_seal=None
    def guard(self):
        super().guard()
        self.check_receipts()
        if self.owned:self.owned.check()
        c=self.cost_snapshot()
        require(c['cpu_user_seconds']+c['cpu_system_seconds']<=LIMITS['cpu_seconds'],'CPU allowance exceeded')
        require(c['process_io_delta'].get('rchar',0)<=LIMITS['rchar_bytes'],'logical process read allowance exceeded')
    def write_json(self,name,data):
        self.check_receipts();self.check_database()
        require(not os.path.lexists(self.out/name),'immutable receipt already exists')
        result=super().write_json(name,data)
        require(encode(self.read_receipt(name))==encode(data),'published receipt content differs')
        self.check_receipts();self.check_database()
        return result
    def check_receipts(self):
        """Missing required names are errors, not unused attempt slots."""
        self.check_mount()
        for name,(state,_) in self.receipts.items():
            require(file_state(os.stat(name,dir_fd=self.output_fd,follow_symlinks=False))==state,
                    'required immutable receipt missing/changed: '+name)
    def read_receipt(self,name):
        """Bounded full readback; pin required presence and content for this run."""
        require(Path(name).name==name and name.endswith('.json'),'unsafe receipt read')
        self.check_receipts();self.check_database()
        fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=self.output_fd)
        try:
            before=file_state(os.fstat(fd));require(before[2]<=4<<20,'receipt exceeds bounded read size')
            data=os.pread(fd,before[2]+1,0)
            require(len(data)==before[2] and file_state(os.fstat(fd))==before and
                    file_state(os.stat(name,dir_fd=self.output_fd,follow_symlinks=False))==before,
                    'receipt changed during full readback')
            binding=(before,hashlib.sha256(data).hexdigest());self.extra_hash_bytes+=len(data)
            require(name not in self.receipts or self.receipts[name]==binding,'immutable receipt content changed')
            value=json.loads(data);self.receipts[name]=binding
        finally:os.close(fd)
        self.check_receipts();self.check_database()
        return value
    def check_database(self):
        super().check_database()
        if self.database_seal is not None:
            require(all(not os.path.lexists(self.out/('identity.sqlite'+suffix)) for suffix in ('-journal','-wal','-shm')),
                    'sealed output database acquired a journal/sidecar')
            require(file_state(os.fstat(self.database_fd))==self.database_seal and
                    file_state(os.stat('identity.sqlite',dir_fd=self.output_fd,follow_symlinks=False))==self.database_seal,
                    'final database state changed during/after full hash')
    def seal_database(self):
        """Pin the full state before the single existing DB hash; no second pass."""
        require(self.database_seal is None and self.database_fd is not None and self.db is None,
                'final database seal requires closed SQLite and held descriptor')
        self.check_database();self.database_seal=file_state(os.fstat(self.database_fd));self.check_database()
    def final_readback(self,required):
        require(set(required)<=set(self.receipts),'required final receipt was never pinned')
        for name in sorted(self.receipts):self.read_receipt(name)
        self.guard();self.check_database();self.check_receipts()
    def cost_report(self):
        c=self.cost_snapshot()
        return dict(wall_seconds=c['wall_seconds'],cpu_seconds=c['cpu_user_seconds']+c['cpu_system_seconds'],
            peak_rss_bytes=c['peak_rss_bytes'],hash_bytes=c['full_hash_bytes']+self.extra_hash_bytes,
            projected_compressed_bytes=sum(x['projected_compressed_bytes'] for x in c['projected_reads']),
            projected_passes=dict(Counter(next(k for k,p in self.owned.paths.items() if str(p)==x['path']) for x in c['projected_reads'])),
            integrity=c['checkpoint_integrity'],io=c['process_io_delta'],storage=c['storage_highwater_observed_bytes'])


class Sources:
    """Fixed small inventory, pinned input directory/files, explicit generated markers."""
    def __init__(self,fixture,out):
        self.files={};self.fds=[];self.path=Path(fixture).absolute();self.out=Path(out).absolute()
        require(self.path.resolve()==self.path and self.out.resolve()==self.out,'symlinked input/output path')
        self.root=self.path.parent
        require(self.root!=self.out and not self.out.is_relative_to(self.root) and not self.root.is_relative_to(self.out),'source/output path overlap')
        self.directory=J.mount_identity(self.root)
        fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW);self.fds.append(fd)
        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
        try:
            self._pin(self.path)
            require(self.files[self.path]['bytes']<=1<<20,'fixture receipt too large')
            self.receipt=json.loads(self.path.read_text())
            r=self.receipt
            require(set(r)=={'version','scope','generation','sources','scopes'} and r['version']==FIXTURE and r['scope']=='generated_only','explicit generated fixture required')
            require(type(r['generation']) is str and r['generation'].startswith('generated:') and len(r['generation'])<=128,'generated identity missing')
            check_scopes(r['scopes']);require(set(r['sources'])==set(TYPES),'exact six generated roles required')
            self.paths={}
            for role,e in r['sources'].items():
                require(set(e)=={'file','sha256'} and type(e['file']) is str and Path(e['file']).name==e['file'],'unsafe source file')
                require(type(e['sha256']) is str and len(e['sha256'])==64 and all(x in '0123456789abcdef' for x in e['sha256']),'invalid source digest')
                p=self.root/e['file'];self._pin(p);self.paths[role]=p
            require(sum(v['bytes'] for v in self.files.values())<=LIMITS['source_bytes'],'fixture total byte cap')
            self.check()
        except BaseException:self.close();raise
    def _pin(self,p):
        require(p not in self.files,'source alias')
        s=regular(p);require((s['device'],s['inode']) not in {(v['device'],v['inode']) for v in self.files.values()},'source inode alias')
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK);self.fds.append(fd)
        require((os.fstat(fd).st_dev,os.fstat(fd).st_ino)==(s['device'],s['inode']),'source open drift')
        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB);self.files[p]=s
    def check(self):
        require(J.mount_identity(self.root)==self.directory,'input directory/mount drift')
        for p,s in self.files.items():require(regular(p)==s,'source identity changed')
        if self.out.exists():
            inodes={(s['device'],s['inode']) for s in self.files.values()}
            for p in self.out.iterdir():
                st=p.lstat();require(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and (st.st_dev,st.st_ino) not in inodes,'output/source alias or nonregular file')
    def close(self):
        for fd in self.fds:os.close(fd)
        self.fds=[]


def headers_and_hashes(a,s):
    headers={}
    a.bind(s.path)
    for role,path in s.paths.items():
        a.bind(path,s.receipt['sources'][role]['sha256']);a.guard()
        with pq.ParquetFile(path) as p:
            md=p.schema_arrow.metadata or {}
            require(md.get(b'qualification_kind')==FIXTURE.encode() and md.get(b'qualification_generation')==s.receipt['generation'].encode() and md.get(b'qualification_role')==role.encode(),'unmarked/wrong-generation source')
            require(set(p.schema_arrow.names)==set(TYPES[role]),'generated projection columns differ')
            for name,t in TYPES[role].items():
                got=p.schema_arrow.field(name).type
                require(got==pa.type_for_alias(t),'source field type differs '+role+'.'+name)
            require(p.metadata.num_rows<=LIMITS['rows_per_source'],'fixture row cap')
            peak=max((sum(p.metadata.row_group(i).column(j).total_uncompressed_size for j in range(len(TYPES[role]))) for i in range(p.metadata.num_row_groups)),default=0)
            require(peak<=LIMITS['row_group_bytes'],'row-group decoded byte allowance')
            headers[role]=dict(rows=p.metadata.num_rows,row_groups=p.metadata.num_row_groups,projected_compressed_bytes=sum(p.metadata.row_group(i).column(j).total_compressed_size for i in range(p.metadata.num_row_groups) for j in range(len(TYPES[role]))),maximum_row_group_uncompressed_bytes=peak,schema={k:str(p.schema_arrow.field(k).type) for k in TYPES[role]})
        s.check()
    return headers


def schema_table(l,role):
    cols=[]
    for k,t in TYPES[role].items():
        sql='TEXT' if t in ('string','large_string','uint64') else 'REAL' if t=='float64' else 'INTEGER'
        cols.append(k+' '+sql+(' PRIMARY KEY' if k==KEYS[role] else ''))
    l.db.execute('CREATE TABLE '+role+'('+','.join(cols)+')')
    if role in ('rows','views'):l.db.execute(f'CREATE INDEX {role}_capture ON {role}(capture_id,global_index)')
    if role=='manifest':l.db.execute('CREATE UNIQUE INDEX manifest_uid ON manifest(image_uid)')
    if role=='captures':l.db.execute('CREATE UNIQUE INDEX capture_key ON captures(capture_key)');l.db.execute('CREATE INDEX capture_group ON captures(group_id,capture_id)')
    if role=='groups':l.db.execute('CREATE UNIQUE INDEX group_key ON groups(group_key)')

def row_stream(a,s,role):
    previous=-1
    for batch in a.batches(s.paths[role],list(TYPES[role])):
        s.check()
        for r in batch:
            semantic(role,r);key=r[KEYS[role]]
            require(key>previous,'duplicate/nonmonotonic explicit '+role+' key');previous=key
            yield r


def source_stage(l,a,s,headers):
    l.db.execute('CREATE TABLE sources(role TEXT PRIMARY KEY,body_sha256 TEXT,header_json TEXT)')
    for role in TYPES:l.db.execute('INSERT INTO sources VALUES(?,?,?)',(role,s.receipt['sources'][role]['sha256'],encode(headers[role]).decode()))


def constituent_stage(l,a,s):
    """One projected pass per source. Only release-linked native records retained."""
    db=l.db
    db.execute('CREATE TABLE denominators(role TEXT,label TEXT,n INTEGER NOT NULL,PRIMARY KEY(role,label)) WITHOUT ROWID')
    db.execute('CREATE TABLE widths(role TEXT,field TEXT,max_utf8 INTEGER NOT NULL,nulls INTEGER NOT NULL,text_utf8_bytes INTEGER NOT NULL,PRIMARY KEY(role,field)) WITHOUT ROWID')
    db.execute('CREATE TABLE native_group_counts(group_id INTEGER PRIMARY KEY,n INTEGER NOT NULL,supported INTEGER NOT NULL)')
    totals=Counter();widths={}
    def account(role,r,selected):
        totals['total']+=1;totals['retained' if selected else 'outside_release']+=1
        for k in ('source_code','support_status','capture_track','identity_stratum','capture_supported'):
            if k in r:totals[k+':'+str(r[k])]+=1
        for k,v in r.items():
            width=len(v.encode()) if isinstance(v,str) else 0
            old=widths.setdefault(k,[0,0,0]);old[0]=max(old[0],width);old[1]+=int(v is None);old[2]+=width
    for role in ('members','captures','groups','rows','manifest','views'):
        totals.clear();widths.clear()  # bounded declared domains/columns, never identity dictionaries
        schema_table(l,role);kept=[]
        for r in row_stream(a,s,role):
            if role=='members': selected=True
            elif role=='captures':
                db.execute('INSERT INTO native_group_counts VALUES(?,1,?) ON CONFLICT(group_id) DO UPDATE SET n=n+1,supported=supported+excluded.supported',(r['group_id'],int(r['capture_supported'])))
                selected=db.execute('SELECT 1 FROM members WHERE capture_id=?',(r['capture_id'],)).fetchone() is not None
                require(selected==(r['population'] and r['capture_supported']),'complete supported population/release membership differs')
            elif role=='groups':selected=db.execute('SELECT 1 FROM captures WHERE group_id=? LIMIT 1',(r['group_id'],)).fetchone() is not None
            elif role=='manifest':selected=db.execute('SELECT 1 FROM rows WHERE global_index=?',(r['global_index'],)).fetchone() is not None
            else:selected=db.execute('SELECT 1 FROM members WHERE capture_id=?',(r['capture_id'],)).fetchone() is not None
            account(role,r,selected)
            if selected:kept.append(r)
            if len(kept)>=a.batch_rows:l.put(role,kept,list(TYPES[role]));kept=[]
        l.put(role,kept,list(TYPES[role]))
        db.executemany('INSERT INTO denominators VALUES(?,?,?)',[(role,k,v) for k,v in sorted(totals.items())])
        db.executemany('INSERT INTO widths VALUES(?,?,?,?,?)',[(role,k,*v) for k,v in sorted(widths.items())])
    # Every release capture and every original export/constituent is resolved.
    checks=[
      ('SELECT m.capture_id FROM members m LEFT JOIN captures c USING(capture_id) WHERE c.capture_id IS NULL OR c.capture_supported IS NOT 1 OR c.n_supported_views!=m.n_views','release capture support/count closure'),
      ('SELECT c.capture_id FROM captures c LEFT JOIN groups g USING(group_id) WHERE g.group_id IS NULL OR c.capture_track!=g.capture_track OR c.identity_stratum!=g.identity_stratum OR c.development_only!=g.development_only','capture/group metadata mismatch'),
      ('SELECT g.group_id FROM groups g LEFT JOIN native_group_counts n USING(group_id) WHERE n.group_id IS NULL OR g.n_captures!=n.n OR g.n_supported_captures!=n.supported','whole native group denominator mismatch'),
      ('SELECT r.global_index FROM rows r LEFT JOIN rows c ON c.global_index=r.canonical_row WHERE c.global_index IS NULL OR c.row_role!=0 OR c.canonical_row!=c.global_index OR c.capture_id!=r.capture_id OR c.view_slot!=r.view_slot','canonical export closure mismatch'),
      ('SELECT r.global_index FROM rows r LEFT JOIN manifest m USING(global_index) WHERE m.global_index IS NULL','manifest/native row closure missing'),
      ('SELECT v.global_index FROM views v LEFT JOIN rows r USING(global_index) LEFT JOIN captures c ON c.capture_id=v.capture_id WHERE r.global_index IS NULL OR r.row_role!=0 OR r.support_status!=0 OR r.capture_id!=v.capture_id OR r.usable_bits!=v.usable_bits OR r.n_usable!=v.n_usable OR c.capture_id IS NULL OR c.capture_supported IS NOT 1 OR c.group_id!=v.group_id OR c.capture_track!=v.capture_track OR c.n_supported_views!=v.n_views_capture OR c.source_code!=v.source_code OR c.identity_stratum!=v.identity_stratum OR c.development_only!=v.development_only','supported view/native/capture mismatch'),
      ('SELECT r.global_index FROM rows r LEFT JOIN views v USING(global_index) WHERE r.row_role=0 AND r.support_status=0 AND v.global_index IS NULL','supported canonical view absent'),
    ]
    for query,message in checks:l.none(query,message)
    # Bound producer sources remain distinct: manifest matches the native row;
    # view source matches capture first-source, not every row source.
    for r in db.execute('SELECT r.source_code,m.source FROM rows r JOIN manifest m USING(global_index)'):
        require(J.A.SOURCE_NAMES[r[0]]==r[1],'row/manifest provider mismatch')
    for c in db.execute('SELECT capture_id,n_supported_views,n_sources FROM captures ORDER BY capture_id'):
        found=db.execute('SELECT count(*),min(view_in_capture),max(view_in_capture),count(DISTINCT view_in_capture) FROM views WHERE capture_id=?',(c[0],)).fetchone()
        require(tuple(found)==(c[1],0,c[1]-1,c[1]),'complete view ordinals/count mismatch')
        nsrc=db.execute('SELECT count(DISTINCT source_code) FROM rows WHERE capture_id=?',(c[0],)).fetchone()[0]
        require(nsrc==c[2],'complete row-provider source count mismatch')


def membership_stage(l,a,s):
    db=l.db
    db.execute('CREATE TABLE memberships(scope TEXT,capture_id INTEGER,cell INTEGER,source INTEGER,bx INTEGER,by INTEGER,group_id INTEGER,stratum INTEGER,track INTEGER,development INTEGER,PRIMARY KEY(scope,capture_id)) WITHOUT ROWID')
    db.execute('CREATE TABLE old_keys(scope TEXT,cell INTEGER,source INTEGER,bx INTEGER,by INTEGER,n INTEGER,PRIMARY KEY(scope,cell,source,bx,by)) WITHOUT ROWID')
    db.execute('CREATE TABLE refined_keys(scope TEXT,cell INTEGER,source INTEGER,bx INTEGER,by INTEGER,group_id INTEGER,stratum INTEGER,track INTEGER,development INTEGER,n INTEGER,PRIMARY KEY(scope,cell,source,bx,by,group_id,stratum,track,development)) WITHOUT ROWID')
    db.execute('CREATE TABLE dependence_cells(group_id INTEGER,scope TEXT,cell INTEGER,bx INTEGER,by INTEGER,n INTEGER,PRIMARY KEY(group_id,scope,cell,bx,by)) WITHOUT ROWID')
    db.execute('CREATE TABLE dependence_scopes(group_id INTEGER,scope TEXT,n INTEGER,PRIMARY KEY(group_id,scope)) WITHOUT ROWID')
    db.execute('CREATE TABLE scope_counts(scope TEXT,label TEXT,n INTEGER,PRIMARY KEY(scope,label)) WITHOUT ROWID')
    db.execute('CREATE TABLE capture_scope_counts(capture_id INTEGER PRIMARY KEY,n INTEGER)')
    db.execute('CREATE TABLE purpose_rules(purpose TEXT PRIMARY KEY,default_status TEXT) WITHOUT ROWID')
    db.executemany('INSERT INTO purpose_rules VALUES(?,?)',[(p,'unknown_closed') for p in PURPOSES])
    db.execute("""CREATE VIEW protections AS SELECT c.capture_id,p.purpose,
        CASE WHEN p.purpose!='capture_track_test' THEN p.default_status
             WHEN c.capture_track=3 THEN 'member_closed'
             WHEN c.capture_track=-1 THEN 'unknown_closed'
             ELSE 'not_member_no_access_grant' END status
        FROM captures c CROSS JOIN purpose_rules p""")
    db.execute('CREATE TABLE protection_counts(purpose TEXT,status TEXT,n INTEGER,PRIMARY KEY(purpose,status)) WITHOUT ROWID')
    def up(table,cols,vals):
        db.execute(f'INSERT INTO {table} VALUES({",".join("?" for _ in vals)},1) ON CONFLICT({cols}) DO UPDATE SET n=n+1',vals)
    cursor=db.execute('SELECT * FROM captures ORDER BY capture_id')
    while batch:=cursor.fetchmany(a.batch_rows):
        a.guard()
        for c in batch:
            for purpose in PURPOSES:
                status=('member_closed' if c['capture_track']==3 else 'unknown_closed' if c['capture_track']==-1 else 'not_member_no_access_grant') if purpose=='capture_track_test' else 'unknown_closed'
                up('protection_counts','purpose,status',(purpose,status))
            e,n=c['capture_e'],c['capture_n'];known=e is not None and n is not None and math.isfinite(e) and math.isfinite(n)
            for scope in s.receipt['scopes']:
                name=scope['name']
                if not known:up('scope_counts','scope,label',(name,'unknown_coordinate'));continue
                col=math.floor((e-scope['x0'])/scope['cell_m']);row=math.floor((n-scope['y0'])/scope['cell_m'])
                if not (0<=row<scope['H'] and 0<=col<scope['W']):up('scope_counts','scope,label',(name,'outside_extent'));continue
                cell=row*scope['W']+col;bx=math.floor(e/scope['block_m']);by=math.floor(n/scope['block_m'])
                require(all(-(1<<63)<=v<(1<<63) for v in (cell,bx,by)),'grid key integer overflow')
                vals=(name,c['capture_id'],cell,c['source_code'],bx,by,c['group_id'],c['identity_stratum'],c['capture_track'],c['development_only'])
                db.execute('INSERT INTO memberships VALUES(?,?,?,?,?,?,?,?,?,?)',vals)
                up('old_keys','scope,cell,source,bx,by',(name,cell,c['source_code'],bx,by))
                up('refined_keys','scope,cell,source,bx,by,group_id,stratum,track,development',(name,cell,c['source_code'],bx,by,c['group_id'],c['identity_stratum'],c['capture_track'],c['development_only']))
                up('dependence_cells','group_id,scope,cell,bx,by',(c['group_id'],name,cell,bx,by))
                up('dependence_scopes','group_id,scope',(c['group_id'],name))
                up('scope_counts','scope,label',(name,'included'))
                up('capture_scope_counts','capture_id',(c['capture_id'],))


def summary_stage(l,a,s):
    db=l.db
    counts={r:db.execute('SELECT count(*) FROM '+r).fetchone()[0] for r in TYPES}
    scopes=[]
    for scope in s.receipt['scopes']:
        name=scope['name'];k=db.execute('SELECT count(*) FROM refined_keys WHERE scope=?',(name,)).fetchone()[0]
        old=db.execute('SELECT count(*) FROM old_keys WHERE scope=?',(name,)).fetchone()[0]
        margin=dict(db.execute('SELECT label,n FROM scope_counts WHERE scope=?',(name,)))
        require(sum(margin.values())==counts['captures'],'scope denominator failure')
        scopes.append(dict(name=name,old_key_count=old,refined_candidate_key_count=k,counts=margin,
             mean_diagonal_fixed_payload_bytes=k*33816,mean_diagonal_theta_payload_bytes=k*50712,
             key_is_final_sufficient=False,query_incidence_exact=False,query_incidence_capture_anchor_upper_bound=margin.get('included',0)*scope['H']*scope['W'],
             incidence_upper_bound_scope='one all-cell-anchor operator, not the complete product/replicate roster',frontier_exact=False))
    source_disagreement=db.execute('SELECT count(*) FROM rows r JOIN captures c USING(capture_id) WHERE r.source_code!=c.source_code').fetchone()[0]
    group_crosscells=db.execute('SELECT count(*) FROM (SELECT group_id FROM dependence_cells GROUP BY group_id HAVING count(*)>1)').fetchone()[0]
    group_crossscopes=db.execute('SELECT count(*) FROM (SELECT group_id FROM dependence_scopes GROUP BY group_id HAVING count(*)>1)').fetchone()[0]
    key_tables=json.loads(db.execute("SELECT artifacts FROM stages WHERE name='03_memberships'").fetchone()[0])['tables']
    result=dict(version=VERSION,scope='generated_only',status='native_metadata_closure_complete_no_access',counts=counts,
        retained_key_tables=key_tables,encoded_bytes_interpretation='exact canonical JSON byte count per keyed SQLite table; physical SQLite/index/rollback bytes separately measured, not equated to JSON bytes',
        denominators=[dict(r) for r in db.execute('SELECT * FROM denominators ORDER BY role,label')],
        widths=[dict(r) for r in db.execute('SELECT * FROM widths ORDER BY role,field')],scopes=scopes,
        membership_count=db.execute('SELECT count(*) FROM memberships').fetchone()[0],
        captures_in_multiple_scopes=db.execute('SELECT count(*) FROM capture_scope_counts WHERE n>1').fetchone()[0],
        dependence_components_multiple_cell_scope_block_memberships=group_crosscells,
        dependence_components_multiple_scopes=group_crossscopes,
        largest_whole_native_component=db.execute('SELECT coalesce(max(n_captures),0) FROM groups').fetchone()[0],
        row_capture_source_disagreements=source_disagreement,
        protections=[dict(r) for r in db.execute('SELECT * FROM protection_counts ORDER BY purpose,status')],
        release_membership='exact_generated_compact_metadata_join',constituent_closure='complete_generated_native_supported_canonical_views',
        common_view_status='unknown_closed',original_adaptive_place_status='unknown_closed',
        model_exposure='unknown_closed',acquisition_independence='unqualified_closed',
        query_incidence_exact=False,frontier_exact=False,
        missing_contracts=['five-purpose applicability and geographic/source/language/local selector bindings','all-family complete constituent/support/generation equality','original adaptive place linkage and qualified place policy','accepted field-cell/tree/radius inputs for exact query incidence','frozen whole-component replicate key and uncertainty roster','actual compact NPZ member admission and byte limits'],
        support_interpretation='native sparse-patch label only; no_patch_data/all_zero_code never imply absent dense-family data',
        **CLOSED)
    require(len(encode(result))<=4<<20,'summary byte allowance')
    db.execute('CREATE TABLE result(id INTEGER PRIMARY KEY,payload TEXT NOT NULL)')
    db.execute('INSERT INTO result VALUES(1,?)',(encode(result).decode(),))


def validate_end(end,signature,i,claim):
    require(set(end)=={'signature','attempt','claim','status','completed_stages','costs','scope','error','database_sha256',*CLOSED},'end schema differs')
    require(end['signature']==signature and end['attempt']==i and end['claim']==claim and end['scope']=='generated_only','end identity/scope changed')
    require(all(type(end[k]) is bool and end[k] is False for k in CLOSED),'end closed flags changed')
    stages=end['completed_stages'];require(type(stages) is list and stages==list(STAGES[:len(stages)]) and len(stages)<=len(STAGES),'end stage prefix invalid')
    require(end['status'] in ('complete','safe_checkpoint','failed_closed'),'end status invalid')
    require(end['status']!='complete' or len(stages)==4,'complete end without stages')
    require(end['status']!='safe_checkpoint' or 0<len(stages)<4,'checkpoint end invalid')
    require(type(end['error']) is str and len(end['error'])<=2048,'end error invalid')
    require(end['status']=='failed_closed' or end['error']=='','nonfailure error')
    require(end['database_sha256'] is None or (type(end['database_sha256']) is str and len(end['database_sha256'])==64 and all(x in '0123456789abcdef' for x in end['database_sha256'])),'DB digest invalid')
    require(end['status']!='complete' or end['database_sha256'] is not None,'complete DB hash absent')
    c=end['costs'];require(set(c)=={'wall_seconds','cpu_seconds','peak_rss_bytes','hash_bytes','projected_compressed_bytes','projected_passes','integrity','io','storage'},'cost schema invalid')
    require(type(c['projected_passes']) is dict and set(c['projected_passes'])<=set(TYPES),'projected pass role invalid')
    require(type(c['integrity']) is dict and set(c['integrity'])=={'table_passes','rows','canonical_bytes','seconds'},'integrity cost schema invalid')
    require(type(c['storage']) is dict and set(c['storage'])=={'database','journal','total'},'storage cost schema invalid')
    require(type(c['io']) is dict and set(c['io'])<={'rchar','wchar','syscr','syscw','read_bytes','write_bytes','cancelled_write_bytes'},'IO cost schema invalid')
    def nonnegative(value):
        if isinstance(value,dict):return all(type(k) is str and nonnegative(v) for k,v in value.items())
        return type(value) in (int,float) and math.isfinite(value) and value>=0
    require(nonnegative(c),'costs must remain finite nonnegative')


def attempts(a,signature,resume):
    claims=[];ended=[]
    for i in range(1,LIMITS['attempts']+1):
        p=a.out/f'attempt_{i}.json';e=a.out/f'attempt_{i}_end.json'
        require(not e.exists() or p.exists(),'end without claim')
        if not p.exists():continue
        require(i==len(claims)+1,'noncontiguous attempts')
        claim=a.read_receipt(p.name);expected=dict(signature=signature,attempt=i,scope='generated_only',**CLOSED)
        require(claim==expected,'attempt claim differs')
        binding=dict(stat=regular(p),sha256=sha_file(p));claims.append(binding)
        if e.exists():
            end=a.read_receipt(e.name);validate_end(end,signature,i,binding);ended.append(end)
    require(not resume or claims,'generation-only resume requires review')
    require(resume or not claims,'existing attempt requires explicit resume')
    require(not any(e['status']=='complete' for e in ended),'completed generation is immutable')
    require(len(claims)<LIMITS['attempts'],'attempt allowance exhausted')
    return len(claims)+1,ended


def run_generated(fixture,out,*,resume=False,stop_after=None):
    require(stop_after is None or stop_after in STAGES[:-1],'invalid safe checkpoint')
    out=Path(out).absolute();s=Sources(fixture,out);a=None;l=None;number=None;signature=None;claim=None
    try:
        if resume:require(out.is_dir(),'missing resumed generation')
        else:out.mkdir(exist_ok=False)
        a=Audit(out);a.owned=s
        with a.ownership():
            allowed={'generation.json','census_generation.json','identity.sqlite','identity.sqlite-journal','summary.json'}|{f'attempt_{i}{suffix}.json' for i in range(1,3) for suffix in ('','_end')}
            require(all(p.name in allowed for p in out.iterdir()),'foreign/uncommitted output requires review')
            for p in out.iterdir():
                if p.suffix=='.json':a.read_receipt(p.name)
            require(not (out/'generation.json').exists() or (out/'identity.sqlite').exists(),'persisted database missing')
            a.guard()
            code={str(p):sha_file(p) for p in CODE_FILES}
            base=dict(version=VERSION,scope='generated_only',fixture_sha256=sha_file(s.path),source_stats={str(p):v for p,v in s.files.items()},code=code,limits=LIMITS,output_identity=a.output_identity)
            signature=digest(base);marker=dict(signature=signature,binding=base,**CLOSED)
            gp=out/'census_generation.json'
            if resume:require(gp.exists() and a.read_receipt(gp.name)==marker,'generation/source/config/code changed')
            else:a.write_json(gp.name,marker)
            number,prior=attempts(a,signature,resume)
            a.write_json(f'attempt_{number}.json',dict(signature=signature,attempt=number,scope='generated_only',**CLOSED))
            cp=out/f'attempt_{number}.json';claim=dict(stat=regular(cp),sha256=sha_file(cp))
            try:
                headers=headers_and_hashes(a,s)
                for p in CODE_FILES:a.bind(p,code[str(p)])
                l=J.Ledger(a)
                require('generation.json' in a.receipts,'native generation marker not pinned')
                completed=[r[0] for r in l.db.execute('SELECT name FROM stages ORDER BY name')]
                require(completed==list(STAGES[:len(completed)]),'checkpoint stage prefix differs')
                funcs=(lambda:source_stage(l,a,s,headers),lambda:constituent_stage(l,a,s),lambda:membership_stage(l,a,s),lambda:summary_stage(l,a,s))
                for stage,fn in zip(STAGES,funcs):
                    l.phase(stage,base,fn)
                    if stage==stop_after:break
                l.verify_integrity();a.close_bindings();s.check();a.guard()
                complete=a.completed_stages==list(STAGES)
                result=json.loads(l.db.execute('SELECT payload FROM result WHERE id=1').fetchone()[0]) if complete else None
                if complete:
                    a.write_json('summary.json',result)
                    require(a.read_receipt('summary.json')==result,'full summary readback differs')
                l.close();l=None
                # DB is sealed, inode held. Full hash and complete canonical
                # readback above are separate measured operations.
                a.seal_database()
                h=hashlib.sha256();offset=0
                while chunk:=os.pread(a.database_fd,1<<20,offset):
                    a.guard();h.update(chunk);a.extra_hash_bytes+=len(chunk);offset+=len(chunk)
                require(offset==a.database_seal[2],'short final database hash')
                a.check_database();a.close_bindings();s.check()
                require(a.read_receipt(gp.name)==marker and regular(cp)==claim['stat'] and sha_file(cp)==claim['sha256'],'generation/claim changed during operation')
                end=dict(signature=signature,attempt=number,claim=claim,status='complete' if complete else 'safe_checkpoint',completed_stages=list(a.completed_stages),costs=a.cost_report(),scope='generated_only',error='',database_sha256=h.hexdigest(),**CLOSED)
                validate_end(end,signature,number,claim);a.write_json(f'attempt_{number}_end.json',end)
                required={'census_generation.json','generation.json',f'attempt_{number}.json',f'attempt_{number}_end.json'}
                if complete:required.add('summary.json')
                a.final_readback(required)
                return dict(status=end['status'],summary=result,end=end,prior_attempt_reports=prior,
                    publication_costs=a.cost_report(),
                    cost_boundary='end costs precede final end serialization/fsync and final receipt readback; publication_costs include that readback, but precede return serialization and lock release; external complete-process timing required; one full DB hash only')
            except BaseException as exc:
                if l is not None:l.close();l=None
                try:
                    a.check_mount();a.check_database();s.check()
                    end=dict(signature=signature,attempt=number,claim=claim,status='failed_closed',completed_stages=list(a.completed_stages),costs=a.cost_report(),scope='generated_only',error=(type(exc).__name__+': '+str(exc))[:2048],database_sha256=None,**CLOSED)
                    validate_end(end,signature,number,claim);a.write_json(f'attempt_{number}_end.json',end)
                except BaseException:pass
                raise
    finally:
        if l is not None:l.close()
        if a is not None:a.owned=None;a.__del__()
        s.close()


def run_actual(*args,**kwargs):
    raise PermissionError('Actual K0 bodies, headers, compact NPZ members, scores and parameters are not admitted or implemented')


def source_proposal():
    """Source/existing-small-receipt only. No actual input stat/header/body access."""
    root=J.A.REPO; native=J.A.NATIVE;release=J.A.RELEASE
    files=[root/'graph_pipeline/explanatory_axes/multilevel'/name for name in ('schema.py','identity.py','score.py','place.py','production.py','model.py')]
    files += [root/'scripts/one_off'/name for name in ('stage_multilevel_region_inputs_20261009.py','stage_study_means_from_view_scores_20261009.py','run_multilevel_regions_20261009.py','multilevel_region_engine_20261009.py')]
    files += list(CODE_FILES)
    prior={}
    for rel,expected in HEADER_EVIDENCE.items():
        data=(EVIDENCE/rel).read_bytes()
        require(len(data)<=1<<20 and hashlib.sha256(data).hexdigest()==expected,'existing header receipt identity changed')
        prior[rel]=json.loads(data)
    old=prior['national_metadata_actual_v3/preflight.json']['sources']
    oldviews=prior['C0_join/full_city_preflight_v3_r2/preflight.json']['sources']['views']
    recorded={r:dict(path=old[r]['stat']['path'],bytes=old[r]['stat']['bytes'],rows=old[r]['rows'],renewed=False) for r in ('captures','groups','rows','manifest')}
    recorded['views']=dict(path=oldviews['stat']['path'],bytes=oldviews['stat']['bytes'],rows=oldviews['rows'],renewed=False)
    body=sum(v['bytes'] for v in recorded.values())
    return dict(version=VERSION,status='separate_header_then_metadata_admission_required',actual_entry_built=False,
      code_and_producer_sha256={str(p):sha_file(p) for p in files},projected_schemas=TYPES,
      runtime=dict(executable=sys.executable,python=sys.version,pyarrow=pa.__version__,sqlite=sqlite3.sqlite_version,parquet_threads=False),
      historical_header_evidence_sha256=HEADER_EVIDENCE,recorded_source_sizes=recorded,
      current_actual_inputs_stat_checked=False,current_actual_headers_read=False,
      source_domains={'null_coordinates':'unknown, not excluded from release denominator','tracks':'-1 excluded/unknown_closed, 0 fit, 1 selection, 2 calibration, 3 test; never permission','source':'row matches manifest; capture/view source can be first source of a mixed-source capture','support':'R06 sparse label, not dense-family availability'},
      input_paths={'captures':str(native/'captures_partition.parquet'),'groups':str(native/'groups_partition.parquet'),'rows':str(native/'rows.parquet'),'views':str(native/'views.parquet'),'manifest':str(J.A.GP/'outputs_v2_vitl/manifest.parquet'),
         'release_places_manifest':str(release/'release/places/places.json'),'release_scores_manifest':str(release/'release/scores.json'),'regional_plan':'/media/jubooz/DISK_4/multilevel_regions_20261009/PLAN.json'},
      needed_header_admission={'parquet':'exact five paths, footer/schema only; resolve recorded release aliases explicitly; no decoded rows','compact_capture_shards':'at most 256 exact paths from bound release manifest; ZIP directory and only capture_id/n_views NPY headers; no member payload yet','other':'small release/partition/production and regional product/geometry manifest bindings; no fitted tree, field, images or model arrays','required_outputs':'resolved file/mount identity, bytes, schemas/nullability, row counts, projected compressed bytes/max uncompressed row group; compact member offset/compressed/uncompressed/CRC/type/shape bounds; source/code/receipt chain'},
      proposed_header_reservation=dict(attempts=1,wall_seconds=180,cpu_seconds=120,rss_bytes=1<<30,
          rchar_bytes=512<<20,output_bytes=16<<20,host_available_bytes=24<<30,disk_floor_bytes=40<<30,
          charged_ranges=dict(parquet_footer_and_reader_allowance=5*(8<<20),small_manifests_aggregate=64<<20,
              compact_header_allowance=256*(256<<10),code_and_existing_receipts=4<<20,
              full_output_hash_and_readback=2*(16<<20),runtime_import_allowance=64<<20),
          range_bytes_total=268<<20,resource_fit_measured=False,admitted=False,
          caveat='Proposed finite stop allowances, not measured runtime; requires a separately reviewed bounded-range reader and external deadline. No complete source-body hashing in header phase.'),
      separately_priced_metadata_admission={'projected_passes_per_attempt':{r:1 for r in TYPES},'separate_full_hash_passes_per_source':1,'compact_reader':'not implemented: only capture_id/n_views members may be added by a reviewed successor; container integrity bytes charged separately','checkpoint_readback':'at stage commit, once on resume, once complete closure; one full DB hash after close; source rescan required for interrupted uncommitted stage','attempts':2,'attempts_are_a_ceiling_not_permission':True,'cost_formula':'sum(full hash bytes + charged projection bytes) + compact decompression + canonical stage/readback bytes + full DB hash + all indexed-spool/journal/read/write traffic and receipts; multiply repeated source/recovery work per attempt','storage':'measure projected key/text widths and all indexed tables before admission; no assertion that generated 128MiB cap fits national data; no full score bank or second moment bank','limits':'actual numerical wall/CPU/rchar/output caps pending header/width census; shared campaign RAM/disk floors apply; actual entry remains closed'},
      metadata_read_allowance_before_spool=dict(recorded_five_parquet_files_bytes=body,
          full_hash_plus_full_file_projection_allowance_bytes=2*body,
          compact_container_full_hash_allowance_bytes=512<<20,
          compact_selected_member_encoded_read_allowance_bytes=512<<20,
          selected_compact_member_uncompressed_integer_payload_bytes=9570939*16,
          compact_sorted_key_replay_minimum_read_plus_write_bytes=2*9570939*16,
          source_and_compact_bytes_before_spool_indexes_journals_readback=2*body+2*(512<<20)+2*9570939*16,
          sorted_member_adapter='separate bounded merge or index traversal required: capture_id is sorted within mod-256 shards, not globally in shard concatenation order; no national Python dictionary',
          forecast_scope='conditional allowance from existing receipts, no current payload/stat verification; input integrity and metadata projections are separate passes; actual indexed-spool, canonical hashing, output and recovery traffic remain additional'),
      query_incidence_exact=False,frontier_exact=False,missing_query_inputs=['accepted field-cell order','fixed adaptive radii','tree topology/cut mapping','frozen replicate weights'],
      unchanged_scientific_scope='no sampling, precision reduction, new scale or independently qualified acquisition/place claim',**CLOSED)


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',required=True);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--stop-after',choices=STAGES[:-1]);args=p.parse_args()
    print(json.dumps(run_generated(args.fixture,args.output,resume=args.resume,stop_after=args.stop_after),sort_keys=True))
if __name__=='__main__':main()
