"""Outcome-blind Step 5 national metadata preparation.

``--forecast`` reads only receipts and Parquet footers. ``--run`` requires an
exact admission file and remains metadata-only: native mmap payloads are never
opened. A missing inherited protection radius closes numerical eligibility.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from graph_pipeline.explanatory_axes.multilevel import schema as S
from . import capture_availability as A
from . import repeat_candidate_views as V
from . import repeat_candidate_roles as R
from . import repeat_candidate_types as T
from . import e3_matched_capacity as E

DEFAULT_OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_metadata_20261229/implementation')
PROTOCOL = V.ROOT/'v2/task5_native_target_metadata_protocol_20261229.json'
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_metadata_20261229')
SCOPE = EVIDENCE/'metadata_scope.json'
PROTECTION = EVIDENCE/'protection_binding.json'
SCOPE_SHA = 'a01bc9b7d430cb4e0ef33b297ed38965456a2901b991814c6c5c76d9fc5acb5b'
PROTECTION_SHA = '6aa2b1405736979a20744a781ed8010538a86c3bb2213392fd742232889321e2'
BANKS = V.BANKS
CAPS = dict(max_wall_seconds=1800, max_cpu_seconds=900, max_rss_bytes=16<<30,
            max_read_bytes=32<<30, max_output_bytes=4<<30, max_batch_bytes=64<<20)
COLS = {
    'captures': ('capture_id','group_id','source_code','sequence_id','creator_id',
                 'capture_track','development_only','capture_supported','population',
                 'capture_e','capture_n','coord_basis','date_resolution','year','season',
                 'n_supported_views'),
    'views': ('global_index','capture_id','group_id','capture_track','n_usable','usable_bits',
              'view_in_capture','n_views_capture','capture_e','capture_n','source_code'),
    'original': ('global_index','image_uid','source','image_type','crop_version','fov','fov_variant'),
    'capture_territory': ('capture_id','territory','role'),
    'group_territory': ('group_id','territory_mask','all_in_train',
                        'unknown_member_coordinate','min_dist_reserved_m','capture_track'),
    **{bank: ('global_index','image_uid','embedding_file','row_index_in_file',
               'is_zero_vector','is_low_norm','source','crop_version','fov','fov_variant')
       for bank in BANKS},
}


def require(value, message):
    if not value:
        raise A.Refusal(message)


def source_bindings(guard=None):
    """Existing producer receipts supply source identities; no directory search."""
    guard = guard or A.Guard(SimpleNamespace(**CAPS))
    base = V.historical_bindings(guard)
    roles, _, _ = R._sources(R.STAGE, guard)
    for name in ('capture_territory','group_territory'):
        base[name] = roles[name]
    base={name:base[name] for name in COLS}
    for name, cols in COLS.items():
        p=Path(base[name]['path']);st=p.stat(follow_symlinks=False)
        require(stat.S_ISREG(st.st_mode) and not p.is_symlink() and
                st.st_size==base[name]['bytes'] and st.st_mtime_ns==base[name]['mtime_ns'],
                f'{name} source stat drift')
        base[name] = {**base[name], 'columns': cols,
                      'device':st.st_dev,'inode':st.st_ino}
    return base


def headers_and_forecast(bindings, guard=None):
    headers = {}
    for name, b in bindings.items():
        p = Path(b['path']); st = p.stat(follow_symlinks=False)
        require(stat.S_ISREG(st.st_mode) and not p.is_symlink(), f'{name} nonregular source')
        require(st.st_size == b['bytes'] and st.st_mtime_ns == b['mtime_ns'], f'{name} source stat drift')
        fd = os.open(p, os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:
            local = guard or A.Guard(SimpleNamespace(**CAPS))
            reader = A._Reader(fd, st.st_size, local)
            f = pq.ParquetFile(reader, pre_buffer=False)
            schema = f.schema_arrow
            require(f.metadata.num_rows == b['rows'], f'{name} row count drift')
            for col in b['columns']:
                require(schema.names.count(col)==1, f'{name}.{col} missing/ambiguous')
                idx=schema.get_field_index(col)
                require(f.metadata.schema.column(idx).path==col, f'{name}.{col} nested')
            if name in BANKS:
                reader.seek(st.st_size-8); tail=reader.read(8)
                require(tail[4:]==b'PAR1', f'{name} Parquet trailer')
                length=struct.unpack('<I',tail[:4])[0]
                require(0<length<=A.FOOTER_CAP-8, f'{name} footer cap')
                reader.seek(st.st_size-8-length)
                require(hashlib.sha256(reader.read(length+8)).hexdigest()==b['footer_sha256'],
                        f'{name} footer differs from binding')
            projection=sum(f.metadata.row_group(i).column(schema.get_field_index(c)).total_compressed_size
                           for i in range(f.metadata.num_row_groups) for c in b['columns'])
            headers[name]={'rows':f.metadata.num_rows,'projected_compressed_bytes':projection,
                           'footer_logical_bytes':reader.footer_bytes,
                           'column_types':{c:str(schema.field(c).type) for c in b['columns']}}
        finally:
            os.close(fd)
    full_hash=sum(x['bytes'] for x in bindings.values())
    projected=sum(x['projected_compressed_bytes'] for x in headers.values())
    footer=sum(x['footer_logical_bytes'] for x in headers.values())
    # A 25% projection margin covers overlapping PyArrow reads. Output budget
    # includes temporary files and readback, both reserved before launch.
    read=full_hash+math.ceil(projected*1.25)+2*footer+(8<<20)+2*CAPS['max_output_bytes']
    forecast={'source_full_hash_bytes':full_hash,'projected_compressed_bytes':projected,
              'footer_bytes_each_pass':footer,'projection_read_margin':1.25,
              'source_and_output_read_upper_bytes':read,
              'source_read_without_output_reserve_bytes':read-2*CAPS['max_output_bytes'],
              'max_output_bytes_including_temporary':CAPS['max_output_bytes'],
              'max_rss_bytes':CAPS['max_rss_bytes'],
              'max_cpu_seconds':CAPS['max_cpu_seconds'],'max_wall_seconds':CAPS['max_wall_seconds'],
              'native_feature_payload_bytes_opened':0,
              'read_cap_pass':read<=CAPS['max_read_bytes']}
    return headers, forecast


def block_label(e, n, folds):
    x=math.floor((e-2483000)/20000)
    y=math.floor((n-1072000)/20000)
    return (x*1000003+y*9176)%folds


def cell_key(e, n):
    require(math.isfinite(e) and math.isfinite(n), 'capture coordinate missing')
    return (math.floor((e-2483000)/1000), math.floor((n-1072000)/1000))


def numerical_rank(raw):
    """Same centered/scaled Gram eigenvalue rule as the matched EDF solver."""
    a=np.asarray(raw,dtype=np.float64)
    if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all():
        return 0
    sd=a.std(axis=0);sd[sd<1e-10]=1
    z=(a-a.mean(axis=0))/sd
    gram=z.T@z
    eigen=np.linalg.eigvalsh((gram+gram.T)*0.5)
    tol=np.finfo(np.float64).eps*max(a.shape)*max(float(eigen[-1]),0)
    require(eigen[0]>=-tol,'materially negative training Gram eigenvalue')
    return int(np.count_nonzero(eigen>tol))


def fold_support(units, radius_m):
    """Pure member-coordinate fold audit. One record per eligible cell/type unit.

    Each unit carries ``members`` as (capture_id, group_id, e, n). Any forbidden
    training member removes its whole group, then any affected training unit.
    """
    require(radius_m in (2000,5000),'unregistered fold buffer')
    results=[]
    for outer in range(3):
        ev=[u for u in units if block_label(*u['cell_center'],3)==outer]
        remain=[u for u in units if block_label(*u['cell_center'],3)!=outer]
        results.append(_fold_side(f'outer_{outer}',remain,ev,radius_m))
        tr_units=results[-1].pop('_train_records')
        for inner in range(2):
            inner_ev=[u for u in tr_units if block_label(*u['cell_center'],2)==inner]
            inner_tr=[u for u in tr_units if block_label(*u['cell_center'],2)!=inner]
            row=_fold_side(f'outer_{outer}_inner_{inner}',inner_tr,inner_ev,radius_m)
            row.pop('_train_records')
            results.append(row)
    return results


def _fold_side(label, candidates, evaluation, radius_m):
    ev_members=[m for u in evaluation for m in u['members']]
    ev_groups={m[1] for m in ev_members}
    tree=cKDTree(np.asarray([(m[2],m[3]) for m in ev_members])) if ev_members else None
    group_excluded=set(ev_groups)
    if tree:
        for u in candidates:
            if any(tree.query((m[2],m[3]),k=1,workers=1)[0]<radius_m for m in u['members']):
                group_excluded.update(m[1] for m in u['members'])
    train=[]; reasons=Counter()
    for u in candidates:
        if any(m[1] in group_excluded for m in u['members']):
            reasons['whole_unit_group_or_buffer']+=1
        else:
            train.append(u)
    tr_cells=len({u['cell'] for u in train}); ev_cells=len({u['cell'] for u in evaluation})
    row={'fold':label,'buffer_m':radius_m,'training_units':len(train),
         'evaluation_units':len(evaluation),'training_distinct_cells':tr_cells,
         'evaluation_distinct_cells':ev_cells,'excluded_training_groups':len(group_excluded),
         'exclusion_counts':dict(reasons),
         'support_pass':min(len(train),len(evaluation),tr_cells,ev_cells)>=100,
         '_train_records':train}
    return row


def _hash_and_project(name, binding, header, guard):
    """One pinned SHA and one projected scan, with actual logical-read metering."""
    path=Path(binding['path'])
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        st=os.fstat(fd);identity=A._identity(st)
        require(stat.S_ISREG(st.st_mode) and st.st_size==binding['bytes'] and
                st.st_mtime_ns==binding['mtime_ns'] and
                st.st_dev==binding['device'] and st.st_ino==binding['inode'],
                f'{name} source drift')
        require(bool(binding.get('sha256')) or name in BANKS,
                f'{name} missing historical SHA binding')
        digest=hashlib.sha256()
        for off in range(0,st.st_size,1<<20):
            size=min(1<<20,st.st_size-off)
            guard.charge(size,'hash')
            blob=os.pread(fd,size,off)
            require(len(blob)==size,f'{name} shortened during SHA')
            digest.update(blob)
        hexdigest=digest.hexdigest()
        if binding.get('sha256'):
            require(hexdigest==binding['sha256'],f'{name} historical SHA conflict')
        reader=A._Reader(fd,st.st_size,guard)
        f=pq.ParquetFile(reader,pre_buffer=False)
        require(f.metadata.num_rows==header['rows'],f'{name} row count drift')
        require({c:str(f.schema_arrow.field(c).type) for c in binding['columns']}==
                header['column_types'],f'{name} projected schema drift')
        reader.phase='projected'
        batches=[]; seen=0
        for batch in f.iter_batches(batch_size=32768,columns=list(binding['columns']),use_threads=False):
            guard.peak_batch_bytes=max(guard.peak_batch_bytes,batch.nbytes)
            require(batch.nbytes<=guard.caps.max_batch_bytes,f'{name} batch cap')
            guard.check()
            batches.append(batch);seen+=len(batch)
        require(seen==header['rows'],f'{name} projected cardinality')
        table=pa.Table.from_batches(batches)
        require(A._identity(os.fstat(fd))==identity and
                A._identity(path.stat(follow_symlinks=False))==identity,
                f'{name} source changed during projection')
        return table,hexdigest
    finally:
        os.close(fd)


def _ordinal(table, column):
    ids=table[column].to_numpy(zero_copy_only=False)
    require(ids.dtype.kind in 'iu' and np.array_equal(ids,np.arange(len(ids))),
            f'{column} not unique ordinal row key')


def _unique_in_range(table,column,limit):
    ids=table[column].to_numpy(zero_copy_only=False)
    require(ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids) and
            (len(ids)==0 or (ids.min()>=0 and ids.max()<limit)),
            f'{column} duplicate or outside source row range')


def _same(a,b):
    eq=pc.or_(pc.fill_null(pc.equal(a,b),False),
              pc.and_(pc.is_null(a),pc.is_null(b)))
    return bool(pc.all(eq).as_py())


def _admission(path,bindings,forecast,out):
    p=Path(path);require(p.stat().st_size<1<<20,'admission too large')
    a=json.loads(p.read_bytes())
    require(a.get('schema')=='step5_native_metadata_admission/1','admission schema')
    require(a.get('code_sha256')==V.sha256(__file__),'code binding')
    require(a.get('protocol_sha256')==V.sha256(PROTOCOL),'protocol binding')
    require(V.sha256(SCOPE)==SCOPE_SHA and V.sha256(PROTECTION)==PROTECTION_SHA,
            'fixed metadata scope/protection evidence changed')
    scope=json.loads(SCOPE.read_bytes());protection=json.loads(PROTECTION.read_bytes())
    require(scope.get('protection_binding_sha256')==PROTECTION_SHA and
            scope.get('applicable_radius_m') is None and
            scope.get('admitted_native_target_population') is False and
            scope.get('feature_access') is False and
            scope.get('primary_fold_admission') is False and
            protection.get('protection',{}).get('applicable_radius_m') is None,
            'closed metadata-only scope not bound')
    require(a.get('metadata_scope_sha256')==SCOPE_SHA and
            a.get('protection_binding_sha256')==PROTECTION_SHA,
            'admission lacks exact metadata scope/protection binding')
    require(a.get('output_dir')==str(out),'output binding')
    require(a.get('source_paths')=={k:v['path'] for k,v in bindings.items()},'source path binding')
    require(a.get('source_sha256')=={k:v.get('sha256') for k,v in bindings.items()},
            'source historical SHA binding')
    require(set(bindings)==set(COLS) and
            all(bool(v.get('sha256')) for k,v in bindings.items() if k not in BANKS) and
            all(v.get('sha256') is None and v.get('footer_sha256') and v.get('marker_sha256')
                for k,v in bindings.items() if k in BANKS) and
            all(type(v.get('device')) is int and type(v.get('inode')) is int
                for v in bindings.values()),
            'historical/current-baseline source identities not distinguished')
    require(a.get('source_stats')=={k:{key:v.get(key) for key in ('bytes','mtime_ns','device','inode')}
                                    for k,v in bindings.items()},'source stat binding')
    require(forecast['read_cap_pass'],'read forecast exceeds cap')
    radius=a.get('inherited_protection_radius_m')
    require(radius is None,'inherited radius unresolved: metadata-only invocation')
    return a


def _unique_uid(table,name):
    uid=table['image_uid']
    require(pc.all(pc.is_valid(uid)).as_py() and
            pc.all(pc.greater(pc.utf8_length(uid),0)).as_py(),f'{name} null/empty UID')
    require(pc.count_distinct(uid).as_py()==len(uid),f'{name} duplicate UID')


class _CappedOutput(io.RawIOBase):
    def __init__(self, file, guard, cap):
        self.file=file;self.guard=guard;self.cap=cap;self.count=0
    def writable(self):return True
    def tell(self):return self.count
    def write(self,blob):
        require(self.count+len(blob)<=self.cap,'output byte cap exceeded during write')
        n=self.file.write(blob)
        require(n==len(blob),'short output write')
        self.count+=n;self.guard.check()
        return n
    def flush(self):return self.file.flush()


def run(admission_path,out=DEFAULT_OUT):
    """Exact-identity metadata scan. Does not open native feature arrays."""
    guard=A.Guard(SimpleNamespace(**CAPS))
    bindings=source_bindings(guard)
    headers,forecast=headers_and_forecast(bindings,guard)
    a=_admission(admission_path,bindings,forecast,out)
    require(shutil.disk_usage(out.parent).free>=40<<30,'free disk below 40 GiB')
    require(not out.exists() or {x.name for x in out.iterdir()}<={'forecast.json'},
            'output directory contains prior run')
    out.mkdir(parents=True,exist_ok=True)
    source_hash={}; tables={}
    for name in ('captures','capture_territory','group_territory','views','original'):
        tables[name],source_hash[name]=_hash_and_project(name,bindings[name],headers[name],guard)
    captures=tables['captures']; territories=tables['capture_territory'];groups=tables['group_territory']
    views=tables['views'];original=tables['original']
    del tables
    for table,key in ((captures,'capture_id'),(territories,'capture_id'),
                      (groups,'group_id'),(original,'global_index')):
        _ordinal(table,key)
    _unique_in_range(views,'global_index',len(original))
    _unique_uid(original,'full canonical original')
    require(len(captures)==len(territories),'capture/territory cardinality mismatch')
    require(_same(captures['capture_id'],territories['capture_id']),'capture/territory identity mismatch')
    require(len(views)<=len(original),'view/original cardinality mismatch')
    cid=views['capture_id']; gid=views['group_id']; gi=views['global_index']
    cap=pc.take(captures,cid); terr=pc.take(territories,cid)
    group=pc.take(groups,gid)
    require(_same(cap['group_id'],gid),'view/capture group conflict')
    require(_same(cap['capture_track'],views['capture_track']),'view/capture track conflict')
    require(_same(cap['source_code'],views['source_code']),'view/capture source conflict')
    require(_same(group['capture_track'],cap['capture_track']),'capture/group track conflict')
    require(_same(cap['capture_e'],views['capture_e']) and
            _same(cap['capture_n'],views['capture_n']),'view/capture coordinate conflict')
    candidate=pc.and_(pc.equal(cap['capture_track'],S.TRACK_CODE['fit']),
                      pc.and_(cap['population'],cap['capture_supported']))
    candidate=pc.and_(candidate,pc.equal(terr['role'],'train'))
    candidate=pc.and_(candidate,pc.and_(group['all_in_train'],
                                        pc.invert(group['unknown_member_coordinate'])))
    candidate_null_count=int(pc.sum(pc.cast(pc.is_null(candidate),pa.int64())).as_py())
    canonical_views=len(views)
    views=pc.filter(views,candidate)
    cap=pc.filter(cap,candidate);terr=pc.filter(terr,candidate)
    group=pc.filter(group,candidate)
    cid=views['capture_id'];gid=views['group_id'];gi=views['global_index']
    orig=pc.take(original,gi)
    del original,captures,territories,groups,candidate
    _unique_uid(orig,'candidate canonical original')
    bank_rows={};coverage={}
    for bank in BANKS:
        b,source_hash[bank]=_hash_and_project(bank,bindings[bank],headers[bank],guard)
        _ordinal(b,'global_index');_unique_uid(b,bank)
        pos=pc.index_in(orig['image_uid'],value_set=b['image_uid'])
        matched=pc.is_valid(pos)
        matched_count=int(pc.sum(pc.cast(matched,pa.int64())).as_py())
        coverage[bank]={'own_manifest_rows':len(b),
                        'candidate_uid_matches':matched_count,
                        'candidate_missing_uid':len(orig)-matched_count}
        safe=pc.fill_null(pos,0)
        selected=pc.take(b,safe)
        require(_same(pc.filter(selected['image_uid'],matched),pc.filter(orig['image_uid'],matched)),
                f'{bank} UID join conflict')
        for col in ('source','crop_version','fov','fov_variant'):
            # Provenance mismatch is a hard ambiguity, including one-sided null.
            require(_same(pc.filter(selected[col],matched),pc.filter(orig[col],matched)),
                    f'{bank} {col} provenance conflict')
        coverage[bank]['candidate_zero_vector']=int(pc.sum(pc.cast(
            pc.fill_null(pc.and_(matched,selected['is_zero_vector']),False),pa.int64())).as_py())
        coverage[bank]['candidate_low_norm']=int(pc.sum(pc.cast(
            pc.fill_null(pc.and_(matched,selected['is_low_norm']),False),pa.int64())).as_py())
        selected=pa.table({col:pc.if_else(matched,selected[col],None)
                           for col in selected.column_names})
        bank_rows[bank]=selected.append_column('uid_present',matched)
        del b,pos,safe,selected
        guard.check()
    eligible=pa.array(np.ones(len(views),dtype=bool))
    radius=a['inherited_protection_radius_m']
    if radius is None:
        protected=pa.array(np.zeros(len(views),dtype=bool))
    else:
        protected=pc.greater_equal(group['min_dist_reserved_m'],radius)
    permitted=pc.and_(eligible,protected)
    common_uid_supported=eligible
    for bank in BANKS:
        valid=pc.and_(bank_rows[bank]['uid_present'],
                      pc.and_(pc.invert(bank_rows[bank]['is_zero_vector']),
                              pc.invert(bank_rows[bank]['is_low_norm'])))
        common_uid_supported=pc.and_(common_uid_supported,pc.fill_null(valid,False))
    common=pc.and_(permitted,common_uid_supported)
    fields={'image_uid':orig['image_uid'],'canonical_global_index':gi,
            'capture_id':cid,'group_id':gid,'source':orig['source'],
            'image_type':orig['image_type'],'crop_version':orig['crop_version'],
            'fov':orig['fov'],'fov_variant':orig['fov_variant'],
            'view_in_capture':views['view_in_capture'],'n_views_capture':views['n_views_capture'],
            'n_usable':views['n_usable'],'usable_bits':views['usable_bits'],
            'capture_e':cap['capture_e'],'capture_n':cap['capture_n'],
            'capture_track':cap['capture_track'],'territory_role':terr['role'],
            'group_all_in_train':group['all_in_train'],
            'group_unknown_member_coordinate':group['unknown_member_coordinate'],
            'group_min_dist_reserved_m':group['min_dist_reserved_m'],
            'sequence_id':cap['sequence_id'],'creator_id':cap['creator_id'],
            'source_code':cap['source_code'],'date_resolution':cap['date_resolution'],
            'year':cap['year'],'season':cap['season'],
            'development_only':cap['development_only'],
            'population':cap['population'],'capture_supported':cap['capture_supported'],
            'coord_basis':cap['coord_basis'],'n_supported_views':cap['n_supported_views'],
            'territory':terr['territory'],'group_territory_mask':group['territory_mask'],
            'candidate_fit_train':eligible,'protection_pass':protected,
            'common_uid_supported':common_uid_supported,'common_eligible':common}
    for bank in BANKS:
        for col,alias in (('global_index','row_index'),('embedding_file','embedding_file'),
                          ('row_index_in_file','row_index_in_file'),
                          ('is_zero_vector','is_zero_vector'),('is_low_norm','is_low_norm'),
                          ('uid_present','uid_present')):
            fields[f'{bank}_{alias}']=bank_rows[bank][col]
    result=pa.table(fields).replace_schema_metadata({
        b'schema':b'step5_native_metadata_identity/1',
        b'admitted_native_target_population':b'false',b'feature_access':b'false',
        b'primary_fold_admission':b'false',b'inherited_protection_radius_m':b'null',
        b'metadata_scope_sha256':SCOPE_SHA.encode(),
        b'protection_binding_sha256':PROTECTION_SHA.encode(),
        b'population_scope':b'fit train territory metadata candidate only; not protected target eligibility'})
    target=out/'membership.parquet.incomplete'
    with target.open('xb') as raw:
        sink=_CappedOutput(raw,guard,CAPS['max_output_bytes']-(1<<20))
        pq.write_table(result,sink,compression='zstd',row_group_size=65536)
        raw.flush();os.fsync(raw.fileno())
    require(target.stat().st_size==sink.count,'membership output byte accounting')
    digest=V.sha256(target,guard)
    for name,b in bindings.items():
        st=Path(b['path']).stat(follow_symlinks=False)
        require(stat.S_ISREG(st.st_mode) and not Path(b['path']).is_symlink() and
                st.st_size==b['bytes'] and st.st_mtime_ns==b['mtime_ns'] and
                st.st_dev==b['device'] and st.st_ino==b['inode'],
                f'{name} source identity drift before completion')
    summary={'schema':'step5_native_metadata_identity/1','status':'identity_only_protection_unresolved',
             'protection_radius_m':None,'admitted_native_target_population':False,
             'feature_access':False,'primary_fold_admission':False,'features_opened':False,
             'metadata_scope_sha256':SCOPE_SHA,'protection_binding_sha256':PROTECTION_SHA,
             'canonical_views':canonical_views,'candidate_fit_train_views':len(views),
             'candidate_null_mask_count':candidate_null_count,
             'candidate_distinct_captures':pc.count_distinct(cid).as_py(),
             'candidate_distinct_groups':pc.count_distinct(gid).as_py(),
             'common_uid_supported_views_before_radius':int(pc.sum(pc.cast(common_uid_supported,pa.int64())).as_py()),
             'common_uid_supported_distinct_captures_before_radius':pc.count_distinct(pc.filter(cid,common_uid_supported)).as_py(),
             'common_uid_supported_distinct_groups_before_radius':pc.count_distinct(pc.filter(gid,common_uid_supported)).as_py(),
             'common_eligible_views':int(pc.sum(pc.cast(common,pa.int64())).as_py()),
             'bank_coverage':coverage,
             'coverage_scope':'fit-track, supported, whole-group train-territory candidate canonical views only; not a full 16.6M cross-bank rowmap',
             'source_sha256':source_hash,
             'source_identity_levels':{name:('historical_sha256' if bindings[name]['sha256']
                                             else 'current_baseline_sha256_plus_historical_marker_footer')
                                       for name in bindings},
             'native_manifest_sha_semantics':'current-byte baseline from this single bounded pass, plus historical alignment marker/footer and stable pre/post stat identity',
             'membership_sha256':digest,'membership_bytes':target.stat().st_size,
             'cost':guard.cost(),'forecast':forecast,
             'target_unit_and_fold_status':'not_computed_in_identity_adapter'}
    payload=(json.dumps(summary,indent=2,sort_keys=True)+'\n').encode()
    forecast_bytes=(out/'forecast.json').stat().st_size if (out/'forecast.json').exists() else 0
    require(target.stat().st_size+len(payload)+forecast_bytes<=CAPS['max_output_bytes'],
            'final output cap including forecast and summary')
    temporary=out/'summary.json.tmp'
    with temporary.open('xb') as raw:
        raw.write(payload);raw.flush();os.fsync(raw.fileno())
    os.replace(target,out/'membership.parquet')
    os.replace(temporary,out/'summary.json')
    return summary


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--forecast',action='store_true')
    ap.add_argument('--run',action='store_true')
    ap.add_argument('--admission',type=Path)
    ap.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=ap.parse_args(argv)
    require(args.forecast != args.run,'choose exactly one of --forecast or --run')
    if args.run:
        require(args.admission is not None,'actual scan requires exact admission file')
        print(json.dumps(run(args.admission,args.out),sort_keys=True))
        return
    binding=source_bindings()
    headers,forecast=headers_and_forecast(binding)
    output={'schema':'step5_native_metadata_forecast/1','protocol':str(PROTOCOL),
            'status':'forecast_only_no_source_rows_or_features',
            'source_bindings':binding,'headers':headers,'forecast':forecast}
    args.out.mkdir(parents=True,exist_ok=True)
    target=args.out/'forecast.json'
    payload=json.dumps(output,indent=2,sort_keys=True).encode()+b'\n'
    require(len(payload)<1<<20,'forecast output too large')
    target.write_bytes(payload)
    print(json.dumps({'forecast_path':str(target),**forecast},sort_keys=True))


if __name__=='__main__':
    main()
