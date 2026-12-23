"""Generated-only R2 selection/width arithmetic and source-bound sizing design.

No actual metadata adapter exists here. Actual approval is deliberately unusable.
The materializing generated verifier is not a national streaming implementation.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import sqlite3
import stat
import sys

from scripts.landscape_qualification.national import repeat_metadata as R
J = R.J
VERSION = 'repeat_sizing_design_generated_v2'
FIXTURE_VERSION = 'generated_repeat_sizing_v1'
ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/R2_provenance')
HEADERS = {'attachment_source_preflight_v1/preflight.json':'a4d1f4b29225cbe3b08119a9f132b3285a5da908df249692fd2b4ad59515e275',
           'attachment_source_preflight_v2/preflight.json':'77c819a0e3a7e92ebdac2ae55fc117323e02e691c71df6746e77aa13ae93010a'}
FROZEN = {'repeat_metadata.py':'6159475f9e5731dd076c22e6cb73f126f38dbf5c8b44bf01c27ea900bb962c14',
          'identity_join.py':'534f844f6543c93eb705b4ad84efca15a98ff371a51513b2a69563f98a962c5e',
          'identity_audit.py':'54a56ce80077bfccb472c9e75138efe5c30d5c82ed0bc6979f885749867cc47b'}
TABLES = dict(city_reference=[*J.A.IDENTITY_FIELDS,'city','capture_id','canonical_row'],
              capture_reference=R.CAPTURE_SHARED, capture_metadata=R.CAPTURE_COLUMNS,
              capture_exports=R.ROW_COLUMNS, manifest_dates=R.MANIFEST_COLUMNS)
PRIMARY = dict(city_reference='global_index',capture_reference='capture_id',capture_metadata='capture_id',
               capture_exports='global_index',manifest_dates='global_index')
INDEXES = {'city_reference':('sqlite_autoindex_city_reference_1','image_uid'),
           'capture_exports':('capture_exports_capture','capture_id'),
           'manifest_dates':('manifest_date_uid','image_uid')}
LIMITS = dict(fixture_bytes=16<<20, fixture_rows_per_source=10000, page_size=4096,
              proposed_wall_seconds=2400, proposed_cpu_seconds=1800, proposed_total_attempts=2,
              proposed_total_wall_seconds=4800, own_rss_stop_bytes=4<<30, host_headroom_bytes=24<<30,
              entry_available_bytes=28<<30, disk_floor_bytes=40<<30, sizing_output_bytes=16<<20,
              decoder_batch_rows=4096, numeric_threads=1)
CLOSED = dict(actual_adapter_built=False,actual_operation_authorized=False,actual_rows_read=False,
              feature_access_authorized=False,raw_image_access_authorized=False,
              independent_visits_qualified=False,gate_B_complete=False,storage_fit_certified=False)


def require(ok,message):
    if not ok:raise ValueError(message+'; actual metadata and features remain closed')


def varint_bytes(value):
    require(type(value) is int and 0<=value<(1<<64),'varint outside uint64')
    return 9 if value >= 1<<56 else max(1,(value.bit_length()+6)//7)


def serial(value):
    """SQLite schema-format-4 serial code and payload bytes; UTF-8 TEXT only.

    No arbitrary string ceiling. Integer/boolean encoding is exact. REAL uses
    eight bytes conservatively (SQLite can optimize integral REAL values).
    """
    if value is None:return 0,0
    if type(value) is bool:value=int(value)
    if type(value) is int:
        require(-(1<<63)<=value<(1<<63),'SQLite signed integer overflow')
        if value in (0,1):return 8+value,0
        for code,n in ((1,1),(2,2),(3,3),(4,4),(5,6),(6,8)):
            if -(1<<(8*n-1))<=value<(1<<(8*n-1)):return code,n
    if type(value) is float:
        require(math.isfinite(value),'nonfinite numeric value')
        return 7,8
    if isinstance(value,str):
        n=len(value.encode('utf-8'));return 13+2*n,n
    raise ValueError('unsupported SQLite value; no coercion permitted')


def record_bytes(values):
    fields=[serial(v) for v in values]
    serial_header=sum(varint_bytes(code) for code,_ in fields)
    header=serial_header+1
    while serial_header+varint_bytes(header)!=header:header=serial_header+varint_bytes(header)
    return header+sum(n for _,n in fields)


def local_and_overflow(payload,kind,page_size=4096):
    require(type(payload) is int and payload>=0,'invalid payload length')
    require(kind in ('table','index') and page_size==4096,'only bound 4096-byte no-reserve pages supported')
    u=page_size;m=((u-12)*32)//255-23
    x=u-35 if kind=='table' else ((u-12)*64)//255-23
    if payload<=x:return payload,0
    k=m+(payload-m)%(u-4);local=k if k<=x else m
    return local,(payload-local+u-5)//(u-4)


class Widths:
    """Exact scalar totals/maxima; never retain text examples or identifiers."""
    def __init__(self,columns,primary=None,kind='table'):
        self.columns=list(columns);self.primary=primary;self.kind=kind;self.n=0
        self.payload=0;self.max_payload=0;self.local_cells=0;self.overflow_pages=0
        self.fields={c:dict(nulls=0,empty_text=0,text_rows=0,text_utf8_bytes=0,max_text_utf8_bytes=0,storage_body_bytes=0) for c in columns}
    def add(self,row,rowid):
        require(type(rowid) is int and 0<=rowid<(1<<63),'invalid native integer rowid')
        vals=[]
        for c in self.columns:
            v=row[c];_,body=serial(v);field=self.fields[c]
            field['nulls']+=v is None;field['storage_body_bytes']+=body
            if isinstance(v,str):
                n=len(v.encode('utf-8'));field['text_rows']+=1;field['empty_text']+=n==0
                field['text_utf8_bytes']+=n;field['max_text_utf8_bytes']=max(field['max_text_utf8_bytes'],n)
            vals.append(None if c==self.primary and self.kind=='table' else v)
        p=record_bytes(vals);local,overflow=local_and_overflow(p,self.kind)
        # Include cell pointer, payload varint, overflow pointer when present.
        # Index envelope allows an interior child pointer on every entry.
        cell=2+varint_bytes(p)+local+(4 if overflow else 0)
        cell+=varint_bytes(rowid) if self.kind=='table' else 4
        self.n+=1;self.payload+=p;self.max_payload=max(self.max_payload,p)
        self.local_cells+=cell;self.overflow_pages+=overflow
    def result(self):
        return dict(rows=self.n,record_payload_bytes=self.payload,max_record_payload_bytes=self.max_payload,
                    local_cell_envelope_bytes=self.local_cells,overflow_pages=self.overflow_pages,
                    columns=self.fields,kind=self.kind)


def storage_forecast(objects,output_cap=J.OUTPUT_CAP):
    """Conservative monitored forecast, explicitly not a B-tree packing theorem.

    Half usable-page local occupancy, one extra internal page per estimated
    packed page, exact record-derived overflow pages, fixed schema/stage reserve,
    then 1.30 growth margin. No downcasting, clipping, precision reduction or
    assumption that the existing 2M/4KiB stop levels prove fit.
    """
    page=LIMITS['page_size'];local_pages=overflow=0
    for o in objects.values():
        packed=(o['local_cell_envelope_bytes']*2+(page-16)-1)//(page-16)
        local_pages+=2*max(1,packed) # explicit additional tree-growth allowance
        overflow+=o['overflow_pages']
    fixed=1<<20
    base=(local_pages+overflow)*page+fixed
    main=((base*130+99)//100+page-1)//page*page
    main_cap=max(page,(output_cap-J.RECEIPT_RESERVE-J.JOURNAL_OVERHEAD)//2//page*page)
    journal=main+J.JOURNAL_OVERHEAD
    total=main+journal+J.RECEIPT_RESERVE
    return dict(record_payload_bytes=sum(o['record_payload_bytes'] for o in objects.values()),
                estimated_local_tree_pages=local_pages,exact_record_derived_overflow_pages=overflow,
                schema_and_four_stage_allowance_bytes=fixed,main_before_1_30_bytes=base,main_forecast_bytes=main,
                allowed_main_bytes=main_cap,rollback_journal_forecast_bytes=journal,
                journal_overhead_monitored_allowance_bytes=J.JOURNAL_OVERHEAD,
                simultaneous_receipt_temp_reserve_bytes=J.RECEIPT_RESERVE,total_simultaneous_forecast_bytes=total,
                output_cap_bytes=output_cap,forecast_fits=main<=main_cap and total<=output_cap,
                residual_main_bytes=main_cap-main,
                packing_assumptions='50% local occupancy plus one additional internal/tree-growth page per estimated packed page; 1.30 margin. Forecast only, not proof of arbitrary insertion fragmentation or failed-generation freelists.',
                journal_assumptions='32MiB monitored segmentation/header allowance, not a theorem for arbitrary journal segmentation.',
                storage_fit_certified=False)


def semantic_row(table,row):
    """R2 v2 identity rules with sizing ceilings removed; widths are measured.

    Keep the frozen attachment untouched. >4096-byte strings are measured and
    reported incompatible with that engine; they are never silently truncated.
    """
    J.validate_row(table,row)
    if 'sequence_id' in row:
        require(row['sequence_id'] is None or type(row['sequence_id']) is str,
                'sequence ID must remain text/null without SQLite affinity coercion')
    if table == 'city_reference':
        require(type(row['city']) is str, 'city must remain nonnull text without SQLite affinity coercion')
    if 'capture_date' in row:require(row['capture_date'] is None or isinstance(row['capture_date'],str),'raw date not text/null')
    if 'image_type' in row:
        for key in J.A.IDENTITY_FIELDS:
            if key in ('global_index','row_index_in_file'):continue
            v=row[key];require(isinstance(v,str) and bool(v.strip()) and '\0' not in v,'invalid manifest identity '+key)
        require(row['source'] in J.A.SOURCE_NAMES and row['image_type'] in ('img','img1','img2'),'unknown native namespace')
        require(Path(row['sample_key']).name==row['sample_key'] and row['sample_key'] not in ('.','..') and '\\' not in row['sample_key'],'invalid member key')
        member=dict(row)
        if row['source']=='mapillary_sequence' and row['sample_key'].startswith('fill_'):member['sample_key']='unified_'+row['sample_key'][5:]
        J.A.source_groups(member)
        if row['source']=='mapillary_sequence':require(J.A.SEQUENCE.fullmatch(member['sample_key']) is not None and row['image_type'] in ('img1','img2'),'invalid sequence member')
        if row['source'] in ('mapillary_expansion','commons','flickr'):require(row['image_type']=='img','invalid single image member')
        for k in ('pano_id','mapillary_image_id'):
            if k in row:require(row[k] is None or isinstance(row[k],str),'provider ID must remain text/null')
    if table=='capture_metadata':
        for k in ('creator_id','year','census_captured_at','season','n_rows'):require(type(row[k]) is int,'invalid acquisition integer')
        require(row['creator_id']>=-1 and row['year']>=-1 and 0<=row['season']<=4 and row['n_rows']>=1,'invalid acquisition sentinel/count')
        require(type(row['census_matched']) is bool,'invalid census flag')


def generated_verify(fixture):
    """Materializing oracle for generated fixtures, NOT an actual streaming worker."""
    required={'version','scope','fixture_id','c0_city','c0_captures','captures','rows','manifest'}
    require(set(fixture)==required and fixture['version']==FIXTURE_VERSION and fixture['scope']=='generated_only' and
            isinstance(fixture['fixture_id'],str) and fixture['fixture_id'].startswith('generated:'),'explicit generated fixture required')
    require(len(json.dumps(fixture,allow_nan=False).encode())<=LIMITS['fixture_bytes'],'generated fixture byte bound')
    def keyed(name,key):
        rows=fixture[name];require(isinstance(rows,list) and len(rows)<=LIMITS['fixture_rows_per_source'],'generated fixture row bound')
        result={}
        for row in rows:
            value=row[key];require(type(value) is int and 0<=value<(1<<63) and value not in result,'duplicate/invalid explicit '+name+' key')
            result[value]=row
        return result
    cities=keyed('c0_city','global_index');refs=keyed('c0_captures','capture_id')
    captures=keyed('captures','capture_id');native=keyed('rows','global_index');manifest=keyed('manifest','global_index')
    require(cities and refs,'empty generated C0 selection')
    selected={cid:captures[cid] for cid in refs if cid in captures}
    require(set(selected)==set(refs),'selected capture metadata missing')
    for cid,c in selected.items():
        semantic_row('capture_reference',refs[cid]);semantic_row('capture_metadata',c)
        require(all(c[k]==refs[cid][k] and type(c[k]) is type(refs[cid][k]) for k in R.CAPTURE_SHARED),'capture identity differs from C0')
    exports={gi:r for gi,r in native.items() if r['capture_id'] in refs}
    counts=Counter(r['capture_id'] for r in exports.values())
    require(all(counts[cid]==c['n_rows'] for cid,c in selected.items()),'complete selected capture export count mismatch')
    for gi,r in exports.items():
        semantic_row('capture_exports',r);b=exports.get(r['canonical_row'])
        require(b is not None and b['row_role']==0 and b['canonical_row']==b['global_index'] and b['capture_id']==r['capture_id'] and
                b['view_slot']==r['view_slot'] and (r['row_role']!=0 or r['canonical_row']==gi),'canonical role/view/capture closure differs')
        require(gi in manifest,'selected export has no manifest row')
    dates={gi:manifest[gi] for gi in exports};uids=set()
    for gi,m in dates.items():
        semantic_row('manifest_dates',m)
        require(m['image_uid'] not in uids,'duplicate selected image UID');uids.add(m['image_uid'])
        require(J.A.SOURCE_NAMES[exports[gi]['source_code']]==m['source'],'native/manifest source disagreement')
        require(J.capture_key(m)==selected[exports[gi]['capture_id']]['capture_key'],'normalized provider capture disagreement')
    for gi,c in cities.items():
        semantic_row('city_reference',c)
        require(gi in dates and gi in exports and c['capture_id'] in refs,'city identity closure missing')
        require(all(c[k]==dates[gi][k] for k in J.A.IDENTITY_FIELDS) and all(c[k]==exports[gi][k] for k in ('capture_id','canonical_row')),'city/native/manifest identity disagreement')
    tables=dict(city_reference=cities.values(),capture_reference=refs.values(),capture_metadata=selected.values(),
                capture_exports=exports.values(),manifest_dates=dates.values())
    objects={}
    for name,rows in tables.items():
        accumulator=Widths(TABLES[name],PRIMARY[name]);index=Widths(['value','rowid'],kind='index') if name in INDEXES else None
        for row in rows:
            pk=row[PRIMARY[name]];accumulator.add(row,pk)
            if index:index.add(dict(value=row[INDEXES[name][1]],rowid=pk),pk)
        objects[name]=accumulator.result()
        if index:objects[INDEXES[name][0]]=index.result()
    wide={name:{k:v['max_text_utf8_bytes'] for k,v in o['columns'].items() if v['max_text_utf8_bytes']>4096}
          for name,o in objects.items() if o['kind']=='table'}
    wide={k:v for k,v in wide.items() if v}
    return dict(version=VERSION,scope='generated_only',selected_city_rows=len(cities),selected_captures=len(refs),
                complete_selected_capture_exports=len(exports),noncity_exports=len(set(exports)-set(cities)),
                full_input_counts={k:len(fixture[k]) for k in ('captures','rows','manifest')},
                missing_selected_capture_exports=0,missing_selected_manifest_rows=0,complete_identity_closure=True,
                objects=objects,storage=storage_forecast(objects),
                frozen_engine_compatibility=dict(over_2m_exports=len(exports)>R.MAX_EXPORT_ROWS,over_4k_text_fields=wide,
                  action='Any exceeded engine stop requires separate reviewed successor; never clip or omit the selected export.'),
                raw_values_persisted_in_report=False,**CLOSED)


def read_generated_fixture(path):
    """Only explicit bounded generated JSON. No Parquet/SQLite body reader."""
    path=Path(path);before=J.A.stamp(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink==1 and before['bytes']<=LIMITS['fixture_bytes'],'fixture not bounded regular file')
    value=json.loads(path.read_text());require(J.A.stamp(path)==before,'fixture changed')
    return generated_verify(value)


def future_cost(header1,header2):
    source=header2['one_attempt_source_full_hash_bytes']
    c0=header1['c0']['stat']['bytes']
    sources=header1['sources']
    projected=2*header2['manifest_full_projected_compressed_bytes']+2*sources['rows']['projected_compressed_bytes_one_full_pass']+sources['captures']['projected_compressed_bytes_one_full_pass']
    allowance=64<<20;query=2*c0;io=source+projected+query+allowance+2*LIMITS['sizing_output_bytes']
    seconds=1.30*(io/(20<<20)+1200)
    return dict(full_source_hash_bytes=source,c0_query_read_allowance_bytes=query,
                projected_passes=dict(captures=1,rows=2,manifest=2),projected_compressed_bytes=projected,
                small_receipt_header_source_code_io_allowance_bytes=allowance,
                output_write_and_readback_allowance_bytes=2*LIMITS['sizing_output_bytes'],total_charged_io_bytes=io,
                assumed_io_bytes_per_second=20<<20,assumed_cpu_stream_seconds=1200,forecast_with_1_30_seconds=seconds,
                within_proposed_2400_seconds=seconds<=LIMITS['proposed_wall_seconds'],total_attempts=2,
                two_attempt_io_bytes=2*io,two_attempt_wall_seconds=4800,
                complete_throughput_measured=False,
                excludes='Later full SQLite attachment execution, not this sizing pass; it requires its own admitted complete estimate.')


def memory_forecast(captures,city,exports,view_utf8,city_identity_utf8,capture_key_utf8,uid_utf8=None):
    """Proposed packed-key/slab allocation forecast, not a Python heap theorem.

    Phase one counts row/view bytes; the first manifest pass supplies UID bytes.
    Exact UID uniqueness replay cannot be admitted from a missing UID total.
    """
    numbers=[captures,city,exports,view_utf8,city_identity_utf8,capture_key_utf8]
    require(all(type(x) is int and x>=0 for x in numbers),'invalid sizing totals')
    require(uid_utf8 is None or type(uid_utf8) is int and uid_utf8>=0,'invalid UID byte total')
    known=(1<<30)+512*(captures+city)+256*exports+4*(view_utf8+city_identity_utf8+capture_key_utf8+(uid_utf8 or 0))
    forecast=(known*130+99)//100
    return dict(runtime_decoder_sqlite_allowance_bytes=1<<30,capture_city_key_allowance_bytes=512*(captures+city),
                export_key_sort_allowance_bytes=256*exports,all_string_slabs_and_copy_allowance_bytes=4*(view_utf8+city_identity_utf8+capture_key_utf8+(uid_utf8 or 0)),
                with_1_30_forecast_bytes=forecast,uid_total_measured=uid_utf8 is not None,
                complete_forecast_fits=None if uid_utf8 is None else forecast<=LIMITS['own_rss_stop_bytes'],
                caveat='Explicit implementation allowance, not measured heap or decoder peak. Require packed allocation plan and runtime watchdog review; never infer fit from cardinality alone.')


def source_design_preflight(output_parent):
    """Small authority/source reads and exact file/mount stats; no actual bodies."""
    def bind(path,expected=None):
        path=Path(path);before=J.A.stamp(path)
        require(before['bytes']<=2<<20 and stat.S_ISREG(path.lstat().st_mode) and path.stat().st_nlink==1,'source receipt not bounded regular file')
        data=path.read_bytes();require(J.A.stamp(path)==before,'source changed')
        digest=hashlib.sha256(data).hexdigest();require(expected is None or digest==expected,'reviewed source/header hash changed')
        return dict(stat=before,sha256=digest)
    bindings={str(ROOT/p):bind(ROOT/p,h) for p,h in HEADERS.items()}
    h1=json.loads((ROOT/'attachment_source_preflight_v1/preflight.json').read_text());h2=json.loads((ROOT/'attachment_source_preflight_v2/preflight.json').read_text())
    for name,h in FROZEN.items():bindings[str(Path(__file__).with_name(name))]=bind(Path(__file__).with_name(name),h)
    bindings[str(Path(__file__))]=bind(__file__)
    for b in h1['bindings']:
        if b['path'].endswith(('/identity.py','/schema.py','full_city_v3_result_review.json')):
            bindings[b['path']]=bind(b['path'],b['sha256'])
            if b['path'].endswith('full_city_v3_result_review.json'):
                review=json.loads(Path(b['path']).read_text())
                require(review['status']=='bounded_metadata_checks_passed' and review['database_sha256']==h1['c0']['review_time_sha256'] and
                        all(h1['c0']['stat'][k]==v for k,v in review['database_after'].items()),'reviewed C0 snapshot identity differs')
    current={}
    for name,v in {**h1['sources'],'c0':h1['c0']}.items():
        require(J.A.stamp(v['path'])==v['stat'],'actual source stat drift; fresh header review required')
        require(not Path(v['path']).is_symlink() and Path(v['path']).stat().st_nlink==1,'actual source is aliased')
        current[name]=dict(stat=v['stat'],expected_sha256=v.get('expected_sha256_from_C0',v.get('review_time_sha256')),
                           parent_mount=J.mount_identity(Path(v['path']).parent),fresh_body_hash=False)
    require(all(J.A.stamp(p)==v['stat'] for p,v in bindings.items()),'source/receipt drift during preflight')
    return dict(version=VERSION,scope='source_design_only',built=['generated complete-selection/width verifier','SQLite record/overflow arithmetic and conservative forecast','small-receipt/stat design preflight'],
                designed_not_built=['actual sealed-source streaming sizing worker','durable pre-hash two-attempt claims','packed-key admission and exact UID replay','actual output publication/watchdog'],
                bindings=bindings,actual_sources=current,known_city_rows=h1['c0']['city_observations'],known_selected_captures=h1['c0']['selected_captures'],
                exact_actual_export_count=None,actual_selected_widths=None,runtime=dict(python=sys.version,sqlite=sqlite3.sqlite_version),
                output_parent_mount=J.mount_identity(output_parent),limits=LIMITS,cost=future_cost(h1,h2),
                permission='Header/source design only; approved=true cannot activate an absent worker',**CLOSED)


def disabled_admission(preflight):
    return dict(version=VERSION,approved=False,reviewer='',phase='design_only_no_actual_entry_point',
                source_design_digest=hashlib.sha256(json.dumps(preflight,sort_keys=True).encode()).hexdigest(),
                maximum_total_attempts=2,limits=LIMITS,**CLOSED)


def run_actual(*args,**kwargs):
    raise NotImplementedError('Actual sizing worker absent. This package cannot authorize or read actual metadata, even with approved=true.')
