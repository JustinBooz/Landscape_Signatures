"""Pure generated fixture arithmetic, selection and SQLite format oracles."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import repeat_sizing as S
from scripts.landscape_qualification.national import test_repeat_metadata as T


def fixture(ncaps=4):
    f=dict(version=S.FIXTURE_VERSION,scope='generated_only',fixture_id='generated:widths',
           c0_city=[],c0_captures=[],captures=[],rows=[],manifest=[])
    gi=0
    for cid in range(ncaps):
        n=cid+1;base=gi
        c=dict(capture_id=cid,capture_key='google:'+str(cid+100),group_id=cid,source_code=0,sequence_id=None,
               creator_id=(1<<60)+cid,capture_track=cid%4,date_resolution=3,date_basis=0,
               season=4,year=2021,census_captured_at=-1,census_matched=False,n_rows=n)
        f['captures'].append(c)
        for _ in range(n):
            m=dict(global_index=gi,image_uid='generated_uid_'+str(gi),embedding_file='generated.pt',row_index_in_file=gi,
                   sample_key='image'+str(gi),image_type='img',source='google',pano_id=str(cid+100),mapillary_image_id=None,
                   capture_date=None if gi%3==0 else '' if gi%3==1 else 'unparsed generated date')
            r=dict(global_index=gi,capture_id=cid,canonical_row=base,row_role=0 if gi==base else 1,source_code=0,view_slot='image')
            f['manifest'].append(m);f['rows'].append(r)
            if gi==base and cid%2==0:
                f['c0_city'].append({**{k:m[k] for k in S.J.A.IDENTITY_FIELDS},'city':'generated_city','capture_id':cid,'canonical_row':base})
                f['c0_captures'].append({k:c[k] for k in S.R.CAPTURE_SHARED})
            gi+=1
    return f


@pytest.mark.parametrize('value',[1,True,1.5,{},[]])
def test_sequence_text_domain_rejects_matching_wrong_types(value):
    f=fixture()
    f['c0_captures'][0]['sequence_id']=value
    f['captures'][0]['sequence_id']=value
    with pytest.raises(ValueError,match='sequence ID must remain text/null'):
        S.generated_verify(f)


@pytest.mark.parametrize('value',[None,123,True,1.5,{},[]])
def test_city_nonnull_text_domain_precedes_sqlite_affinity(value):
    f=fixture();f['c0_city'][0]['city']=value
    with pytest.raises(ValueError,match='city must remain nonnull text'):
        S.generated_verify(f)


@pytest.mark.parametrize('value',[None,'','001','Grüezi 雪','0'*5000])
def test_sequence_null_empty_exact_utf8_and_long_text_preserved(value):
    f=fixture(1);f['c0_captures'][0]['sequence_id']=value;f['captures'][0]['sequence_id']=value
    r=S.generated_verify(f)
    for table in ('capture_reference','capture_metadata'):
        field=r['objects'][table]['columns']['sequence_id']
        assert field['nulls']==int(value is None)
        assert field['empty_text']==int(value=='')
        assert field['text_utf8_bytes']==(0 if value is None else len(value.encode()))


@pytest.mark.parametrize('n,expected',[(0,1),(127,1),(128,2),((1<<14)-1,2),(1<<14,3),((1<<56)-1,8),(1<<56,9),((1<<64)-1,9)])
def test_varint_boundaries(n,expected):assert S.varint_bytes(n)==expected


@pytest.mark.parametrize('value,expected',[(None,(0,0)),(0,(8,0)),(1,(9,0)),(-128,(1,1)),(127,(1,1)),(128,(2,2)),(-129,(2,2)),
                                         ((1<<23)-1,(3,3)),(1<<23,(4,4)),(1<<31,(5,6)),(1<<47,(6,8)),('',(13,0)),('é雪',(23,5))])
def test_serial_storage_exact(value,expected):assert S.serial(value)==expected


@pytest.mark.parametrize('value',[1<<63,-(1<<63)-1,float('nan'),float('inf'),[],{}])
def test_storage_no_coercion_or_nonfinite(value):
    with pytest.raises(ValueError):S.serial(value)


def test_header_size_varint_fixed_point():
    assert S.record_bytes([None]*126)==127
    assert S.record_bytes([None]*127)==129
    assert S.record_bytes(['x'*57])==59
    assert S.record_bytes(['x'*58])==61


@pytest.mark.parametrize('kind,lengths',[('table',[0,1,100,4061,4062,4092,4581,20000]),('index',[0,1002,1003,4092,4581,20000])])
def test_sqlite_record_payload_and_overflow_against_independent_dbstat(kind,lengths):
    db=sqlite3.connect(':memory:');db.execute('PRAGMA page_size=4096');db.execute('PRAGMA encoding="UTF-8"')
    db.execute('CREATE TABLE t(id INTEGER PRIMARY KEY,text TEXT)')
    rows=[(i,'雪'*(n//3)+'x'*(n%3)) for i,n in enumerate(lengths)]
    db.executemany('INSERT INTO t VALUES (?,?)',rows)
    if kind=='index':db.execute('CREATE INDEX ix ON t(text)')
    name='t' if kind=='table' else 'ix'
    predicted=[S.record_bytes([None if kind=='table' else text,text if kind=='table' else i]) for i,text in rows]
    expected_payload=db.execute('SELECT sum(payload) FROM dbstat WHERE name=?',(name,)).fetchone()[0]
    expected_overflow=db.execute("SELECT count(*) FROM dbstat WHERE name=? AND pagetype='overflow'",(name,)).fetchone()[0]
    assert sum(predicted)==expected_payload
    assert sum(S.local_and_overflow(n,kind)[1] for n in predicted)==expected_overflow
    db.close()


def test_complete_selection_and_no_raw_values_in_aggregate():
    f=fixture(8);r=S.generated_verify(f)
    wanted={x['capture_id'] for x in f['c0_captures']}
    oracle=[x for x in f['rows'] if x['capture_id'] in wanted]
    assert r['complete_selected_capture_exports']==len(oracle)==16
    assert r['selected_city_rows']==r['selected_captures']==4 and r['noncity_exports']==12
    assert r['full_input_counts']['rows']==36
    for name,n in [('city_reference',4),('capture_reference',4),('capture_metadata',4),('capture_exports',16),('manifest_dates',16)]:
        assert r['objects'][name]['rows']==n
    text=json.dumps(r)
    assert all(row['image_uid'] not in text for row in f['manifest'])
    assert 'unparsed generated date' not in text and r['raw_values_persisted_in_report'] is False
    assert not r['storage_fit_certified'] and not r['actual_operation_authorized']


def test_author_frozen_attachment_sqlite_payloads_are_exact(tmp_path):
    root,paths=T.fixture(tmp_path)
    arrays={k:pq.read_table(paths[k]).to_pylist() for k in ('captures','rows','manifest')}
    with sqlite3.connect(paths['c0']) as db:
        db.row_factory=sqlite3.Row
        city=[dict(row) for row in db.execute('SELECT o.*,c.city,r.capture_id,r.canonical_row FROM observations o JOIN candidates c USING(global_index) JOIN native_rows r USING(global_index)')]
        refs=[dict(row) for row in db.execute('SELECT * FROM captures')]
    f=dict(version=S.FIXTURE_VERSION,scope='generated_only',fixture_id='generated:author-oracle',c0_city=city,c0_captures=refs,**arrays)
    predicted=S.generated_verify(f);T.run(root,paths)
    with sqlite3.connect(root/'out/identity.sqlite') as db:
        for name,obj in predicted['objects'].items():
            measured=db.execute('SELECT sum(payload) FROM dbstat WHERE name=?',(name,)).fetchone()[0]
            assert measured==obj['record_payload_bytes'],name
        page_size=db.execute('PRAGMA page_size').fetchone()[0];pages=db.execute('PRAGMA page_count').fetchone()[0]
    assert pages*page_size<=predicted['storage']['main_forecast_bytes']


@pytest.mark.parametrize('fault',['missing_capture','missing_export','missing_noncity_manifest','duplicate_export','duplicate_uid','canonical_view','canonical_role','source','provider','city_identity'])
def test_complete_semantic_failures_not_truncated(fault):
    f=fixture()
    if fault=='missing_capture':f['captures'].pop(2)
    elif fault=='missing_export':f['rows'].pop(4)
    elif fault=='missing_noncity_manifest':f['manifest'].pop(4)
    elif fault=='duplicate_export':f['rows'].append(deepcopy(f['rows'][4]))
    elif fault=='duplicate_uid':f['manifest'][4]['image_uid']=f['manifest'][3]['image_uid']
    elif fault=='canonical_view':f['rows'][4]['view_slot']='elsewhere'
    elif fault=='canonical_role':f['rows'][4]['row_role']=0
    elif fault=='source':f['manifest'][4]['source']='apple'
    elif fault=='provider':f['manifest'][4]['pano_id']='different'
    else:f['c0_city'][0]['sample_key']='changed'
    with pytest.raises(ValueError):S.generated_verify(f)


def test_long_utf8_extreme_and_null_empty_widths_are_retained():
    f=fixture();long='雪'*6000
    f['manifest'][4]['capture_date']=long
    r=S.generated_verify(f);o=r['objects']['manifest_dates']['columns']['capture_date']
    selected={x['global_index'] for x in f['rows'] if x['capture_id'] in {x['capture_id'] for x in f['c0_captures']}}
    raw=[x['capture_date'] for x in f['manifest'] if x['global_index'] in selected]
    assert o['text_utf8_bytes']==sum(len(x.encode()) for x in raw if x is not None)
    assert o['max_text_utf8_bytes']==18000 and o['nulls']==sum(x is None for x in raw)
    assert o['empty_text']==sum(x=='' for x in raw)
    assert r['frozen_engine_compatibility']['over_4k_text_fields']['manifest_dates']['capture_date']==18000
    assert r['complete_identity_closure'] and not r['storage_fit_certified']
    assert long not in json.dumps(r)


def test_monotone_storage_and_full_main_journal_temp_accounting():
    a=S.generated_verify(fixture())
    f=fixture();f['manifest'][4]['capture_date']='x'*90000;b=S.generated_verify(f)
    assert b['storage']['main_forecast_bytes']>a['storage']['main_forecast_bytes']
    s=b['storage']
    assert s['total_simultaneous_forecast_bytes']==2*s['main_forecast_bytes']+S.J.JOURNAL_OVERHEAD+S.J.RECEIPT_RESERVE
    tiny=S.storage_forecast(b['objects'],output_cap=1<<20)
    assert not tiny['forecast_fits'] and not tiny['storage_fit_certified']


def test_generated_scope_and_input_size_are_real_boundaries(tmp_path):
    f=fixture();f['scope']='actual'
    with pytest.raises(ValueError,match='generated'):S.generated_verify(f)
    f=fixture();p=tmp_path/'fixture.json';p.write_text(json.dumps(f))
    assert S.read_generated_fixture(p)['selected_captures']==2
    alias=tmp_path/'alias.json';alias.symlink_to(p)
    with pytest.raises(ValueError,match='regular'):S.read_generated_fixture(alias)


def test_actual_entry_cannot_be_enabled_by_approval_flag():
    with patch.object(S.J.sqlite3,'connect',side_effect=AssertionError('actual DB read')),patch.object(S.J.pq,'ParquetFile',side_effect=AssertionError('actual Parquet read')):
        with pytest.raises(NotImplementedError,match='absent'):S.run_actual(dict(approved=True))


def test_cost_all_five_projected_passes_and_two_total_attempts():
    h1=dict(c0=dict(stat=dict(bytes=100)),sources=dict(rows=dict(projected_compressed_bytes_one_full_pass=30),captures=dict(projected_compressed_bytes_one_full_pass=40)))
    h2=dict(one_attempt_source_full_hash_bytes=1000,manifest_full_projected_compressed_bytes=200)
    cost=S.future_cost(h1,h2)
    assert cost['projected_compressed_bytes']==500
    assert cost['c0_query_read_allowance_bytes']==200
    assert cost['two_attempt_io_bytes']==2*cost['total_charged_io_bytes']
    assert cost['forecast_with_1_30_seconds']==1.30*(cost['total_charged_io_bytes']/(20<<20)+1200)
    assert cost['total_attempts']==2 and not cost['complete_throughput_measured']


def test_memory_gate_requires_complete_widths_and_scales_without_clipping():
    args=dict(captures=157959,city=243517,exports=500000,view_utf8=5000000,
              city_identity_utf8=30000000,capture_key_utf8=5000000)
    a=S.memory_forecast(**args)
    assert a['complete_forecast_fits'] is None and not a['uid_total_measured']
    b=S.memory_forecast(**args,uid_utf8=50000000)
    assert b['uid_total_measured'] and b['with_1_30_forecast_bytes']>a['with_1_30_forecast_bytes']
    c=S.memory_forecast(**args,uid_utf8=2<<30)
    assert not c['complete_forecast_fits']
