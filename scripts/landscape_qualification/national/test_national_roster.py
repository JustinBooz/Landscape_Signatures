"""Generated fixtures only; no native observation values or source archives."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import national_roster as N


def fixture(per_source=4):
    data=dict(kind='generated_fixture',generation='generated:roster-test',manifest=[],rows=[],captures=[],archives=[],members=[],residence=[])
    for si,source in enumerate(N.SOURCES):
        stem=f'archive{si}';path=f'/generated/device_{si%2}/{stem}.tar';content=f'generated-content-{si}'
        data['archives'].append(dict(stem=stem,tar_basename=stem+'.tar',tar_path=path,status='identical',recorded_size=100000,recorded_sha1='generated-old',n_copies_seen=1))
        data['residence'].append(dict(stem=stem,kind='generated_residence_evidence',generation=data['generation'],device_id=f'device{si%2}',device_class='hdd' if si%2 else 'ssd',archive_path=path,current_archive_size=100000,archive_content_id=content))
        for j in range(per_source):
            gi=si*1000+j;uid=f'uid-{gi}';key=f'photo_{gi}';bits=(1<<[8,24,64,0][j%4])-1
            status=1 if bits==0 else 0;cap=gi+10000
            data['manifest'].append(dict(global_index=gi,image_uid=uid,embedding_file=stem+'.pt',row_index_in_file=j,sample_key=key,image_type='img',source=source))
            data['rows'].append(dict(global_index=gi,source_code=si,capture_id=cap,canonical_row=gi,row_role=0,view_slot='image',retained_bits=bits,usable_bits=bits,n_usable=bits.bit_count(),support_status=status))
            data['captures'].append(dict(capture_id=cap,capture_key='generated:'+str(cap),group_id=cap,capture_track=j%4,development_only=False))
            data['members'].append(dict(global_index=gi,image_uid=uid,stem=stem,member=key+'.img.jpg',kind='generated_member_evidence',generation=data['generation'],offset_header=j*1024,offset_data=512+j*1024,size=300,archive_content_id=content))
    return data


def test_exact_generated_selection_all_access_closed_and_denominators():
    f=fixture();r=N.fixture_roster(f,cap=32,startup_cap=8)
    assert r['denominator']==r['selected_count']==32 and r['not_selected_count']==0
    assert len(r['startup_global_indices'])==8
    assert {row['source'] for row in r['selected']}==set(N.SOURCES)
    assert all(not row['raw_image_access_authorized'] and not row['feature_access_authorized'] for row in r['selected'])
    assert {row['model_place_exposure'] for row in r['selected']}=={'unknown_closed'}
    assert sum(c['denominator'] for c in r['coverage'] if c['cell'].startswith('source:'))==32
    assert r['archive_scan_design']['known_full_tar_bytes_once']==800000
    assert r['archive_scan_design']['known_current_archive_identity_hash_bytes']==800000
    assert not r['national_population_qualified']


def test_deterministic_under_reordered_inputs_with_finite_caps():
    f=fixture(40);a=N.fixture_roster(f,cap=48,startup_cap=8,max_archives=3,max_windows=7,rows_per_window=8)
    shuffled=deepcopy(f)
    for key,value in shuffled.items():
        if isinstance(value,list):random.Random(729).shuffle(value)
    assert a==N.fixture_roster(shuffled,cap=48,startup_cap=8,max_archives=3,max_windows=7,rows_per_window=8)
    assert a['selected_count']<=48 and len(a['windows'])<=7
    assert len({row['stem'] for row in a['selected'] if row['physical_window_qualified_on_fixture']})<=3
    assert any(c['denominator'] and not c['selected'] for c in a['coverage'])
    assert a['denominator']==320 and a['not_selected_count']==320-a['selected_count']


def test_unknown_native_support_and_logistics_are_retained_without_path_guessing():
    f=fixture();f['rows'].pop(0);f['members'].pop(0);f['residence'][0]['kind']='unqualified'
    f['archives'][0]['tar_path']='/media/SSD_FAST_NVME/looks_fast.tar'
    r=N.fixture_roster(f,cap=32,startup_cap=8)
    row=next(x for x in r['selected'] if x['global_index']==0)
    assert row['support_status']==row['residence']=='unknown_closed'
    assert row['offset_data'] is None and not row['physical_window_qualified_on_fixture']
    assert row['protections']['capture_track_test']=='unknown_closed'
    assert r['denominator']==32 and r['archive_scan_design']['closed_selected_rows_without_physical_window']>=4


@pytest.mark.parametrize('mutation', ['uid','stem','member'])
def test_member_namespace_is_not_positional(tmp_path,mutation):
    f=fixture();key={'uid':'image_uid','stem':'stem','member':'member'}[mutation];f['members'][0][key]='wrong'
    with pytest.raises(ValueError,match='namespace'):N.fixture_roster(f,cap=32,startup_cap=8)


def test_duplicate_primary_ids_or_uids_rejected():
    f=fixture();f['rows'].append(dict(f['rows'][0]))
    with pytest.raises(ValueError,match='duplicate'):N.prepare_fixture(f)
    f=fixture();f['manifest'][1]['image_uid']=f['manifest'][0]['image_uid']
    with pytest.raises(ValueError,match='duplicate'):N.prepare_fixture(f)


@pytest.mark.parametrize('mutate',[
    lambda f:f['rows'][0].update(n_usable=-1),
    lambda f:f['rows'][0].update(n_usable=None),
    lambda f:f['rows'][0].update(usable_bits=511),
    lambda f:f['rows'][0].update(retained_bits=None),
    lambda f:f['rows'][0].update(support_status=-1),
    lambda f:f['rows'][0].update(support_status=3),
])
def test_unknown_support_does_not_become_admitted(mutate):
    f=fixture();mutate(f);rows,_=N.prepare_fixture(f)
    assert rows[0]['support_status']=='unknown_closed' and not rows[0]['raw_image_access_authorized']


def test_zero_code_missing_patch_and_fully_masked_remain_separate():
    f=fixture();f['rows'][0].update(support_status=3,usable_bits=0,n_usable=0)
    f['rows'][1].update(support_status=2)
    rows,_=N.prepare_fixture(f)
    assert [r['support_status'] for r in rows[:4]]==['all_zero_code','no_patch_data','supported','fully_masked']
    assert rows[1]['n_usable']==24


def test_mask_topology_no_grid_wrap_and_no_full_factorial():
    assert N.mask_topology((1<<7)|(1<<8))=='multiple_components'
    assert N.mask_topology((1<<0)|(1<<8))=='one_component'
    assert N.mask_topology(0)=='empty' and N.mask_topology(None)=='unknown_closed'
    r=N.fixture_roster(fixture(),cap=32,startup_cap=8)
    assert len([x for x in r['coverage'] if x['cell'].startswith('source_support:')])==8*5
    assert len(r['coverage'])<100


@pytest.mark.parametrize('change',[
    dict(offset_data=513),dict(offset_data=-1),dict(size=200000),dict(archive_content_id='changed'),dict(generation='generated:old')])
def test_unverified_physical_window_remains_closed(change):
    f=fixture();f['members'][0].update(change)
    row=N.prepare_fixture(f)[0][0]
    assert not row['physical_window_qualified_on_fixture'] and row['offset_data'] is None


def test_historical_equivalence_is_not_exact_crop_closure():
    f=fixture();f['archives'][0]['status']='equivalent_not_identical'
    row=N.prepare_fixture(f)[0][0]
    assert row['archive_status']=='equivalent_not_identical' and row['crop_generation']=='unqualified_closed'
    assert not row['raw_image_access_authorized']


def test_no_real_roster_entry_and_cap_not_coverage():
    f=fixture();f['kind']='real_metadata'
    with pytest.raises(ValueError,match='not implemented'):N.fixture_roster(f)
    with pytest.raises(ValueError,match='limits'):N.fixture_roster(fixture(),cap=4097)
    r=N.fixture_roster(fixture(),cap=4,startup_cap=2)
    assert not r['engineering_cap_is_scientific_coverage'] and r['selected_count']<=4


def test_foreign_native_rows_counted_and_not_selected():
    f=fixture();f['rows'].append(dict(f['rows'][0],global_index=999999))
    r=N.fixture_roster(f,cap=32,startup_cap=8)
    assert r['extra_records_outside_manifest']['native_rows']==1
    assert all(x['global_index']!=999999 for x in r['selected'])


def test_footer_never_reads_observation_rows(tmp_path,monkeypatch):
    path=tmp_path/'generated.parquet';pq.write_table(pa.table({'global_index':[1,2],'source':['a','b']}),path)
    original=pq.ParquetFile
    class HeadersOnly:
        def __init__(self,*args,**kwargs):self.file=original(*args,**kwargs)
        def __enter__(self):return self
        def __exit__(self,*args):self.file.close()
        @property
        def metadata(self):return self.file.metadata
        @property
        def schema_arrow(self):return self.file.schema_arrow
        def read(self,*args,**kwargs):pytest.fail('observation read')
        def iter_batches(self,*args,**kwargs):pytest.fail('observation read')
    monkeypatch.setattr(pq,'ParquetFile',HeadersOnly)
    monkeypatch.setattr(pq,'read_table',lambda *a,**k:pytest.fail('observation read'))
    report=N.footer(path,['global_index','missing'])
    assert report['rows']==2 and report['missing_columns']==['missing']
    assert not report['body_hash_verified'] and report['projected_compressed_bytes']>0
    assert N.footer(tmp_path/'absent.parquet',['x'])['status']=='absent_closed'


@pytest.mark.parametrize('change',[
    dict(offset_header=0,offset_data=512),
    dict(offset_header=512,offset_data=1024),
])
def test_distinct_members_with_overlapping_padded_extents_rejected(change):
    f=fixture();f['members'][1].update(change)
    with pytest.raises(ValueError,match='overlapping padded TAR'):
        N.prepare_fixture(f)


def test_extension_header_range_is_part_of_extent():
    f=fixture();f['members'][0].update(offset_header=0,offset_data=1536)
    with pytest.raises(ValueError,match='overlapping padded TAR'):
        N.prepare_fixture(f)
    f=fixture(1);f['members'][0].update(offset_header=0,offset_data=1536)
    r=N.prepare_fixture(f)[0][0]
    assert r['physical_member_qualified_on_fixture'] and r['padded_extent_bytes']==2048


def test_duplicate_member_name_requires_separate_alias_policy():
    f=fixture();f['manifest'][1]['sample_key']=f['manifest'][0]['sample_key']
    f['members'][1]['member']=f['members'][0]['member']
    with pytest.raises(ValueError,match='duplicate archive member'):
        N.prepare_fixture(f)
    f=fixture();f['member_alias_policy']='allow_same_offsets'
    with pytest.raises(ValueError,match='alias policy is not implemented'):
        N.prepare_fixture(f)


@pytest.mark.parametrize('change',[
    dict(offset_header=None),dict(offset_header=-512),dict(offset_header=1),dict(offset_header=1024),
])
def test_unknown_header_extent_stays_in_denominator_closed(change):
    f=fixture();f['members'][0].update(change)
    r=N.fixture_roster(f,cap=32,startup_cap=8);row=next(x for x in r['selected'] if x['global_index']==0)
    assert row['physical_size_class']=='unknown_closed'
    assert not row['physical_member_qualified_on_fixture'] and row['extent_start'] is None
    assert r['denominator']==32 and r['selected_count']==32


def test_padding_must_fit_current_archive_size():
    f=fixture(1);f['residence'][0]['current_archive_size']=900
    # Payload ends at812, but header+payload's padded end is1024.
    row=N.prepare_fixture(f)[0][0]
    assert not row['physical_member_qualified_on_fixture'] and row['size'] is None


def test_adjacent_members_can_share_no_bytes_and_tail_data_end_is_exact():
    f=fixture();rows,_=N.prepare_fixture(f)
    assert rows[0]['padded_extent_end']==rows[1]['extent_start']==1024
    r=N.fixture_roster(f,cap=32,startup_cap=8)
    w=next(w for w in r['windows'] if w['stem']=='archive0')
    selected=[x for x in r['selected'] if x['global_index'] in w['global_indices']]
    assert w['last_data_end']==max(x['offset_data']+x['size'] for x in selected)
    assert w['last_padded_end']==4096 and w['physical_span_bytes']==4096


def test_bucket_is_not_span_cap_and_complete_members_are_split():
    f=fixture(2);f['residence'][0]['current_archive_size']=N.WINDOW_BYTES+4096
    f['members'][1].update(offset_header=N.WINDOW_BYTES-1024,offset_data=N.WINDOW_BYTES-512,size=1024)
    r=N.fixture_roster(f,cap=16,startup_cap=8)
    windows=[w for w in r['windows'] if w['stem']=='archive0']
    assert len(windows)==2 and all(w['physical_span_bytes']<=N.WINDOW_BYTES for w in windows)
    assert max(w['last_data_end'] for w in windows)==N.WINDOW_BYTES+512
    row=next(x for x in r['selected'] if x['global_index']==1)
    assert row['size']==1024 and row['padded_extent_end']==N.WINDOW_BYTES+512
    assert r['selection_policy']['offset_bucket_bytes']==r['selection_policy']['max_physical_window_span_bytes']==N.WINDOW_BYTES


def test_oversized_member_preserved_closed_and_fully_costed():
    f=fixture(1);large=N.WINDOW_BYTES+1000
    f['members'][0]['size']=large;f['residence'][0]['current_archive_size']=N.WINDOW_BYTES+4096
    r=N.fixture_roster(f,cap=8,startup_cap=2)
    row=next(x for x in r['selected'] if x['global_index']==0)
    assert row['size']==large and row['physical_member_qualified_on_fixture']
    assert not row['physical_window_qualified_on_fixture'] and row['physical_size_class']=='oversized_member_closed'
    w=next(w for w in r['windows'] if w['global_indices']==[0])
    assert w['kind']=='oversized_member_metadata_only' and w['last_data_end']==512+large
    assert w['span_exceeds_limit'] and w['separate_oversized_admission_required']
    assert r['archive_scan_design']['selected_oversized_members']==1
    assert r['archive_scan_design']['known_full_tar_bytes_once']==7*100000+N.WINDOW_BYTES+4096
    assert r['archive_scan_design']['known_selected_member_payload_bytes']==7*300+large
    cell=next(x for x in r['coverage'] if x['cell']=='physical_size_class:oversized_member_closed')
    assert cell['denominator']==cell['selected']==1 and not r['raw_image_access_authorized']


def test_old_oversized_overlap_counterexample_now_rejects():
    f=fixture();f['members'][0]['size']=N.WINDOW_BYTES+512
    f['residence'][0]['current_archive_size']=N.WINDOW_BYTES+10000
    with pytest.raises(ValueError,match='overlapping padded TAR'):
        N.fixture_roster(f,cap=32,startup_cap=8)


def test_physical_same_archive_alias_stem_cannot_hide_overlaps():
    f=fixture(1)
    f['archives'][1]['tar_path']=f['archives'][0]['tar_path']
    f['residence'][1].update(archive_path=f['archives'][0]['tar_path'],archive_content_id=f['residence'][0]['archive_content_id'],device_id=f['residence'][0]['device_id'],device_class=f['residence'][0]['device_class'])
    f['members'][1]['archive_content_id']=f['residence'][0]['archive_content_id']
    with pytest.raises(ValueError,match='overlapping padded TAR'):
        N.prepare_fixture(f)


def test_oversized_archives_still_count_toward_archive_cap():
    f=fixture(1)
    for member,loc in zip(f['members'],f['residence']):
        member['size']=N.WINDOW_BYTES+512;loc['current_archive_size']=N.WINDOW_BYTES+4096
    r=N.fixture_roster(f,cap=8,startup_cap=2,max_archives=2)
    assert r['selected_count']==2 and r['not_selected_count']==6
    assert len({x['archive_path'] for x in r['selected']})==2
    assert all(w['kind']=='oversized_member_metadata_only' for w in r['windows'])


def test_existing_preflight_receipt_preserved_including_concurrent_destination(tmp_path,monkeypatch):
    monkeypatch.setattr(N,'OUT',tmp_path)
    old=tmp_path/'old';old.mkdir();receipt=old/'preflight.json';receipt.write_bytes(b'original qualified receipt')
    with pytest.raises(FileExistsError):N.write_preflight_once(old,{'status':'new'})
    assert receipt.read_bytes()==b'original qualified receipt' and sorted(x.name for x in old.iterdir())==['preflight.json']
    fresh=tmp_path/'fresh';N.write_preflight_once(fresh,{'status':'generated'})
    assert json.loads((fresh/'preflight.json').read_text())=={'status':'generated'}
    assert sorted(x.name for x in fresh.iterdir())==['preflight.json']
    link=N.os.link
    def concurrent_destination(src,dst,**kwargs):
        fd=N.os.open(dst,N.os.O_WRONLY|N.os.O_CREAT|N.os.O_EXCL,0o600,dir_fd=kwargs['dst_dir_fd'])
        N.os.write(fd,b'concurrent receipt');N.os.close(fd)
        return link(src,dst,**kwargs)
    monkeypatch.setattr(N.os,'link',concurrent_destination)
    raced=tmp_path/'raced'
    with pytest.raises(FileExistsError):N.write_preflight_once(raced,{'status':'must not overwrite'})
    assert (raced/'preflight.json').read_bytes()==b'concurrent receipt'
    assert json.loads((raced/'preflight.pending').read_text())=={'status':'must not overwrite'}

    def replaced_directory(src,dst,**kwargs):
        moving.rename(tmp_path/'moved');moving.mkdir()
        (moving/'preflight.json').write_bytes(b'replacement directory receipt')
        return link(src,dst,**kwargs)
    monkeypatch.setattr(N.os,'link',replaced_directory)
    moving=tmp_path/'moving'
    with pytest.raises(ValueError,match='output directory replaced'):
        N.write_preflight_once(moving,{'status':'original pinned directory'})
    assert (moving/'preflight.json').read_bytes()==b'replacement directory receipt'
    assert json.loads((tmp_path/'moved'/'preflight.json').read_text())=={'status':'original pinned directory'}
