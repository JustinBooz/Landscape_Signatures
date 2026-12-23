"""Generated Parquet fixtures only; never open national observation rows/TARs."""
from copy import deepcopy
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import national_metadata as N


def data(n=24):
    d = dict(manifest=[], rows=[], captures=[], groups=[])
    for i in range(n):
        source = i % 8; status = i % 4
        retained = 0 if status == 1 else 255
        usable = 0 if status in (1, 3) else retained
        d['manifest'].append(dict(global_index=i*2, image_uid=f'generated-uid-{i}', embedding_file=f'shard_{i//8}.pt',
            row_index_in_file=i%8, sample_key=f'key{i}', image_type='img', source=N.R.SOURCES[source]))
        d['rows'].append(dict(global_index=i*2, source_code=source, capture_id=i, canonical_row=i*2, row_role=0,
            view_slot='image', retained_bits=retained, usable_bits=usable, n_usable=usable.bit_count(), support_status=status))
        d['captures'].append(dict(capture_id=i, capture_key=f'generated:{i}', group_id=i//2,
            capture_track=(i//2)%4, identity_stratum=i%4, development_only=False, capture_supported=status==0))
    for g in range((n+1)//2):
        d['groups'].append(dict(group_id=g, group_key=f'g:generated:{g*2}', capture_track=g%4,
            identity_stratum=0, n_captures=2, n_sequences=1))
    return d


def write_fixture(root, d=None, marker=True):
    root.mkdir(exist_ok=True); d = data() if d is None else d
    generation = 'generated:national-metadata-test'; sources = {}
    for name, records in d.items():
        # Keep stable, useful types even for all-null/empty synthetic columns.
        types = {'retained_bits':pa.uint64(), 'usable_bits':pa.uint64()}
        strings = {'image_uid','embedding_file','sample_key','image_type','source','view_slot','capture_key','group_key'}
        bools = {'development_only','capture_supported'}
        fields = sorted(set().union(*(r.keys() for r in records))) if records else [N.KEYS[name]]
        schema = pa.schema([(k, types.get(k, pa.string() if k in strings else pa.bool_() if k in bools else pa.int64())) for k in fields])
        if marker: schema = schema.with_metadata({b'qualification_kind':b'generated_fixture', b'qualification_generation':generation.encode()})
        path = root/(name+'.parquet'); pq.write_table(pa.Table.from_pylist(records, schema=schema), path, row_group_size=7)
        sources[name] = dict(file=path.name, sha256=N.sha(path.read_bytes()))
    p = root/'fixture.json'; p.write_text(json.dumps(dict(kind='generated_fixture', generation=generation, sources=sources)))
    return p


def read(out, stage): return json.loads((out/(stage+'.json')).read_text())


def run(tmp_path, d=None, **kwargs):
    fixture = write_fixture(tmp_path/'input', d); out = tmp_path/'result'
    r = N.run_fixture(fixture, out, **kwargs)
    return r, out, fixture


def test_complete_explicit_key_join_and_closed_denominators(tmp_path):
    r, out, _ = run(tmp_path)
    assert r['status'] == 'complete'
    d = read(out, 'denominator'); s = read(out, 'summary')
    assert d['manifest_rows'] == d['matched_rows'] == d['native_rows'] == s['selected_count'] == 24
    assert sum(c['denominator'] for c in d['coverage']) == 24
    assert len(d['coverage']) == 45 and len(d['selected']) == 24
    assert r['costs']['projected_passes'] == dict(manifest=2,rows=2,captures=1,groups=1)
    for x in s['metadata_proposals']:
        assert not x['raw_image_access_authorized'] and not x['feature_access_authorized']
        assert x['place_exposure'] == 'unknown_closed'
        assert x['protections']['local_extensions'] == 'unknown_closed'
    assert not s['actual_metadata_acquired'] and s['actual_tar_reads'] == 0


def test_deterministic_panel_cap_and_occupied_cell_reporting(tmp_path):
    d = data(400); a = N.select_stream(iter(d['manifest']), iter(d['rows']), 'generated:fixed', 12)
    b = N.select_stream(iter(d['manifest']), iter(d['rows']), 'generated:fixed', 12)
    assert a == b and len(a['selected']) == 12
    assert a['maximum_retained_candidates'] == 57
    assert a['unselected_manifest_rows'] == 388
    assert sum(c['selected'] for c in a['coverage']) == 12
    tight = N.select_stream(iter(d['manifest']), iter(d['rows']), 'generated:fixed', 2)
    assert sum(c['missing_from_panel'] for c in tight['coverage']) > 0


def test_missing_extra_unknown_preserve_complete_denominator(tmp_path):
    d = data(); d['rows'].pop(0)
    d['rows'].insert(0,dict(d['rows'][0], global_index=1))
    d['manifest'][2]['source'] = 'new-provider'
    d['rows'][2]['support_status'] = -1
    _, out, _ = run(tmp_path,d)
    r = read(out,'denominator')
    assert r['missing_native_rows'] == r['extra_native_rows'] == 1
    assert r['manifest_rows'] == r['native_rows'] == 24
    assert sum(c['denominator'] for c in r['native_source_support_denominator']) == 24
    assert sum(v for k,v in r['native_raw_label_denominators'].items() if k.startswith('source_code:')) == 24
    assert sum(c['denominator'] for c in r['coverage']) == 24
    assert r['selected'][0]['support_status'] == 'unknown_closed'
    assert r['selected'][2]['source'] == 'unknown_closed'
    assert r['selected'][2]['support_status'] == 'unknown_closed'


@pytest.mark.parametrize('column,value', [('source_code',-1),('source_code',8),('support_status',None),('support_status',-1),('support_status',4),('n_usable',None),('n_usable',-1),('retained_bits',None),('usable_bits',256)])
def test_invalid_native_domains_stay_unknown(tmp_path,column,value):
    d = data(); d['rows'][0][column] = value
    _, out, _ = run(tmp_path,d)
    r = read(out,'denominator')['selected'][0]
    assert r['source_code' if column=='source_code' else 'support_status'] == 'unknown_closed'
    assert not r['feature_access_authorized']


def test_no_patch_is_not_dense_absence_and_raw_support_counts_survive(tmp_path):
    _, out, _ = run(tmp_path)
    d = read(out,'denominator')
    assert d['raw_label_denominators']['support_code:no_patch_data'] == 6
    assert {x['dense_family_availability'] for x in d['selected']} == {'unknown_closed'}
    assert {x['archive_residence'] for x in d['selected']} == {'unknown_closed'}


@pytest.mark.parametrize('name', ['manifest','rows','captures','groups'])
def test_duplicate_and_unsorted_keys_reject_in_projected_passes(tmp_path,name):
    d = data(); d[name][1][N.KEYS[name]] = d[name][0][N.KEYS[name]]
    with pytest.raises(ValueError,match='explicit'): run(tmp_path,d)


def test_valid_duplicate_export_resolves_unselected_canonical(tmp_path):
    d = data(2)
    d['rows'][1].update(capture_id=0,canonical_row=0,row_role=1,view_slot='image')
    # Select both; canonical appears once in closure, duplicate namespace retained.
    _, out, _ = run(tmp_path,d)
    c = read(out,'canonical'); assert len(c['nodes']) == 1
    assert {l['status'] for l in c['links']} == {'metadata_linked_no_access_grant'}
    assert len(read(out,'captures')['records']) == 1


def test_same_capture_mixed_mapillary_sources_are_not_false_rejected(tmp_path):
    d = data(2); d['manifest'][0]['source']='mapillary_pano';d['rows'][0]['source_code']=1
    d['manifest'][1]['source']='mapillary_expansion';d['rows'][1].update(source_code=7,capture_id=0,canonical_row=0,row_role=1)
    _, out, _ = run(tmp_path,d)
    assert len(read(out,'captures')['records']) == 1


@pytest.mark.parametrize('mutation', ['capture','view','chain','role'])
def test_bad_canonical_identity_rejects(tmp_path,mutation):
    d = data(2); d['rows'][1].update(capture_id=0,canonical_row=0,row_role=1)
    if mutation=='capture':d['rows'][1]['capture_id']=1
    if mutation=='view':d['rows'][1]['view_slot']='different'
    if mutation=='chain':d['rows'][0]['canonical_row']=2
    if mutation=='role':d['rows'][1]['row_role']=0
    with pytest.raises(ValueError,match='canonical|capture|view'):run(tmp_path,d)


def test_missing_canonical_capture_group_explicit_unknown(tmp_path):
    d=data(); d['rows'][0]['canonical_row']=99999; d['captures'].pop(1);d['groups'].pop(1)
    _,out,_=run(tmp_path,d); s=read(out,'summary')['metadata_proposals']
    assert s[0]['identity_closure']==s[1]['identity_closure']==s[2]['identity_closure']=='unknown_closed'
    assert s[1]['protections']['capture_track_test']=='unknown_closed'
    assert read(out,'captures')['missing_ids']==[1]
    assert read(out,'groups')['missing_ids']==[1]


@pytest.mark.parametrize('value', [None,-1,4])
def test_unknown_capture_tracks_do_not_alias_test_or_fit(tmp_path,value):
    d=data(); d['captures'][0]['capture_track']=value
    _,out,_=run(tmp_path,d)
    assert read(out,'summary')['metadata_proposals'][0]['protections']['capture_track_test']=='unknown_closed'


def test_supported_canonical_cannot_belong_to_explicitly_unsupported_capture(tmp_path):
    d=data();d['captures'][0]['capture_supported']=False
    with pytest.raises(ValueError,match='unsupported capture'):run(tmp_path,d)


def test_null_capture_supported_stays_unknown(tmp_path):
    d=data();d['captures'][0]['capture_supported']=None
    _,out,_=run(tmp_path,d)
    assert read(out,'summary')['metadata_proposals'][0]['identity_closure']=='unknown_closed'


def test_capture_group_track_disagreement_rejects(tmp_path):
    d=data();d['groups'][0]['capture_track']=3
    with pytest.raises(ValueError,match='track disagreement'):run(tmp_path,d)


@pytest.mark.parametrize('column', ['source','image_uid'])
def test_source_or_selected_uid_disagreement_rejects(tmp_path,column):
    d=data(); d['manifest'][0][column]='apple' if column=='source' else d['manifest'][1]['image_uid']
    with pytest.raises(ValueError,match='disagreement|duplicate'):run(tmp_path,d)


def test_resumed_safe_stages_equal_uninterrupted_and_only_remaining_passes(tmp_path):
    fixture=write_fixture(tmp_path/'input'); full=tmp_path/'full'; part=tmp_path/'part'
    N.run_fixture(fixture,full,cap=9)
    r=N.run_fixture(fixture,part,cap=9,stop_after='canonical');assert r['status']=='safe_checkpoint'
    r=N.run_fixture(fixture,part,cap=9,resume=True)
    assert r['status']=='complete' and r['costs']['projected_passes']==dict(captures=1,groups=1)
    for stage in N.STAGES: assert read(full,stage)==read(part,stage)
    assert read(part,'attempt_2')['prior_stages']==['denominator','canonical']
    assert r['costs']['hash_bytes']>0


def test_resume_rejects_tampered_checkpoint_content(tmp_path):
    _,out,fixture=run(tmp_path,stop_after='denominator')
    p=out/'denominator.json'; r=json.loads(p.read_text());r['selected'][0]['native']['support_status']=2;p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='integrity'):N.run_fixture(fixture,out,resume=True)


def test_resume_rejects_byte_identical_checkpoint_inode_replacement(tmp_path):
    _,out,fixture=run(tmp_path,stop_after='denominator')
    p=out/'denominator.json';content=p.read_bytes();p.unlink();p.write_bytes(content)
    with pytest.raises(ValueError,match='integrity'):N.run_fixture(fixture,out,resume=True)


def test_changed_fixture_or_configuration_cannot_resume(tmp_path):
    _,out,fixture=run(tmp_path,stop_after='denominator')
    with pytest.raises(ValueError,match='binding changed'):N.run_fixture(fixture,out,resume=True,cap=10)
    p=fixture.parent/'rows.parquet';p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(Exception):N.run_fixture(fixture,out,resume=True)


def test_receipts_are_never_overwritten_and_attempts_are_finite(tmp_path):
    _,out,fixture=run(tmp_path,stop_after='denominator'); original=(out/'generation.json').read_bytes()
    with pytest.raises(FileExistsError):N.run_fixture(fixture,out)
    assert (out/'generation.json').read_bytes()==original
    N.run_fixture(fixture,out,resume=True)
    with pytest.raises(ValueError,match='allowance exhausted'):N.run_fixture(fixture,out,resume=True)


def test_pending_write_prevents_resume_and_is_preserved(tmp_path):
    _,out,fixture=run(tmp_path,stop_after='denominator');p=out/'canonical.json.pending';p.write_bytes(b'incomplete')
    with pytest.raises(ValueError,match='pending'):N.run_fixture(fixture,out,resume=True)
    assert p.read_bytes()==b'incomplete'


def test_directory_flock_prevents_second_owner(tmp_path):
    out=tmp_path/'out';a=N.Output(out)
    try:
        with pytest.raises(BlockingIOError):N.Output(out,resume=True)
    finally:a.close()


def test_output_replacement_fails_without_writing_into_new_directory(tmp_path):
    out=tmp_path/'out';a=N.Output(out);out.rename(tmp_path/'old');out.mkdir()
    try:
        with pytest.raises(ValueError,match='drift'):a.write('generation.json',{})
        assert list(out.iterdir())==[]
    finally:a.close()


def test_existing_receipt_and_concurrent_destination_are_preserved(tmp_path,monkeypatch):
    out=tmp_path/'out';a=N.Output(out)
    try:
        a.write('generation.json',{'original':True});old=(out/'generation.json').read_bytes()
        with pytest.raises(FileExistsError):a.write('generation.json',{})
        assert (out/'generation.json').read_bytes()==old
    finally:a.close()


@pytest.mark.parametrize('change',['unmarked','wrong_generation','real_kind','outside_path','symlink'])
def test_real_or_unbound_metadata_is_closed_before_row_access(tmp_path,change):
    fixture=write_fixture(tmp_path/'input',marker=change!='unmarked');m=json.loads(fixture.read_text())
    if change=='wrong_generation':m['generation']='generated:different'
    if change=='real_kind':m['kind']='national_metadata'
    if change=='outside_path':m['sources']['manifest']['file']='../outside.parquet'
    if change=='symlink':
        p=fixture.parent/'manifest.parquet';p.rename(fixture.parent/'old');p.symlink_to('old')
    fixture.write_text(json.dumps(m))
    with pytest.raises(ValueError):N.run_fixture(fixture,tmp_path/'out')


def test_input_replacement_during_pass_is_detected(tmp_path):
    fixture=write_fixture(tmp_path/'input');out=tmp_path/'out';out.mkdir();budget=N.Budget(out);binding=N.fixture_preflight(fixture,budget)
    gen=N.rows(binding,'manifest',budget);next(gen);p=fixture.parent/'manifest.parquet';p.rename(fixture.parent/'old');p.write_bytes((fixture.parent/'old').read_bytes())
    with pytest.raises(ValueError,match='changed'):list(gen)


def test_failure_telemetry_retains_original_error(tmp_path,monkeypatch):
    fixture=write_fixture(tmp_path/'input');out=tmp_path/'out';original=N.compute
    def fail(stage,*args):
        if stage=='canonical':raise RuntimeError('original simulated failure')
        return original(stage,*args)
    monkeypatch.setattr(N,'compute',fail)
    with pytest.raises(RuntimeError,match='original simulated'):N.run_fixture(fixture,out)
    r=read(out,'attempt_1_end')
    assert r['status']=='failed_closed' and r['completed_stages']==['denominator']
    assert r['costs']['cpu_seconds']>=0 and r['costs']['hash_bytes']>0


def test_failure_reporting_error_does_not_mask_original(tmp_path,monkeypatch):
    fixture=write_fixture(tmp_path/'input');out=tmp_path/'out';original=N.Output.write
    def write(self,name,*args,**kwargs):
        if name.endswith('_end.json'):raise OSError('report failure')
        return original(self,name,*args,**kwargs)
    monkeypatch.setattr(N.Output,'write',write)
    monkeypatch.setattr(N,'compute',lambda *a: (_ for _ in ()).throw(RuntimeError('original stage error')))
    with pytest.raises(RuntimeError,match='original stage error'):N.run_fixture(fixture,out)


@pytest.mark.parametrize('cap',[0,4097,-1])
def test_invalid_engineering_cap(tmp_path,cap):
    with pytest.raises(ValueError,match='cap'):N.run_fixture(tmp_path/'not_read',tmp_path/'out',cap=cap)


def test_budget_caps_checked_before_processing(tmp_path,monkeypatch):
    fixture=write_fixture(tmp_path/'input');monkeypatch.setitem(N.LIMITS,'wall_seconds',-1)
    with pytest.raises(ValueError,match='wall'):N.run_fixture(fixture,tmp_path/'out')


def test_role_output_allowance_is_finite(tmp_path):
    a=N.Output(tmp_path/'out')
    try:
        with pytest.raises(ValueError,match='role allowance'):a.write('generation.json',{'long':'x'*200},limit=100)
        assert list(a.path.iterdir())==[]
    finally:a.close()


def test_generated_fixture_small_cap_streams_complete_population():
    d=data(20000);r=N.select_stream(iter(d['manifest']),iter(d['rows']),'generated:large',3)
    assert r['manifest_rows']==20000 and len(r['selected'])==3
    assert r['maximum_retained_candidates']==48
    assert sum(c['denominator'] for c in r['coverage'])==20000


def test_missing_optional_native_fields_remain_unknown(tmp_path):
    d=data()
    for row in d['rows']:
        row.pop('support_status'); row.pop('n_usable')
    _,out,_=run(tmp_path,d)
    assert {r['support_status'] for r in read(out,'denominator')['selected']}=={'unknown_closed'}
    assert 'support_status' in read(out,'generation')['binding']['sources']['rows']['missing_columns']


def test_footer_decode_memory_bound_is_checked_before_row_access(tmp_path,monkeypatch):
    fixture=write_fixture(tmp_path/'input');monkeypatch.setitem(N.LIMITS,'fixture_projected_row_group_bytes',1)
    with pytest.raises(ValueError,match='decode-memory'):N.run_fixture(fixture,tmp_path/'out')
    r=read(tmp_path/'out','preflight_failure')
    assert r['costs']['projected_passes']=={} and r['status']=='failed_before_attempt_closed'


def test_fixed_4096_proposal_and_closure_caps_with_larger_denominator(tmp_path):
    _,out,_=run(tmp_path,data(5000))
    d=read(out,'denominator');s=read(out,'summary')
    assert d['manifest_rows']==5000 and len(d['selected'])==s['selected_count']==4096
    assert len(read(out,'canonical')['nodes'])<=4096
    assert len(read(out,'captures')['records'])<=4096
    assert len(read(out,'groups')['records'])<=4096
    assert sum(p.stat().st_size for p in out.iterdir())<N.LIMITS['output_bytes']


def test_noncontiguous_uncommitted_checkpoint_stops_resume(tmp_path):
    _,out,fixture=run(tmp_path,stop_after='denominator')
    (out/'groups.json').write_text('{}')
    with pytest.raises(ValueError,match='noncontiguous'):N.run_fixture(fixture,out,resume=True)


def test_native_and_manifest_integer_keys_must_not_be_negative(tmp_path):
    d=data();d['manifest'][0]['global_index']=-1
    with pytest.raises(ValueError,match='explicit manifest key'):run(tmp_path,d)
