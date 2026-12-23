"""Synthetic qualification for the full-city metadata instrument; no real joins."""
import json
from pathlib import Path
import sqlite3

import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import identity_audit as A
from scripts.landscape_qualification.national import identity_join as J
from scripts.landscape_qualification.national.test_identity_audit import fixture_tree, hashed, parquet, write_json, biel_row


def replace_rows(path, fn):
    rows = pq.read_table(path).to_pylist()
    fn(rows)
    parquet(path, rows)


def refresh(paths, monkeypatch):
    native, biel, city, release = (paths[k] for k in ("native","biel","city","release"))
    ins = write_json(native/"inputs.json",dict(manifest=dict(path=str(native/"manifest.parquet"),sha256=hashed(native/"manifest.parquet"))))
    rp=native/"rows.parquet"
    write_json(native/"receipts/inventory.done.json",dict(inputs=hashed(ins),products={str(rp):dict(sha256=hashed(rp))}))
    partition=write_json(native/"receipts/partitions.done.json",dict(split_sha256="synthetic",products={str(native/name):dict(sha256=hashed(native/name)) for name in ("captures_partition.parquet","groups_partition.parquet","views.parquet")}))
    write_json(release/"receipts/territories.done.json",dict(binding=dict(contract=dict(territories=dict(value=dict(n=5,roles=["validation","challenge","train","train","train"])))),split_sha256="synthetic",upstream=dict(partitions=hashed(partition)),products={str(native/"territories"/name):dict(sha256=hashed(native/"territories"/name)) for name in ("capture_territory.parquet","group_territory.parquet")}))
    bm=write_json(biel/"manifest.json",dict(files={"metadata/partition.parquet":dict(sha256=hashed(biel/"metadata/partition.parquet"))}))
    monkeypatch.setattr(A,"BIEL_MANIFEST_SHA",hashed(bm))


def fixture(tmp_path, monkeypatch):
    paths=fixture_tree(tmp_path,monkeypatch)
    native,release,biel=paths["native"],paths["release"],paths["biel"]
    replace_rows(native/"manifest.parquet",lambda rows:[r.update(pano_id=f'g{r["global_index"]}',mapillary_image_id=None) for r in rows])
    replace_rows(native/"rows.parquet",lambda rows:[r.update(view_slot="0_180.img1",row_e=r["global_index"]*100.,row_n=100.) for r in rows])
    replace_rows(native/"captures_partition.parquet",lambda rows:[r.update(source_code=0,coord_version="fixture_v1",raw_e=r["capture_e"],raw_n=r["capture_n"],census_e=None,census_n=None,coord_discrepancy_m=None) for r in rows])
    replace_rows(native/"groups_partition.parquet",lambda rows:[r.update(block5_x=0,block5_y=0,block10_x=0,block10_y=0,block20_x=0,block20_y=0) for r in rows])
    replace_rows(biel/"metadata/partition.parquet",lambda rows:[r.update(camera_e=1000.,camera_n=100.) for r in rows])
    parquet(native/"territories/capture_territory.parquet",[dict(capture_id=100,territory=0,role="train"),dict(capture_id=200,territory=1,role="challenge")])
    parquet(native/"territories/group_territory.parquet",[dict(group_id=g,territory_mask=1,all_in_train=g==1000,unknown_member_coordinate=False,min_dist_reserved_m=100.,n_territories=1,capture_track=t) for g,t in [(1000,0),(2000,3)]])
    final=write_json(release/"production/final.json",{"synthetic_claims":True})
    write_json(release/"receipts/production_fit.done.json",dict(extra=dict(claims_freeze_sha256=hashed(final)),products={str(final):dict(sha256=hashed(final))}))
    write_json(release/"test_read/capture_track_test.json",dict(block="capture_track_test",stage="final_test",claims_freeze_sha256=hashed(final)))
    with sqlite3.connect(paths["catalog"]) as db:
        db.execute("CREATE TABLE shards(stem TEXT PRIMARY KEY,sidecar_sha TEXT,receipt_sha TEXT,row_count INTEGER)")
        for text, in db.execute("SELECT payload FROM images"):
            p=json.loads(text);db.execute("INSERT INTO shards VALUES (?,?,?,1)",(Path(p["embedding_file"]).stem,p["source_sidecar_sha256"],p["source_receipt_sha256"]))
    refresh(paths,monkeypatch)
    return paths


def audit(path):
    path.mkdir(parents=True,exist_ok=True)
    a=J.JoinAudit(path,batch_rows=2);a.guard=lambda:None
    return a


def read_db(out, query):
    with sqlite3.connect(out/"identity.sqlite") as db:
        db.row_factory=sqlite3.Row
        return [dict(r) for r in db.execute(query)]


def test_end_to_end_purpose_memberships_and_resume(tmp_path,monkeypatch):
    paths=fixture(tmp_path/"sources",monkeypatch);out=tmp_path/"out"
    result=J.run(audit(out),**paths)
    assert result["counts"]["observations"]==2
    assert not result["empirical_contract_qualified"]
    rows=read_db(out,"SELECT * FROM protected_memberships")
    assert len(rows)==10 and all(r["feature_access_authorized"]==0 for r in rows)
    assert next(r for r in rows if r["global_index"]==20 and r["purpose"]=="geographic_challenge")["membership"]=="test_challenge_closed"
    assert {r["membership"] for r in rows if r["purpose"] in ("source_transfer","language","local_extensions")}=={"unknown_closed"}
    assert next(r for r in rows if r["purpose"]=="capture_track_test")["prior_access"]=="recorded_same_claims_freeze"
    before=read_db(out,"SELECT * FROM stages")
    again=J.run(audit(out),**paths)
    assert again["counts"]==result["counts"] and read_db(out,"SELECT * FROM stages")==before


@pytest.mark.parametrize("mutation",["count","extra_shard","uid","compact_row"])
def test_complete_catalogue_rejects_mismatch(tmp_path,monkeypatch,mutation):
    paths=fixture(tmp_path/"sources",monkeypatch)
    with sqlite3.connect(paths["catalog"]) as db:
        if mutation=="count":db.execute("UPDATE shards SET row_count=2 WHERE stem='shard10'")
        if mutation=="extra_shard":db.execute("INSERT INTO shards VALUES ('missing','a','b',1)")
        if mutation in ("uid","compact_row"):
            p=json.loads(db.execute("SELECT payload FROM images WHERE global_index=10").fetchone()[0])
            if mutation=="uid":
                p["image_uid"]="wrong";db.execute("UPDATE images SET image_uid='wrong',payload=? WHERE global_index=10",(json.dumps(p),))
            else:
                p["array_row"]=9;db.execute("UPDATE images SET array_row=9,payload=? WHERE global_index=10",(json.dumps(p),))
    with pytest.raises(ValueError,match="closed"):
        J.run(audit(tmp_path/"out"),**paths)


def add_external_canonical(paths,monkeypatch,wrong_capture=False):
    native=paths["native"]
    def change(rows):
        rows[0].update(row_role=1,canonical_row=5)
        other=dict(rows[0]);other.update(global_index=5,row_role=0,canonical_row=5)
        if wrong_capture:other["capture_id"]=200
        rows.append(other)
    replace_rows(native/"rows.parquet",change)
    def manifest(rows):
        other=dict(rows[0]);other.update(global_index=5,image_uid="externalcanonical",embedding_file="outside.pt",row_index_in_file=99);rows.append(other)
    replace_rows(native/"manifest.parquet",manifest)
    replace_rows(native/"views.parquet",lambda rows:rows[0].update(global_index=5))
    refresh(paths,monkeypatch)


def test_duplicate_canonical_outside_city_is_resolved(tmp_path,monkeypatch):
    paths=fixture(tmp_path/"sources",monkeypatch);add_external_canonical(paths,monkeypatch)
    out=tmp_path/"out";result=J.run(audit(out),**paths)
    assert result["counts"]["observations"]==2 and result["counts"]["native_rows"]==3
    assert read_db(out,"SELECT image_uid FROM manifest WHERE global_index=5")==[{"image_uid":"externalcanonical"}]


def test_duplicate_wrong_capture_fails(tmp_path,monkeypatch):
    paths=fixture(tmp_path/"sources",monkeypatch);add_external_canonical(paths,monkeypatch,True)
    with pytest.raises(ValueError,match="canonical reference"):
        J.run(audit(tmp_path/"out"),**paths)


def test_coordinates_splits_component_union_and_unknowns_preserved(tmp_path,monkeypatch):
    paths=fixture(tmp_path/"sources",monkeypatch)
    replace_rows(paths["native"]/"captures_partition.parquet",lambda rows:rows[0].update(capture_e=4500.,coord_basis=1,census_e=4500.,census_n=100.,coord_discrepancy_m=3500.))
    br=pq.read_table(paths["biel"]/"metadata/partition.parquet").to_pylist()
    br[0]["split"]="val"
    for i in (1,2):
        row=biel_row(i);row.update(camera_e=4500.,camera_n=100.,block="9:0",capture_component=br[0]["capture_component"],split="excluded" if i==1 else "train",split_exclusion_reason="exact_pixel_duplicate" if i==1 else "")
        br.append(row)
    unknown=biel_row(3);unknown.update(camera_e=None,camera_n=None,block="missing",split="excluded",capture_component=None,split_exclusion_reason="missing_camera_coordinates")
    br.append(unknown);parquet(paths["biel"]/"metadata/partition.parquet",br)
    refresh(paths,monkeypatch);out=tmp_path/"out";J.run(audit(out),**paths)
    got=read_db(out,"SELECT split,split_exclusion_reason,n FROM identity_exposures WHERE global_index=10 ORDER BY split")
    assert got==[{"split":"excluded","split_exclusion_reason":"exact_pixel_duplicate","n":1},{"split":"train","split_exclusion_reason":"","n":1},{"split":"val","split_exclusion_reason":"","n":1}]
    assert read_db(out,"SELECT coordinate_status FROM match_keys WHERE global_index=10")[0]["coordinate_status"]=="different_500m_blocks_closed"
    assert read_db(out,"SELECT unit_kind FROM biel_units WHERE unit_id LIKE 'unresolved%'")==[{"unit_kind":"unknown_component_closed"}]
    assert read_db(out,"SELECT count(*) n FROM biel_links WHERE global_index=20")[0]["n"]==0
    assert {r["coordinate_basis"] for r in read_db(out,"SELECT coordinate_basis FROM geographic_exposures WHERE global_index=10")}=={"native_manifest","authoritative_capture","capture_raw","capture_census"}


def test_missing_enum_code_never_aliases_test(tmp_path,monkeypatch):
    paths=fixture(tmp_path/"sources",monkeypatch)
    replace_rows(paths["native"]/"captures_partition.parquet",lambda rows:rows[0].update(capture_track=-1))
    refresh(paths,monkeypatch)
    with pytest.raises(ValueError,match="unknown_closed"):
        J.run(audit(tmp_path/"out"),**paths)


def test_stage_interrupt_rolls_back_and_resume_drift_fails(tmp_path,monkeypatch):
    a=audit(tmp_path/"transaction");l=J.Ledger(a)
    def interrupted():
        l.sql("CREATE TABLE partial(x)");l.sql("INSERT INTO partial VALUES (1)");raise RuntimeError("interrupt")
    with pytest.raises(RuntimeError):l.phase("x",{"input":"one"},interrupted)
    assert not l.sql("SELECT name FROM sqlite_master WHERE name='partial'").fetchone()
    l.phase("x",{"input":"one"},lambda:l.sql("CREATE TABLE partial(x)"))
    with pytest.raises(ValueError,match="checkpoint"):l.phase("x",{"input":"two"},lambda:None)
    l.db.close()
    paths=fixture(tmp_path/"sources",monkeypatch);out=tmp_path/"out";J.run(audit(out),**paths)
    replace_rows(paths["native"]/"captures_partition.parquet",lambda rows:rows[0].update(capture_e=4000.))
    refresh(paths,monkeypatch)
    with pytest.raises(ValueError,match="checkpoint"):
        J.run(audit(out),**paths)


def test_snapshot_rejects_wal_and_appearing_marker(tmp_path):
    path=tmp_path/"source.sqlite"
    with sqlite3.connect(path) as db:db.execute("CREATE TABLE meta(key,value)");db.execute("PRAGMA journal_mode=WAL")
    a=audit(tmp_path/"out")
    with pytest.raises(ValueError,match="DELETE"):
        with J.catalogue_snapshot(a,path):pass
    marker=tmp_path/"absent";a.absence(marker);marker.write_text("new")
    with pytest.raises(ValueError,match="appeared"):a.close_bindings()


def test_policy_literals_match_original_definitions():
    J.validate_policy_constants()
    assert J.block(None,100.) is None and J.block(-0.1,500.)=="-1:1"


def test_output_cap_and_host_headroom_guards(tmp_path,monkeypatch):
    a=J.JoinAudit(tmp_path,output_cap=1)
    (tmp_path/"too_large").write_text("12")
    with pytest.raises(RuntimeError,match="output"):
        a.guard()
    original=Path.read_text
    def read(path,*args,**kwargs):
        return "MemAvailable: 1024 kB\n" if str(path)=="/proc/meminfo" else original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"read_text",read)
    with pytest.raises(RuntimeError,match="24 GiB"):
        a.guard()


def test_admission_binds_metadata_only_source_and_limits(tmp_path,monkeypatch):
    paths=fixture(tmp_path/"sources",monkeypatch)
    preout=tmp_path/"preflight";preout.mkdir()
    pre=J.preflight(preout,**paths)
    approval=dict(approved=True,version=J.VERSION,scope="metadata_only_all_features_closed",instrument_sha256=hashed(J.__file__),limits=J.limits(),reviewer="synthetic-reviewer",preflight_path=str(preout/"preflight.json"),preflight_sha256=hashed(preout/"preflight.json"))
    J.verify_admission(audit(tmp_path/"out"),approval)
    wrong=dict(approval,scope="features_allowed")
    with pytest.raises(ValueError,match="wrong scope"):J.verify_admission(audit(tmp_path/"bad"),wrong)
    replace_rows(paths["native"]/"captures_partition.parquet",lambda rows:rows[0].update(capture_track=2))
    with pytest.raises(ValueError,match="source changed"):J.verify_admission(audit(tmp_path/"changed"),approval)


def test_swapped_sidecars_with_coherent_receipts_rejected(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch);city=paths['city']
    a,b=[city/'store'/f'shard{gi}.sidecar.parquet' for gi in (10,20)]
    x,y=pq.read_table(a).to_pylist(),pq.read_table(b).to_pylist()
    parquet(a,y);parquet(b,x)
    with sqlite3.connect(paths['catalog']) as db:
        for stem in ('shard10','shard20'):
            side=city/'store'/(stem+'.sidecar.parquet');receipt=city/'store'/(stem+'.receipt.json')
            write_json(receipt,dict(schema='scene_graph_v2_20260928',complete=True,sidecar_sha256=hashed(side),rows=1))
            db.execute('UPDATE shards SET sidecar_sha=?,receipt_sha=? WHERE stem=?',(hashed(side),hashed(receipt),stem))
            gi,text=db.execute('SELECT global_index,payload FROM images WHERE embedding_file=?',(stem+'.pt',)).fetchone()
            payload=json.loads(text);payload.update(source_sidecar_sha256=hashed(side),source_receipt_sha256=hashed(receipt))
            db.execute('UPDATE images SET payload=? WHERE global_index=?',(json.dumps(payload),gi))
    with pytest.raises(ValueError,match='physical shard'):
        J.run(audit(tmp_path/'out'),**paths)


@pytest.mark.parametrize('mutation',[
    'UPDATE captures SET capture_track=0 WHERE capture_id=200',
    'DELETE FROM captures WHERE capture_id=200',
    'DROP VIEW protected_memberships',
    "CREATE TABLE unowned(value TEXT)",
    'DROP INDEX biel_local_row',
])
def test_resume_checks_saved_content_and_schema(tmp_path,monkeypatch,mutation):
    paths=fixture(tmp_path/'sources',monkeypatch);out=tmp_path/'out'
    J.run(audit(out),**paths)
    with sqlite3.connect(out/'identity.sqlite') as db:db.execute(mutation)
    with pytest.raises(ValueError,match='checkpoint'):
        J.run(audit(out),**paths)


@pytest.mark.parametrize('case',[
    'view_null_capture_reference','null_capture_support_loses_geographic_reservation',
    'negative_support_count_accepted','missing_view_and_null_support_count',
    'null_territory_role_loses_reservation',
])
def test_review_invalid_metadata_regressions(tmp_path,monkeypatch,case):
    paths=fixture(tmp_path/'sources',monkeypatch);native=paths['native']
    if case=='view_null_capture_reference':
        replace_rows(native/'views.parquet',lambda rows:rows[1].update(capture_id=None))
    elif case=='null_capture_support_loses_geographic_reservation':
        replace_rows(native/'captures_partition.parquet',lambda rows:rows[1].update(capture_supported=None))
    elif case=='negative_support_count_accepted':
        for file in ('rows.parquet','views.parquet'):
            replace_rows(native/file,lambda rows:rows[1].update(n_usable=-1))
    elif case=='missing_view_and_null_support_count':
        replace_rows(native/'rows.parquet',lambda rows:rows[1].update(n_usable=None))
        replace_rows(native/'views.parquet',lambda rows:rows.pop(1))
    else:
        replace_rows(native/'territories/capture_territory.parquet',lambda rows:rows[1].update(role=None))
    refresh(paths,monkeypatch)
    with pytest.raises(ValueError,match='unknown_closed'):
        J.run(audit(tmp_path/'out'),**paths)


@pytest.mark.parametrize('table,changes',[
    ('rows.parquet',dict(capture_id=None)),
    ('rows.parquet',dict(canonical_row=None)),
    ('rows.parquet',dict(usable_bits=None)),
    ('rows.parquet',dict(n_usable=7)),
    ('rows.parquet',dict(retained_bits=127)),
    ('rows.parquet',dict(support_status=3)),
    ('captures_partition.parquet',dict(group_id=None)),
    ('captures_partition.parquet',dict(development_only=None)),
    ('groups_partition.parquet',dict(n_captures=-1)),
    ('territories/group_territory.parquet',dict(unknown_member_coordinate=None)),
    ('territories/group_territory.parquet',dict(n_territories=2)),
    ('territories/capture_territory.parquet',dict(territory=None)),
])
def test_required_metadata_domains_and_masks(tmp_path,monkeypatch,table,changes):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/table,lambda rows:rows[1].update(changes));refresh(paths,monkeypatch)
    with pytest.raises(ValueError,match='unknown_closed'):
        J.run(audit(tmp_path/'out'),**paths)


def test_local_row_collision_is_not_native_identity(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['biel']/'metadata/partition.parquet',lambda rows:rows[0].update(
        global_index=20,student_row_id=20,native_global_index=-1,pixel_sha256='unrelated',
        source_capture_group='unrelated',source_view_group='unrelated',recorded_sequence_group=None))
    refresh(paths,monkeypatch);out=tmp_path/'out';J.run(audit(out),**paths)
    assert read_db(out,'SELECT * FROM biel_links WHERE global_index=20')==[]


def test_territory_role_not_number_and_full_group_metadata_preserved(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/'territories/capture_territory.parquet',lambda rows:rows[1].update(territory=4))
    replace_rows(paths['native']/'territories/group_territory.parquet',lambda rows:rows[1].update(territory_mask=17,n_territories=2))
    replace_rows(paths['native']/'groups_partition.parquet',lambda rows:rows[1].update(n_captures=8))
    refresh(paths,monkeypatch);out=tmp_path/'out';J.run(audit(out),**paths)
    row=read_db(out,'SELECT * FROM geographic_reservations WHERE global_index=20')[0]
    assert row['reservation']=='test_challenge_closed' and row['territory_mask']==17
    assert read_db(out,'SELECT n_captures FROM groups_native WHERE group_id=2000')==[{'n_captures':8}]


def test_unknown_territory_and_infinite_distance_remain_closed(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/'territories/capture_territory.parquet',lambda rows:rows[1].update(territory=-1,role='unknown'))
    replace_rows(paths['native']/'territories/group_territory.parquet',lambda rows:rows[1].update(territory_mask=0,n_territories=0,unknown_member_coordinate=True,min_dist_reserved_m=float('inf')))
    refresh(paths,monkeypatch);out=tmp_path/'out';J.run(audit(out),**paths)
    assert read_db(out,'SELECT reservation FROM geographic_reservations WHERE global_index=20')==[{'reservation':'unknown_closed'}]
    J.run(audit(out),**paths)


@pytest.mark.parametrize('field', ['device','mount_id'])
def test_changed_output_mount_never_writes_failure(tmp_path,monkeypatch,field):
    out=tmp_path/'out';out.mkdir();a=J.JoinAudit(out)
    changed=dict(a.output_identity);changed[field]=str(changed[field])+'-changed'
    monkeypatch.setattr(J,'mount_identity',lambda path:changed)
    with pytest.raises(RuntimeError,match='mount'):a.guard()
    with pytest.raises(RuntimeError,match='mount'):a.write_json('forbidden.json',{})
    assert a.record_failure(ValueError('test')) is False
    assert not list(out.iterdir())


def test_replaced_output_directory_not_used_for_failure(tmp_path):
    out=tmp_path/'out';out.mkdir();a=J.JoinAudit(out)
    out.rename(tmp_path/'old');out.mkdir()
    assert a.record_failure(ValueError('test')) is False
    assert not list(out.iterdir()) and not list((tmp_path/'old').iterdir())


def test_external_output_mount_required_before_mkdir(tmp_path,monkeypatch):
    volume=tmp_path/'unmounted';volume.mkdir()
    monkeypatch.setattr(J,'OUTPUT_VOLUME',volume)
    monkeypatch.setattr(J,'OUTPUT_ROOT',volume/'owned')
    with pytest.raises(ValueError,match='external output mount absent'):
        J.prepare_output(volume/'owned'/'new')
    assert not (volume/'owned').exists()


def test_helper_code_is_bound_before_admission(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    helper=tmp_path/'extra_helper.py';helper.write_text('VALUE=1\n')
    monkeypatch.setattr(J,'HELPER_FILES',(*J.HELPER_FILES,helper))
    out=tmp_path/'preflight';J.preflight(out,**paths)
    pre=json.loads((out/'preflight.json').read_text())
    assert str(Path(A.__file__)) in pre['reviewed_code_paths']
    approval=dict(approved=True,version=J.VERSION,scope='metadata_only_all_features_closed',
        instrument_sha256=hashed(J.__file__),limits=J.limits(),reviewer='synthetic',
        preflight_path=str(out/'preflight.json'),preflight_sha256=hashed(out/'preflight.json'))
    J.verify_admission(audit(tmp_path/'ok'),approval)
    helper.write_text('VALUE=2\n')
    with pytest.raises(ValueError,match='hash differs'):
        J.verify_admission(audit(tmp_path/'drift'),approval)
    del pre['policy_bindings'][str(helper)]
    write_json(out/'preflight.json',pre);approval['preflight_sha256']=hashed(out/'preflight.json')
    with pytest.raises(ValueError,match='missing imported helper'):
        J.verify_admission(audit(tmp_path/'missing'),approval)


def test_supported_canonical_view_cannot_lose_capture_protection(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/'captures_partition.parquet',lambda rows:rows[1].update(capture_supported=False))
    refresh(paths,monkeypatch)
    with pytest.raises(ValueError,match='supported canonical view has unsupported capture'):
        J.run(audit(tmp_path/'out'),**paths)


def test_supported_capture_may_have_unsupported_city_view(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/'rows.parquet',lambda rows:rows[1].update(n_usable=0,usable_bits=0,support_status=3))
    replace_rows(paths['native']/'views.parquet',lambda rows:rows.pop(1))
    refresh(paths,monkeypatch);out=tmp_path/'out';J.run(audit(out),**paths)
    assert read_db(out,'SELECT reservation FROM geographic_reservations WHERE global_index=20')==[{'reservation':'test_challenge_closed'}]


def test_checkpoint_integrity_work_does_not_scale_per_sidecar(tmp_path):
    a=audit(tmp_path/'out');l=J.Ledger(a)
    l.phase('data',{'source':'same'},lambda:l.sql('CREATE TABLE evidence(id INTEGER PRIMARY KEY,value TEXT)'))
    passes=a.integrity_costs['table_passes']
    for i in range(100):l.phase(f'sidecar:{i}',{'source':str(i)},lambda:None)
    assert a.integrity_costs['table_passes']==passes==1
    l.verify_integrity();assert a.integrity_costs['table_passes']==2
    l.db.close()


def test_mixed_mapillary_sources_share_native_capture_key(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch);add_external_canonical(paths,monkeypatch)
    native,city=paths['native'],paths['city']
    replace_rows(native/'rows.parquet',lambda rows:[r.update(source_code=1 if r['global_index']==5 else 2) for r in rows if r['global_index'] in (5,10)])
    replace_rows(native/'manifest.parquet',lambda rows:[r.update(source='mapillary_pano' if r['global_index']==5 else 'mapillary_pano_ch') for r in rows if r['global_index'] in (5,10)])
    replace_rows(native/'captures_partition.parquet',lambda rows:rows[0].update(source_code=1,capture_key='mapillary:g10'))
    replace_rows(city/'candidates.parquet',lambda rows:rows[0].update(source='mapillary_pano_ch'))
    selection=json.loads((city/'selection_receipt.json').read_text())
    selection['candidates_sha256']=hashed(city/'candidates.parquet');selection['cities']['biel']['sources']={'mapillary_pano_ch':1}
    write_json(city/'selection_receipt.json',selection)
    side=city/'store/shard10.sidecar.parquet';receipt=city/'store/shard10.receipt.json'
    replace_rows(side,lambda rows:rows[0].update(source='mapillary_pano_ch'))
    write_json(receipt,dict(schema='scene_graph_v2_20260928',complete=True,sidecar_sha256=hashed(side),rows=1))
    with sqlite3.connect(paths['catalog']) as db:
        text=db.execute('SELECT payload FROM images WHERE global_index=10').fetchone()[0]
        payload=json.loads(text);payload.update(source='mapillary_pano_ch',source_sidecar_sha256=hashed(side),source_receipt_sha256=hashed(receipt))
        db.execute('UPDATE images SET source=?,payload=? WHERE global_index=10',('mapillary_pano_ch',json.dumps(payload)))
        db.execute('UPDATE shards SET sidecar_sha=?,receipt_sha=? WHERE stem=?',(hashed(side),hashed(receipt),'shard10'))
    refresh(paths,monkeypatch);out=tmp_path/'out';J.run(audit(out),**paths)
    assert read_db(out,'SELECT source_code FROM native_rows WHERE global_index=10')==[{'source_code':2}]
    assert read_db(out,'SELECT source_code,capture_key FROM captures WHERE capture_id=100')==[{'source_code':1,'capture_key':'mapillary:g10'}]


@pytest.mark.parametrize('text,expected', [('00018446744073709551615','18446744073709551615'),('18446744073709551616','18446744073709551616'),('0000','0000'),(' 001',' 001'),('','row:4'),(None,'row:4'),('raw_parent','raw_parent')])
def test_native_capture_key_exact_id_normalization(text,expected):
    row=dict(source='google',global_index=4,pano_id=text,mapillary_image_id=None)
    assert J.capture_key(row)=='google:'+expected


def test_native_capture_key_mismatch_rejected(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/'captures_partition.parquet',lambda rows:rows[1].update(capture_key='google:wrong'))
    refresh(paths,monkeypatch)
    with pytest.raises(ValueError,match='normalized capture key'):
        J.run(audit(tmp_path/'out'),**paths)


def test_no_patch_status_precedence_does_not_invent_supported_view(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch)
    replace_rows(paths['native']/'rows.parquet',lambda rows:rows[1].update(support_status=2))
    replace_rows(paths['native']/'views.parquet',lambda rows:rows.pop(1))
    refresh(paths,monkeypatch);out=tmp_path/'out';J.run(audit(out),**paths)
    assert read_db(out,'SELECT support_status,n_usable FROM native_rows WHERE global_index=20')==[{'support_status':2,'n_usable':8}]
    assert read_db(out,'SELECT * FROM views_native WHERE global_index=20')==[]


def test_directory_lock_survives_replaceable_lock_name(tmp_path):
    out=tmp_path/'out';a=audit(out);b=audit(out)
    with a.ownership():
        (out/'join.lock').write_text('untrusted replacement')
        (out/'join.lock').unlink()
        (out/'join.lock').write_text('another inode')
        with pytest.raises(BlockingIOError):
            with b.ownership(): pass
    with b.ownership(): pass


@pytest.mark.parametrize('replacement',['regular','symlink','missing','directory','hardlink'])
def test_database_replacement_denies_sql_receipts_and_failure(tmp_path,replacement):
    import os
    out=tmp_path/'out';a=audit(out);l=J.Ledger(a)
    l.phase('one',{},lambda:l.sql('CREATE TABLE payload(x)'))
    path=out/'identity.sqlite';path.rename(out/'original.sqlite')
    target=tmp_path/'target';target.write_bytes(b'preserve replacement')
    if replacement=='regular':path.write_bytes(target.read_bytes())
    elif replacement=='symlink':path.symlink_to(target)
    elif replacement=='directory':path.mkdir()
    elif replacement=='hardlink':os.link(out/'original.sqlite',path);os.link(path,out/'extra_link')
    original=(out/'original.sqlite').read_bytes()
    with pytest.raises(RuntimeError,match='database'):
        l.sql('CREATE TABLE forbidden(x)')
    assert a.record_failure(ValueError('original error')) is False
    assert not (out/'failure.json').exists()
    assert (out/'original.sqlite').read_bytes()==original
    assert target.read_bytes()==b'preserve replacement'
    l.close()


@pytest.mark.parametrize('kind',['fifo','symlink','directory','hardlink'])
def test_initial_database_must_be_singly_linked_regular_file(tmp_path,kind):
    import os
    out=tmp_path/'out';a=audit(out)
    target=tmp_path/'original';target.write_bytes(b'unchanged')
    p=out/'identity.sqlite'
    if kind=='fifo':os.mkfifo(p)
    elif kind=='symlink':p.symlink_to(target)
    elif kind=='directory':p.mkdir()
    else:os.link(target,p)
    st=p.lstat()
    write_json(out/'generation.json',dict(version=J.VERSION,instrument_sha256=hashed(J.__file__),database_identity=[st.st_dev,st.st_ino]))
    with pytest.raises((RuntimeError,OSError)):
        J.Ledger(a)
    assert target.read_bytes()==b'unchanged'
    assert a.owner_depth==0


def test_previous_generation_never_opened_or_reused(tmp_path):
    out=tmp_path/'out';a=audit(out)
    with sqlite3.connect(out/'identity.sqlite') as db:db.execute('CREATE TABLE original(x)')
    before=(out/'identity.sqlite').read_bytes()
    with pytest.raises(ValueError,match='fresh v3'):
        J.Ledger(a)
    assert (out/'identity.sqlite').read_bytes()==before
    assert not (out/'generation.json').exists()
    write_json(out/'generation.json',dict(version='qualification_identity_join_v2',instrument_sha256=hashed(J.__file__)))
    with pytest.raises(ValueError,match='generation/instrument'):
        J.Ledger(a)
    assert (out/'identity.sqlite').read_bytes()==before


def test_failure_keeps_collected_costs_stages_and_original_exception(tmp_path,monkeypatch):
    paths=fixture(tmp_path/'sources',monkeypatch);out=tmp_path/'out';a=audit(out)
    def stop(l,paths):
        l.sql('CREATE TABLE uncommitted(x)')
        raise RuntimeError('original phase failure')
    monkeypatch.setattr(J,'biel_metadata',stop)
    with pytest.raises(RuntimeError,match='original phase failure'):
        J.run(a,**paths)
    r=json.loads((out/'failure.json').read_text())
    assert r['current_phase']=='05_biel' and '04b_territories' in r['completed_stages']
    assert '05_biel' not in r['completed_stages'] and a.owner_depth==0
    costs=r['costs']
    for key in ['wall_seconds','cpu_user_seconds','cpu_system_seconds','peak_rss_bytes','full_hash_bytes']:
        assert costs[key]>0
    assert costs['projected_reads'] and costs['checkpoint_integrity']['table_passes']>0
    assert costs['process_io_delta'] and not r['feature_access_authorized']
    monkeypatch.setattr(a,'cost_snapshot',lambda:(_ for _ in ()).throw(TypeError('report failed')))
    assert a.record_failure(ValueError('preserve me')) is False
    fresh=audit(out)
    monkeypatch.setattr(fresh,'cost_snapshot',lambda:(_ for _ in ()).throw(TypeError('report failed')))
    with pytest.raises(RuntimeError,match='original phase failure'):
        J.run(fresh,**paths)


def test_interrupted_integrity_costs_remain_measured(tmp_path):
    a=audit(tmp_path/'out');l=J.Ledger(a)
    l.sql('CREATE TABLE data(x)');l.db.executemany('INSERT INTO data VALUES (?)',[(i,) for i in range(6)]);l.db.commit()
    calls=0
    def guard():
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('interrupt digest')
    a.guard=guard
    with pytest.raises(RuntimeError,match='interrupt digest'):l.table_digest('data')
    assert a.integrity_costs['rows']==2 and a.integrity_costs['canonical_bytes']>0
    assert a.integrity_costs['seconds']>0 and a.integrity_costs['table_passes']==1
    l.close()


def test_database_main_and_rollback_fit_declared_output_cap(tmp_path):
    a=audit(tmp_path/'out');l=J.Ledger(a)
    main=l.sql('PRAGMA max_page_count').fetchone()[0]*l.sql('PRAGMA page_size').fetchone()[0]
    assert main*2+J.RECEIPT_RESERVE+J.JOURNAL_OVERHEAD<=J.limits()['output_cap_bytes']==3<<30
    assert main>500<<20
    l.close()


def test_sqlite_full_retains_failure_costs_without_cap_increase(tmp_path):
    a=audit(tmp_path/'out');a.output_cap=J.RECEIPT_RESERVE+J.JOURNAL_OVERHEAD+(64<<10)
    l=J.Ledger(a)
    l.phase('saved',{},lambda:l.sql('CREATE TABLE saved(x)'))
    def large():
        l.sql('CREATE TABLE too_large(x)')
        l.sql('INSERT INTO too_large VALUES (zeroblob(1000000))')
    with pytest.raises(sqlite3.OperationalError,match='full') as exc:
        l.phase('large',{},large)
    assert a.record_failure(exc.value)
    r=json.loads((a.out/'failure.json').read_text())
    assert r['completed_stages']==['saved'] and r['current_phase']=='large'
    assert r['costs']['checkpoint_integrity']['table_passes']==1
    assert not l.sql("SELECT name FROM sqlite_master WHERE name='too_large'").fetchone()
    assert l.sql('PRAGMA max_page_count').fetchone()[0]==8
    l.close()


def test_failure_serialization_bound_preserves_original(tmp_path):
    a=audit(tmp_path/'out')
    assert not a.record_failure(RuntimeError('x'*(17<<20)))
    assert not list(a.out.iterdir())


def test_database_copy_replacement_rejected_between_sessions(tmp_path):
    out=tmp_path/'out';a=audit(out);l=J.Ledger(a)
    l.phase('saved',{},lambda:l.sql('CREATE TABLE saved(x)'));l.close()
    path=out/'identity.sqlite';original=path.read_bytes()
    replacement=out/'new.sqlite';replacement.write_bytes(original);replacement.replace(path)
    with pytest.raises(ValueError,match='persisted database regular-file identity'):
        J.Ledger(audit(out))
    assert path.read_bytes()==original


@pytest.mark.parametrize('name', ['summary.json.tmp','failure.json.tmp','preflight.json.tmp'])
def test_stranded_temp_is_preserved_and_new_failure_not_started(tmp_path,name):
    a=audit(tmp_path/'out');(a.out/name).write_bytes(b'preserve interrupted receipt')
    assert not a.record_failure(ValueError('original failure'))
    assert sorted(p.name for p in a.out.iterdir())==[name]
    assert (a.out/name).read_bytes()==b'preserve interrupted receipt'
    with pytest.raises(ValueError,match='stranded receipt temporary'):
        with a.ownership(): pass
    assert a.owner_depth==0


def test_receipt_role_caps_and_multiple_temporaries(tmp_path):
    a=J.JoinAudit(tmp_path)
    with pytest.raises(ValueError,match='role allowance'):
        a.write_json('preflight.json',{'large':'x'*(1<<20)})
    with pytest.raises(ValueError,match='role allowance'):
        a.write_json('generation.json',{'large':'x'*4096})
    (tmp_path/'summary.json.tmp').write_bytes(b'a');(tmp_path/'failure.json.tmp').write_bytes(b'b')
    with pytest.raises(ValueError,match='multiple receipt temporary'):
        a.guard()


def test_journal_overhead_allowance_is_monitored(tmp_path):
    a=J.JoinAudit(tmp_path,output_cap=J.RECEIPT_RESERVE+J.JOURNAL_OVERHEAD+(64<<10))
    # Sparse generated file exercises size accounting, without a database or observations.
    with (tmp_path/'identity.sqlite-journal').open('wb') as f:f.truncate((32<<10)+J.JOURNAL_OVERHEAD+1)
    with pytest.raises(RuntimeError,match='journal exceeds monitored'):
        a.guard()
    assert a.storage_highwater['journal']==(32<<10)+J.JOURNAL_OVERHEAD+1
