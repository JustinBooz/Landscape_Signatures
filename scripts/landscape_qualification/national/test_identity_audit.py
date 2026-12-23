"""Known-answer identity/protection tests, with synthetic metadata only."""
import hashlib
import json
from pathlib import Path
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import identity_audit as M


def hashed(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True))
    return path


def parquet(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows),path,row_group_size=2)
    return path


def audit_at(tmp_path):
    tmp_path.mkdir(parents=True,exist_ok=True)
    audit=M.Audit(tmp_path,batch_rows=2)
    audit.guard=lambda:None
    return audit


def test_panel_is_order_independent_and_covers_rare_cohorts():
    rows=[dict(global_index=i,image_uid=f"uid{i}",city=c,source=s)
          for i,(c,s) in enumerate([("biel","google")]*7+[("zurich","flickr")]*2+[("zurich","google")]*9)]
    a=M.panel_from_batches([rows],4)
    b=M.panel_from_batches([list(reversed(rows))[:5],list(reversed(rows))[5:]],4)
    assert a==b
    assert len(a["rows"])==10
    with pytest.raises(ValueError,match="both"):
        M.panel_from_batches([[r for r in rows if r["city"]=="biel"]],4)


def test_keyed_stream_join_keeps_duplicates_and_missing_explicit(tmp_path):
    path=parquet(tmp_path/"metadata.parquet",[dict(id=i,name=str(i)) for i in [7,2,7,50]])
    a=audit_at(tmp_path/"out");a.bind(path)
    found=a.selected(path,["id","name"],"id",{7,99})
    errors=[]
    assert M.one(found,7,"fixture",errors) is None
    assert M.one(found,99,"fixture",errors) is None
    assert [e["rows"] for e in errors]==[2,0]
    assert a.costs[-1]["returned_rows"]==2
    with pytest.raises(ValueError,match="missing columns"):
        list(a.batches(path,["outcome_not_present"]))


def test_hash_binding_and_source_drift_fail_closed(tmp_path):
    p=tmp_path/"source.json";p.write_text('{}')
    a=audit_at(tmp_path/"out")
    with pytest.raises(ValueError,match="hash differs"):
        a.bind(p,"0"*64)
    p.write_text('{"changed":true}')
    with pytest.raises(ValueError,match="drift"):
        a.bind(p)


def test_checkpoint_resume_numeric_keys_and_corruption(tmp_path):
    a=audit_at(tmp_path)
    got=a.checkpoint("join",{"input":"fixed"},lambda:{2:["two"],12:["twelve"]})
    assert got=={"2":["two"],"12":["twelve"]}
    assert a.checkpoint("join",{"input":"fixed"},lambda:pytest.fail("reran"))==got
    with pytest.raises(ValueError,match="changed or corrupt"):
        a.checkpoint("join",{"input":"new"},lambda:{})
    p=tmp_path/"join.json";j=json.loads(p.read_text());j["data"]["2"]=["corrupt"];p.write_text(json.dumps(j))
    with pytest.raises(ValueError,match="changed or corrupt"):
        a.checkpoint("join",{"input":"fixed"},lambda:{})


def test_source_sequence_img2_and_panorama_parent():
    a=M.source_groups(dict(source="mapillary_sequence",sample_key="unified_123456789012345_987654321098765_seq",image_type="img2"))
    assert a["source_capture_group"]==M.digest(["mapillary","987654321098765"])
    p=M.source_groups(dict(source="google",sample_key="unified_a_b_c_0_180",image_type="img1"))
    assert p["source_capture_group"]==M.digest(["google","a_b_c"])
    assert p["source_view_group"]==M.digest(["google","a_b_c","0_180.img1"])
    with pytest.raises(ValueError):
        M.source_groups(dict(source="google",sample_key="unrecognized",image_type="img1"))


@pytest.mark.parametrize("field,labels",[("source_code",M.SOURCE_NAMES),("capture_track",M.TRACKS),
    ("identity_stratum",M.STRATA),("coord_basis",M.COORD_BASES),("row_role",M.ROW_ROLES)])
@pytest.mark.parametrize("value",[-1,255,None,False,1.0])
def test_enum_sentinels_fail_closed(field,labels,value):
    with pytest.raises(ValueError,match="unknown_closed"):
        M.validate_enums({field:value},"fixture")
    assert M.enum_value(len(labels)-1,labels,field)==labels[-1]
    with pytest.raises(ValueError):
        M.enum_value(len(labels),labels,field)


def biel_row(i,**kwargs):
    return dict(observation_id=f"obs{i:04}",native_global_index=-1,global_index=i,student_row_id=i,
                provider="google",pixel_sha256=f"p{i}",source_capture_group=f"c{i}",source_view_group=f"v{i}",
                recorded_sequence_group=None,capture_component=f"component{i}",block="0:0",split="train",
                split_exclusion_reason="",sequence_known=False,block_m=500,**kwargs)


def test_protection_counts_survive_bounded_examples_and_unknowns():
    rows=[]
    for i in range(100):
        row=biel_row(i);row["split"]="test" if i==99 else "train";rows.append(row)
    observations=[dict(biel_match_keys=dict(native_global_index=[-1,None],pixel_sha256=[None,""],block=["0:0"]))]
    result=M.match_biel([rows[:50],rows[50:]],observations)[0]
    assert result["matched_rows"]==100 and len(result["examples"])==16
    assert result["geographic_block_split_counts"]["test"]==1
    assert result["identity_split_counts"]=={}
    assert result["capture_components"]==[]
    assert result["examples_complete"] is False


def test_identity_components_expand_without_geographic_identity():
    rows=[biel_row(i) for i in range(3)]
    rows[0].update(native_global_index=101,capture_component="shared",block="2:0")
    rows[1].update(capture_component="shared",split="test",block="8:0")
    rows[2].update(block="2:0",capture_component="unrelated")
    obs=[dict(biel_match_keys=dict(native_global_index=[101],block=["2:0"]))]
    first=M.match_biel([rows],obs)[0]
    assert first["capture_components"]==["shared"]
    obs[0]["biel_match_keys"]["capture_component"]=first["capture_components"]
    second=M.match_biel([rows],obs)[0]
    assert second["identity_split_counts"]["test"]==1
    assert second["capture_components"]==["shared"]


def fixture_tree(tmp_path,monkeypatch):
    city,native,biel=(tmp_path/x for x in ("city","native","biel"))
    candidates=[];manifests=[];row_records=[];captures=[];groups=[];views=[];payloads=[]
    for gi,cap,gid,city_name,track in [(10,100,1000,"biel",0),(20,200,2000,"zurich",3)]:
        r=dict(global_index=gi,image_uid=f"uid{gi}",embedding_file=f"shard{gi}.pt",row_index_in_file=gi//10,
               sample_key=f"unified_g{gi}_0_180",image_type="img1",source="google")
        candidates.append(dict(global_index=gi,image_uid=r["image_uid"],city=city_name,source="google"))
        manifests.append(dict(r,lv95_easting=gi*100.,lv95_northing=100.,capture_date="2020-01",spatial_split="dev"))
        row_records.append(dict(global_index=gi,capture_id=cap,canonical_row=gi,row_role=0,source_code=0,pair_role=0,
                                retained_bits=255,usable_bits=255,zero_code_bits=0,n_usable=8,support_status=0,legacy_split=0))
        captures.append(dict(capture_id=cap,capture_key=f"google:g{gi}",group_id=gid,identity_stratum=2,sequence_id=None,
                             creator_id=-1,capture_track=track,development_only=False,capture_e=gi*100.,capture_n=100.,
                             coord_basis=0,date_resolution=4,date_basis=0,season=0,year=2020,census_captured_at=-1,
                             capture_supported=True,panel_photo=False))
        groups.append(dict(group_id=gid,group_key=f"group{gid}",capture_track=track,identity_stratum=2,
                           development_only=False,n_captures=1,n_sequences=0))
        views.append(dict(global_index=gi,capture_id=cap,group_id=gid,capture_track=track,usable_bits=255,n_usable=8,development_only=False))
        side=dict(r,array_row=0,status="ok",pixel_sha256=f"pixels{gi}",E_bits_hex="00000000000000ff",E=8,U=0,C=56,
                  support_patches=136,place=gi,camera_json='{"fov_src":1,"crop_hfov_deg":90,"gravity_source":"unknown"}')
        sp=parquet(city/"store"/f"shard{gi}.sidecar.parquet",[side])
        rp=write_json(city/"store"/f"shard{gi}.receipt.json",dict(schema="scene_graph_v2_20260928",complete=True,sidecar_sha256=hashed(sp),rows=1))
        payloads.append(dict(side,identity_namespace="national_native_global_index",source_sidecar_sha256=hashed(sp),source_receipt_sha256=hashed(rp)))
    cand=parquet(city/"candidates.parquet",candidates)
    write_json(city/"selection_receipt.json",dict(complete=True,selected=2,candidates_sha256=hashed(cand),
        cities={c:dict(sources={"google":1}) for c in ("biel","zurich")}))
    manifest=parquet(native/"manifest.parquet",manifests)
    ins=write_json(native/"inputs.json",dict(manifest=dict(path=str(manifest),sha256=hashed(manifest))))
    paths={k:parquet(native/f"{n}.parquet",data) for k,n,data in [("rows","rows",row_records),("captures","captures_partition",captures),("groups","groups_partition",groups),("views","views",views)]}
    write_json(native/"receipts/inventory.done.json",dict(inputs=hashed(ins),products={str(paths["rows"]):dict(sha256=hashed(paths["rows"]))}))
    write_json(native/"receipts/partitions.done.json",dict(split_sha256="synthetic-split",products={str(paths[k]):dict(sha256=hashed(paths[k])) for k in ("captures","groups","views")}))
    br=biel_row(0);br.update(native_global_index=10,split="test",pixel_sha256="pixels10",block="2:0",**{k:v for k,v in M.source_groups(payloads[0]).items() if k!="provider"})
    bp=parquet(biel/"metadata/partition.parquet",[br])
    bm=write_json(biel/"manifest.json",dict(files={"metadata/partition.parquet":dict(sha256=hashed(bp))}))
    monkeypatch.setattr(M,"BIEL_MANIFEST_SHA",hashed(bm))
    catalog=tmp_path/"catalog.sqlite"
    with sqlite3.connect(catalog) as db:
        db.execute("CREATE TABLE meta(key TEXT,value TEXT)")
        db.executemany("INSERT INTO meta VALUES (?,?)",dict(schema="representation_catalog_v1",source=str(city),identity_namespace="national_native_global_index").items())
        db.execute("CREATE TABLE images(global_index INTEGER PRIMARY KEY,image_uid TEXT,embedding_file TEXT,array_row INTEGER,source TEXT,payload TEXT)")
        for r in payloads:
            db.execute("INSERT INTO images VALUES (?,?,?,?,?,?)",(*[r[k] for k in ("global_index","image_uid","embedding_file","array_row","source")],json.dumps(r)))
    return dict(catalog=catalog,city=city,native=native,release=tmp_path/"release",biel=biel)


def test_end_to_end_panel_protection_and_resume(tmp_path,monkeypatch):
    paths=fixture_tree(tmp_path,monkeypatch)
    out=tmp_path/"out";result=M.run(audit_at(out),4,**paths)
    assert result["status"]=="panel_identity_checks_passed"
    assert result["empirical_contract_qualified"] is False
    by_id={r["global_index"]:r for r in result["observations"]}
    assert by_id[10]["protection"]["biel_identity_test"]
    assert by_id[20]["protection"]["native_test_or_local_extension_test"]
    assert all(not r["protection"]["feature_access_authorized"] for r in by_id.values())
    again=M.run(audit_at(out),4,**paths)
    assert again["observations"]==result["observations"]


def test_bad_compact_row_cannot_pass_identity(tmp_path,monkeypatch):
    paths=fixture_tree(tmp_path,monkeypatch)
    with sqlite3.connect(paths["catalog"]) as db:
        text=db.execute("SELECT payload FROM images WHERE global_index=10").fetchone()[0]
        payload=json.loads(text);payload["array_row"]=17
        db.execute("UPDATE images SET array_row=17,payload=? WHERE global_index=10",(json.dumps(payload),))
    result=M.run(audit_at(tmp_path/"out"),4,**paths)
    assert result["status"]=="panel_identity_discrepancies"
    assert any(e["table"]=="compact_sidecar" for e in result["errors"])
