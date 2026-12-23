"""National engineering-roster design: source headers and generated fixtures only.

There is intentionally no real-row reader or admission command. The proposed
4,096 cap bounds engineering work; it is not statistical/national coverage.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import stat
import time

import pyarrow.parquet as pq
from scripts.landscape_qualification.national import identity_audit as A

VERSION = "national_roster_source_fixture_v3"
OUT = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_roster_v1")
SOURCES = A.SOURCE_NAMES
SUPPORT = ("supported", "fully_masked", "no_patch_data", "all_zero_code", "unknown_closed")
PURPOSES = ("capture_track_test", "geographic_challenge", "source_transfer", "language", "local_extensions")
ENGINEERING_CAP = 4096
MAX_FIXTURE_ROWS = 100000
WINDOW_BYTES = 64 << 20
PRODUCERS = (
    A.GP / "explanatory_axes/multilevel/identity.py",
    A.GP / "explanatory_axes/multilevel/schema.py",
    A.GP / "explanatory_axes/multilevel/config.py",
    A.GP / "explanatory_axes/multilevel/hashing.py",
    A.GP / "explanatory_axes/multilevel/archive.py",
    A.GP / "corpus_tars.py",
    A.REPO / "scripts/archive_ingestion/extract_vitl_patch_stream.py",
    A.GP / "attention_lane/corpus_pass.py",
    A.GP / "attention_lane/scene_graph_ledger.py",
    A.REPO / "scripts/one_off/attention_eligibility_audit.py",
    Path(A.__file__), Path(__file__),
)
COLUMNS = {
    "manifest": [*A.IDENTITY_FIELDS, "pano_id", "mapillary_image_id", "crop_version", "fov", "fov_variant", "camera_type"],
    "rows": ["global_index", "source_code", "capture_id", "canonical_row", "row_role", "view_slot", "retained_bits", "usable_bits", "n_usable", "support_status"],
    "captures": ["capture_id", "capture_key", "group_id", "capture_track", "identity_stratum", "development_only", "capture_supported", "capture_e", "capture_n", "coord_basis", "coord_version"],
    "groups": ["group_id", "group_key", "capture_track", "development_only", "identity_stratum", "n_captures", "n_sequences"],
    "archive_index": ["stem", "tar_basename", "tar_path", "status", "recorded_size", "recorded_sha1", "n_copies_seen"],
    "mask_ledger": ["global_index", "image_uid", "E", "U", "C", "invalid", "E_bits_hex", "eligible", "exclusion_reason", "in_domain"],
}
MISSING = {
    "purpose_exposure": "National C0 purpose-specific memberships, actual model/dictionary/backbone fit/selection and place exposure; city C0 is not authority for this denominator.",
    "member_order": "Exact current archive-content identity plus member name, complete header start (including extension headers), offset_data and padded size, bound to native UID/global row. The canonical index has no member offsets; original row order is not TAR order. Shared physical-member aliases need a separately source-qualified policy; this generated instrument rejects them.",
    "residence": "Per selected canonical path: current mount/device identity, underlying device/controller and rotational evidence. Do not infer HDD/SSD from directory names or historical placement.",
    "crop_generation": "Exact decoded CHW pixel hash, crop/decoder/preprocess/model/runtime generation and historical row hash or an explicit coherent new-generation recompute contract.",
    "support_recipe": "Broader source-qualified support recipe including zero/missing/masked cases. U8E8 eligibility is not the national denominator; optional mask-ledger generation must be bound before interpreting its flags.",
    "geometry": "Image dimensions, projection/FOV/gravity provenance and uncertainty. Manifest FOV/camera hints are not a qualified crop-geometry contract.",
    "consumers": "Frozen finite family/scale/consumer/retention graph and simultaneous capacity schedule; this roster does not create those scientific production contracts.",
}


def require(ok, message):
    if not ok:
        raise ValueError(message + "; imagery/features remain closed")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def small_binding(path):
    path = Path(path); before = A.stamp(path)
    require(before["bytes"] <= 2 << 20, "source/receipt exceeds small-read bound")
    content = path.read_bytes()
    require(A.stamp(path) == before, "source changed during read")
    return dict(stat=before, sha256=hashlib.sha256(content).hexdigest())


def footer(path, columns):
    """No row group values, body hashes or observation values are read."""
    path = Path(path)
    if not path.exists():
        return dict(status="absent_closed", path=str(path), requested_columns=columns)
    before = A.stamp(path)
    with pq.ParquetFile(path) as pf:
        present = [c for c in columns if c in pf.schema_arrow.names]
        projected = sum(pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index(c)).total_compressed_size
                        for i in range(pf.metadata.num_row_groups) for c in present)
        result = dict(status="header_only_not_population_qualified", stat=before, rows=pf.metadata.num_rows,
                      row_groups=pf.metadata.num_row_groups, requested_columns=columns,
                      schema={c: str(pf.schema_arrow.field(c).type) for c in present},
                      missing_columns=sorted(set(columns)-set(present)), projected_compressed_bytes=projected,
                      serialized_footer_bytes=pf.metadata.serialized_size,
                      body_hash_verified=False)
    require(A.stamp(path) == before, "metadata source changed during footer read")
    return result


def preflight(native=A.NATIVE, gp=A.GP):
    """Read only small source/receipt text and Parquet headers; return a design."""
    start = time.monotonic()
    receipt_paths = [native / "inputs.json", native / "receipts/inventory.done.json", native / "receipts/partitions.done.json"]
    bound = {str(p): small_binding(p) for p in (*PRODUCERS, *receipt_paths)}
    inputs, inv, parts = [json.loads(p.read_text()) for p in receipt_paths]
    require(bound[str(receipt_paths[0])]["sha256"] == inv["inputs"], "inventory input receipt differs")
    code_checks = []
    for stage,rec in (("inventory",inv),("partitions",parts)):
        for name in ("schema","hashing","archive","identity"):
            path=A.GP/"explanatory_axes/multilevel"/(name+'.py')
            matches=rec.get('code',{}).get(name)==bound[str(path)]['sha256']
            require(matches, "native producer code differs from receipt: "+stage+'/'+name)
            code_checks.append(dict(stage=stage,source=str(path),sha256=bound[str(path)]['sha256'],matches=True))
    enums={}
    for node in ast.parse((A.GP/"explanatory_axes/multilevel/schema.py").read_text()).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ('SOURCES','SUPPORT_STATUS'):
                    enums[target.id]=tuple(ast.literal_eval(node.value))
    require(enums==dict(SOURCES=SOURCES,SUPPORT_STATUS=SUPPORT[:-1]),'native source/support enum changed')
    paths = dict(manifest=Path(inputs["manifest"]["path"]), rows=native/"rows.parquet",
        captures=native/"captures_partition.parquet", groups=native/"groups_partition.parquet",
        archive_index=gp/"outputs_v2_7b/canonical_tar_index.parquet",
        mask_ledger=gp/"outputs_v2_vitl/attention_lane/scene_graph_campaign/ledger_U8E8.parquet")
    expected = {"manifest": inputs["manifest"]["sha256"]}
    for name in ("rows", "captures", "groups"):
        expected[name] = (inv if name == "rows" else parts)["products"][str(paths[name].resolve())]["sha256"]
    headers = {name: footer(path, COLUMNS[name]) for name,path in paths.items()}
    for name, value in headers.items():
        value["expected_body_sha256_from_existing_receipt"] = expected.get(name)
        value["generation_status"] = "recorded_hash_not_reverified" if name in expected else "generation_contract_missing_closed"
    full_hash = sum(v.get("stat", {}).get("bytes", 0) for v in headers.values())
    # Two keyed native-row/manifest passes: first denominator/bounded proposals,
    # second finite canonical-target closure. Captures/groups and optional ledgers
    # each get one projected pass. No full national row copy is proposed.
    passes = {name: (2 if name in ("manifest", "rows") else 1) for name in headers}
    projected = sum(v.get("projected_compressed_bytes", 0)*passes[name] for name,v in headers.items())
    cpu_allowance = 900
    forecast = (full_hash + projected)/(20 << 20) + cpu_allowance
    for path,rec in bound.items():require(A.stamp(path)==rec['stat'],'source changed during preflight')
    return dict(version=VERSION, status="source_header_preflight_only_no_real_roster", source_bindings=bound, native_producer_receipt_checks=code_checks,
        sources=headers, metadata_acquisition_design=[
            "Bind every metadata source before row access; then stream explicit native global-index keys and verify strict uniqueness/monotonic order in both streams. Never join by position; unordered input needs a separately priced keyed adapter.",
            "Keep the complete source/support denominator while maintaining bounded candidate-window reservoirs. Missing native/support/source/logistics records remain counted; no national identity table is copied into RAM or persisted in full.",
            "Resolve only finite proposed rows and canonical targets to capture/dependence and purpose/exposure metadata through a separate national C0 attachment. All imagery and feature access remains closed.",
            "Physical wanted-member windows require the missing exact member-index/current-residence contract. Do not substitute manifest row order. Resolve this contract before a real roster or archive-rate measurement.",
            "An immutable generation must bind the complete metadata denominator, selected IDs, unknown cells, thresholds, deterministic selection policy, costs and independent review; this module currently implements only generated-fixture selection."],
        costs=dict(full_metadata_hash_bytes_allowance=full_hash, projected_compressed_bytes_allowance=projected,
            projected_passes=passes, source_text_and_receipt_bytes=sum(x["stat"]["bytes"] for x in bound.values()),
            header_bytes=sum(v.get("serialized_footer_bytes",0) for v in headers.values()),
            metadata_io_seconds_at_20_MiB_s=(full_hash+projected)/(20<<20),
            merge_selection_validation_cpu_wall_allowance_seconds=cpu_allowance,
            metadata_forecast_seconds=forecast, metadata_forecast_with_1_30_seconds=1.30*forecast,
            proposed_metadata_wall_cap_seconds=1800, forecast_fits_proposed_cap=1.30*forecast<=1800,
            source_archive_reads_now=0, source_archive_decode_hash_scan_cost="unmeasured and blocked until exact member/residence/crop contracts; not zero or included in the metadata forecast",
            output_allowance=dict(candidate_rows=ENGINEERING_CAP, bytes_per_candidate_allowance=8192,
                candidate_bytes=ENGINEERING_CAP*8192, coverage_receipts_checkpoints_bytes=16<<20,
                atomic_write_and_validation_reserve_bytes=16<<20, total_bytes=64<<20),
            memory=dict(projected_batch_rows=4096, proposed_own_rss_cap_bytes=4<<30, required_host_headroom_bytes=24<<30),
            caveat="Design allowances, not measurements/admission. Counts and costs of absent metadata, archive header acquisition, crop closure and all extraction/consumer/replay stages remain unresolved."),
        missing_contracts=MISSING, engineering_cap=ENGINEERING_CAP, startup_cap=64,
        cap_is_scientific_coverage=False, national_population_qualified=False, feature_access_authorized=False,
        raw_image_access_authorized=False, gate_B_complete=False,
        preflight_observation=dict(wall_seconds=time.monotonic()-start, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def integer(value, low=0, high=(1 << 63)-1):
    return type(value) is int and low <= value <= high


def indexed(rows, key):
    require(len(rows) <= MAX_FIXTURE_ROWS, "generated fixture exceeds bounded input limit")
    out = {}
    for row in rows:
        value = row.get(key)
        require((integer(value) if key != "stem" else isinstance(value,str) and value and Path(value).name == value), "invalid fixture identity")
        require(value not in out, "duplicate fixture identity " + key)
        out[value] = row
    return out


def mask_topology(bits):
    if not integer(bits, 0, (1 << 64)-1): return "unknown_closed"
    if bits == 0: return "empty"
    cells={i for i in range(64) if bits>>i & 1}; components=0
    while cells:
        components+=1; todo=[cells.pop()]
        while todo:
            i=todo.pop(); y,x=divmod(i,8)
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                yy,xx=y+dy,x+dx; j=8*yy+xx
                if 0<=yy<8 and 0<=xx<8 and j in cells:cells.remove(j);todo.append(j)
    return "one_component" if components==1 else "multiple_components"


def prepare_fixture(fixture):
    """Explicit-key generated joins; never opens a real observation file."""
    require(fixture.get("kind")=="generated_fixture" and str(fixture.get("generation", "")).startswith("generated:"), "real roster selection is not implemented/admitted")
    require(fixture.get("member_alias_policy", "one_member_one_native_row") == "one_member_one_native_row",
            "shared-member alias policy is not implemented/qualified")
    manifest=indexed(fixture["manifest"],"global_index"); native=indexed(fixture.get("rows",[]),"global_index")
    captures=indexed(fixture.get("captures",[]),"capture_id"); archives=indexed(fixture.get("archives",[]),"stem")
    members=indexed(fixture.get("members",[]),"global_index"); residence=indexed(fixture.get("residence",[]),"stem")
    require(len({r.get("image_uid") for r in manifest.values()})==len(manifest), "duplicate native UID")
    out=[]
    for gi,m in sorted(manifest.items()):
        uid=m.get("image_uid"); require(isinstance(uid,str) and uid, "missing native UID")
        emb=m.get("embedding_file"); require(isinstance(emb,str) and Path(emb).name==emb and emb.endswith('.pt'), "invalid native shard")
        key,typ=m.get("sample_key"),m.get("image_type")
        require(isinstance(key,str) and key and '/' not in key and typ in ('img','img1','img2'), "invalid native member fields")
        require(integer(m.get("row_index_in_file")), "missing original row identity")
        source=m.get("source") if m.get("source") in SOURCES else "unknown_closed"
        row=native.get(gi,{}); capture=captures.get(row.get('capture_id'),{})
        if row and source!="unknown_closed":
            require(integer(row.get('source_code'),0,len(SOURCES)-1) and SOURCES[row['source_code']]==source, "native/manifest source disagreement")
        bits=row.get('retained_bits'); usable=row.get('usable_bits'); count=row.get('n_usable')
        support=SUPPORT[row['support_status']] if integer(row.get('support_status'),0,3) else 'unknown_closed'
        masks=integer(bits,0,(1<<64)-1) and integer(usable,0,(1<<64)-1) and integer(count,0,64) and usable.bit_count()==count and usable & ~bits==0
        if masks and ((support=='supported' and count==0) or (support=='fully_masked' and bits!=0) or (support=='all_zero_code' and count!=0)):
            support='unknown_closed'
        if not masks:support='unknown_closed';bits=None
        retained=bits.bit_count() if bits is not None else None
        band='unknown_closed' if retained is None else 'zero' if retained==0 else 'low_1_15' if retained<16 else 'medium_16_47' if retained<48 else 'high_48_64'
        stem=Path(emb).stem;archive=archives.get(stem,{});loc=residence.get(stem,{});member=members.get(gi,{})
        archive_status=archive.get('status') if archive.get('status') in ('identical','equivalent_not_identical','unresolved') else 'unknown_closed'
        residence_known=(loc.get('kind')=='generated_residence_evidence' and loc.get('generation')==fixture['generation'] and isinstance(loc.get('device_id'),str) and bool(loc['device_id']) and loc.get('device_class') in ('ssd','hdd') and isinstance(archive.get('tar_path'),str) and Path(archive['tar_path']).is_absolute() and loc.get('archive_path')==archive['tar_path'])
        device=loc['device_class'] if residence_known else 'unknown_closed'
        member_name=f'{key}.{typ}.jpg';physical=False
        if member:
            require(member.get('image_uid')==uid and member.get('stem')==stem and member.get('member')==member_name, "member/native namespace mismatch")
            physical=(member.get('kind')=='generated_member_evidence' and member.get('generation')==fixture['generation'] and loc.get('generation')==fixture['generation'] and residence_known and
                      integer(member.get('offset_header')) and member['offset_header']%512==0 and
                      integer(member.get('offset_data'),512) and member['offset_data']%512==0 and member['offset_data']>=member['offset_header']+512 and
                      integer(member.get('size'),1) and integer(loc.get('current_archive_size'),1) and
                      ((member['offset_data']+member['size']+511)//512)*512<=loc['current_archive_size'] and member.get('archive_content_id')==loc.get('archive_content_id') and bool(member.get('archive_content_id')) and archive_status in ('identical','equivalent_not_identical'))
        extent_start=member['offset_header'] if physical else None
        data_end=member['offset_data']+member['size'] if physical else None
        extent_end=((data_end+511)//512)*512 if physical else None
        extent_bytes=extent_end-extent_start if physical else None
        within_window=physical and extent_bytes<=WINDOW_BYTES
        track=capture.get('capture_track');track=track if integer(track,0,3) else None
        protections={purpose:'unknown_closed' for purpose in PURPOSES}
        protections['capture_track_test']='member_closed' if track==3 else 'not_member_no_access_grant' if track is not None else 'unknown_closed'
        out.append(dict(global_index=gi,image_uid=uid,embedding_file=emb,row_index_in_file=m['row_index_in_file'],source=source,
            capture_id=row.get('capture_id'),group_id=capture.get('group_id'),canonical_row=row.get('canonical_row'),row_role=row.get('row_role'),view_slot=row.get('view_slot'),
            support_status=support,retained_band=band,n_retained=retained,n_usable=count if masks else None,mask_topology=mask_topology(bits),
            archive_status=archive_status,residence=device,residence_device_id=loc.get('device_id') if residence_known else None,stem=stem,member=member_name,
            physical_member_qualified_on_fixture=physical,physical_window_qualified_on_fixture=within_window,
            physical_size_class='within_window_limit' if within_window else 'oversized_member_closed' if physical else 'unknown_closed',
            member_alias_policy='one_member_one_native_row',
            offset_data=member.get('offset_data') if physical else None,size=member.get('size') if physical else None,
            extent_start=extent_start,data_end=data_end,padded_extent_end=extent_end,padded_extent_bytes=extent_bytes,
            current_archive_size=loc.get('current_archive_size') if physical else None,archive_content_id=loc.get('archive_content_id') if physical else None,
            archive_path=archive.get('tar_path'),u8e8_membership='unknown_closed',projection_fov_gravity='unknown_closed',image_size_class='unknown_closed',
            protections=protections,model_place_exposure='unknown_closed',crop_generation='unqualified_closed',raw_image_access_authorized=False,feature_access_authorized=False))
    # Validate the entire generated denominator before selecting finite windows.
    # Exact sharing is rejected too; a future alias adapter must provide explicit
    # native/canonical provenance rather than treating duplicate offsets as proof.
    physical_archives=defaultdict(list)
    for row in out:
        if row['physical_member_qualified_on_fixture']:
            physical_archives[row['archive_path']].append(row)
    for path,rows in physical_archives.items():
        require(len({(r['archive_content_id'],r['current_archive_size'],r['residence_device_id'],r['residence']) for r in rows})==1,
                'inconsistent current physical archive identity')
        require(len({r['member'] for r in rows})==len(rows),
                'duplicate archive member; shared aliases require separate qualification')
        previous_end=-1
        for row in sorted(rows,key=lambda r:(r['extent_start'],r['padded_extent_end'],r['image_uid'])):
            require(row['extent_start']>=previous_end,'overlapping padded TAR member extents')
            previous_end=max(previous_end,row['padded_extent_end'])
    extras={name:len(set(index)-set(manifest)) for name,index in (('native_rows',native),('member_records',members))}
    return out,extras


def labels(row):
    result={f'{key}:{row[key]}' for key in ('source','support_status','retained_band','mask_topology','residence','archive_status','u8e8_membership','projection_fov_gravity','image_size_class','physical_size_class')}
    result.add(f'source_support:{row["source"]}/{row["support_status"]}')
    return result


def fixture_roster(fixture, cap=ENGINEERING_CAP, startup_cap=64, max_archives=32, max_windows=64, rows_per_window=64):
    require(integer(cap,1,ENGINEERING_CAP) and integer(startup_cap,1,cap) and integer(max_archives,1,32) and integer(max_windows,1,64) and integer(rows_per_window,1,64), "invalid finite engineering limits")
    records,extras=prepare_fixture(fixture);groups=defaultdict(list)
    for row in records:
        window=(row['archive_path'],row['offset_data']//WINDOW_BYTES) if row['physical_window_qualified_on_fixture'] else ('metadata_only',row['global_index'])
        groups[window].append(row)
    units=[]
    for key,rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda r:(r['extent_start'] if r['extent_start'] is not None else -1,r['image_uid']))
        chunks=[];chunk=[]
        for row in rows:
            span=(max([r['padded_extent_end'] for r in chunk]+[row['padded_extent_end']])-min([r['extent_start'] for r in chunk]+[row['extent_start']])) if chunk and row['physical_window_qualified_on_fixture'] else 0
            if chunk and (len(chunk)>=rows_per_window or span>WINDOW_BYTES):
                chunks.append(chunk);chunk=[]
            chunk.append(row)
        if chunk:chunks.append(chunk)
        for chunk in chunks:
            units.append(dict(rows=chunk,labels=set().union(*(labels(r) for r in chunk)),
                rank=digest([fixture['generation'],key,[r['image_uid'] for r in chunk]]),
                physical=chunk[0]['physical_window_qualified_on_fixture'],known_archive=chunk[0]['physical_member_qualified_on_fixture']))
    available=Counter(label for row in records for label in labels(row))
    # Only a fixed source x support panel plus marginal diagnostics; no expanding
    # Cartesian product of support, camera, geometry, device and source.
    targets=[f'source:{s}' for s in SOURCES]+[f'source_support:{s}/{st}' for s in SOURCES for st in SUPPORT]
    targets+=sorted(set(available)-set(targets));targets=list(dict.fromkeys(targets))
    selected=[];chosen=set();archives=set();windows=[];covered=set()
    def admissible(unit):
        return not unit['known_archive'] or unit['rows'][0]['archive_path'] in archives or len(archives)<max_archives
    def take(index):
        unit=units[index];rows=unit['rows'][:cap-len(selected)]
        if not rows:return
        chosen.add(index);selected.extend(rows);covered.update(set().union(*(labels(r) for r in rows)))
        if unit['known_archive']:archives.add(rows[0]['archive_path'])
        first=min(r['extent_start'] for r in rows) if unit['known_archive'] else None
        end=max(r['padded_extent_end'] for r in rows) if unit['known_archive'] else None
        span=end-first if unit['known_archive'] else None
        require(not unit['physical'] or span<=WINDOW_BYTES,'physical window span exceeds finite cap')
        windows.append(dict(kind='physical_wanted_member_run_fixture' if unit['physical'] else 'oversized_member_metadata_only' if unit['known_archive'] else 'unresolved_metadata_only',
            stem=rows[0]['stem'] if unit['known_archive'] else None,archive_path=rows[0]['archive_path'] if unit['known_archive'] else None,
            global_indices=[r['global_index'] for r in rows],
            first_offset=min(r['offset_data'] for r in rows) if unit['known_archive'] else None,
            last_data_end=max(r['data_end'] for r in rows) if unit['known_archive'] else None,
            first_extent_offset=first,last_padded_end=end,physical_span_bytes=span,
            physical_span_limit_bytes=WINDOW_BYTES,span_exceeds_limit=bool(unit['known_archive'] and span>WINDOW_BYTES),
            separate_oversized_admission_required=unit['known_archive'] and not unit['physical']))
    for target in targets:
        if target in covered or len(selected)>=cap or len(windows)>=max_windows:continue
        candidates=[i for i,u in enumerate(units) if i not in chosen and target in u['labels'] and admissible(u)]
        if candidates:take(min(candidates,key=lambda i:units[i]['rank']))
    for i in sorted(range(len(units)),key=lambda i:units[i]['rank']):
        if len(selected)>=cap or len(windows)>=max_windows:break
        if i not in chosen and admissible(units[i]):take(i)
    selected_counts=Counter(label for row in selected for label in labels(row))
    coverage=[dict(cell=k,denominator=available[k],selected=selected_counts[k],status='zero_in_generated_population' if available[k]==0 else 'covered_on_fixture' if selected_counts[k] else 'uncovered_finite_cap_or_logistics') for k in targets]
    known={r['archive_path']:r['current_archive_size'] for r in selected if r['physical_member_qualified_on_fixture']}
    return dict(version=VERSION,status='generated_fixture_roster_only_all_access_closed',generation=fixture['generation'],
        selection_policy=dict(cap=cap,startup_cap=startup_cap,max_archives=max_archives,max_windows=max_windows,rows_per_window=rows_per_window,offset_bucket_bytes=WINDOW_BYTES,max_physical_window_span_bytes=WINDOW_BYTES,offset_bucket_semantics='Candidate grouping by data offset; actual header-to-padded-end span is checked separately and split without truncating members.',member_alias_policy='one_member_one_native_row; shared aliases unsupported',rank='sha256 canonical JSON of generation/bucket/chunk UIDs; fixed marginal priorities'),
        denominator=len(records),selected_count=len(selected),not_selected_count=len(records)-len(selected),extra_records_outside_manifest=extras,
        selected=selected,startup_global_indices=[r['global_index'] for r in selected[:startup_cap]],coverage=coverage,windows=windows,
        archive_scan_design=dict(known_full_tar_bytes_once=sum(known.values()),known_current_archive_identity_hash_bytes=sum(known.values()),
            closed_selected_rows_without_physical_window=sum(not r['physical_window_qualified_on_fixture'] for r in selected),
            selected_oversized_members=sum(r['physical_size_class']=='oversized_member_closed' for r in selected),
            known_selected_member_payload_bytes=sum(r['size'] for r in selected if r['physical_member_qualified_on_fixture']),
            known_selected_padded_extent_bytes=sum(r['padded_extent_bytes'] for r in selected if r['physical_member_qualified_on_fixture']),
            complete_archive_decode_cost_measured=False,rule='Count whole selected TARs once for a sequential pass, including prefix/gaps/tails; identity hash is an additional whole-TAR pass if required. Never multiply by window or omit unmeasured unknown archives.'),
        missing_contracts=MISSING,engineering_cap_is_scientific_coverage=False,national_population_qualified=False,feature_access_authorized=False,raw_image_access_authorized=False)


def write_preflight_once(out, report):
    """Fresh named generation, pinned directories and no-replace publication.

    Directory checks detect ordinary drift; this does not promise atomic
    protection against arbitrary external filesystem mutations between checks.
    """
    out=Path(out).absolute();parent=out.parent
    require(parent == OUT.absolute() and out.name not in (".",".."), "preflight needs a fresh named child of the evidence directory")
    payload=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    require(len(payload)<2<<20,'preflight receipt too large')
    parentfd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    outfd=fd=None
    def identity(st):return (st.st_dev,st.st_ino)
    def check():
        require(identity(parent.stat())==identity(os.fstat(parentfd)),"preflight parent directory replaced")
        if outfd is not None:
            current=os.stat(out.name,dir_fd=parentfd,follow_symlinks=False)
            require(stat.S_ISDIR(current.st_mode) and identity(current)==identity(os.fstat(outfd)),"preflight output directory replaced")
    try:
        check()
        # Existing generations, including empty/interrupted ones, are preserved.
        os.mkdir(out.name,mode=0o700,dir_fd=parentfd)
        created=os.stat(out.name,dir_fd=parentfd,follow_symlinks=False)
        outfd=os.open(out.name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=parentfd)
        require(identity(created)==identity(os.fstat(outfd)),"new preflight directory replaced")
        check()
        fd=os.open("preflight.pending",os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=outfd)
        receipt_identity=identity(os.fstat(fd))
        with os.fdopen(os.dup(fd),"wb") as handle:
            handle.write(payload);handle.flush();os.fsync(handle.fileno())
        check()
        require(identity(os.stat("preflight.pending",dir_fd=outfd,follow_symlinks=False))==receipt_identity,"pending preflight replaced")
        # link fails if a concurrent writer placed any destination; never replace.
        os.link("preflight.pending","preflight.json",src_dir_fd=outfd,dst_dir_fd=outfd,follow_symlinks=False)
        require(identity(os.stat("preflight.json",dir_fd=outfd,follow_symlinks=False))==receipt_identity,"published preflight replaced")
        check();os.unlink("preflight.pending",dir_fd=outfd);os.fsync(outfd);os.fsync(parentfd)
    finally:
        # On failure preserve any incomplete owned generation for inspection.
        if fd is not None:os.close(fd)
        if outfd is not None:os.close(outfd)
        os.close(parentfd)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['preflight']);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();require(args.out.absolute().parent==OUT.absolute(), 'choose a fresh named output generation')
    require(not args.out.exists(),'existing preflight generation is preserved; choose a fresh name')
    volume=Path('/media/jubooz/EXTERNAL_2');require(os.path.ismount(volume),'external output volume absent')
    dev=volume.stat().st_dev;report=preflight()
    require(os.path.ismount(volume) and volume.stat().st_dev==dev,'output volume changed')
    require(OUT.stat().st_dev==dev and os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize>=40<<30,'output volume/headroom changed')
    write_preflight_once(args.out,report)
    require(os.path.ismount(volume) and volume.stat().st_dev==dev,'output volume changed')
    print(json.dumps(dict(status=report['status'],forecast_seconds=report['costs']['metadata_forecast_with_1_30_seconds'],feature_access_authorized=False)))


if __name__=='__main__':main()
