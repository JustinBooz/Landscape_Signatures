"""Explicit actual-metadata admission around the frozen national algorithm.

Preflight reads authoritative small receipts and Parquet footers only. Body-row
access is a separate API/CLI requiring a reviewed admission and exact file hash.
Actual inputs never pass through the generated-marker preflight. No archive,
image, feature, model parameter, crop or mask-ledger consumer is added.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.landscape_qualification.national import national_metadata as N

R, A = N.R, N.A
VERSION = "national_metadata_actual_adapter_v3"
FROZEN = {"national_metadata.py":"ca9f50007816d48e65ec7a5b8180257461b3c3097348f431da6ee7f03ecbb1ad",
          "national_roster.py":"47ac44d1731a316832afaa3f70e096d354c4ea9667aebed86ec1502d6882720d",
          "identity_audit.py":"54a56ce80077bfccb472c9e75138efe5c30d5c82ed0bc6979f885749867cc47b"}
C0 = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C0_join/panel_v1/audit.json")
C0_SHA = "8d65dcaa337c37c3b60e2fae290fb3b078e7d15f38621d0c9a51cdcfceb864a3"
HEADER = N.HEADER_PLAN
PROJECTED_RG_LIMIT = 256 << 20
ENTRY_HEADROOM = 28 << 30
CLOSED = dict(N.CLOSED, archive_residence="unknown_closed", crop_generation="unknown_closed",
              mask_recipe="unknown_closed", model_place_exposure="unknown_closed",
              purpose_access="unknown_closed")
TYPES = {
    "manifest":dict(global_index="int64",image_uid="large_string",embedding_file="large_string",
                    row_index_in_file="int64",sample_key="large_string",image_type="large_string",source="large_string",
                    pano_id="large_string",mapillary_image_id="string",crop_version="int8",fov="double",
                    fov_variant="large_string",camera_type="string"),
    "rows":dict(global_index="int64",source_code="int8",capture_id="int64",canonical_row="int64",row_role="int8",
                view_slot="string",retained_bits="uint64",usable_bits="uint64",n_usable="int8",support_status="int8"),
    "captures":dict(capture_id="int64",capture_key="string",group_id="int64",capture_track="int8",identity_stratum="int8",
                    development_only="bool",capture_supported="bool",capture_e="double",capture_n="double",
                    coord_basis="int8",coord_version="string"),
    "groups":dict(group_id="int64",group_key="string",capture_track="int8",development_only="bool",
                  identity_stratum="int8",n_captures="int64",n_sequences="int32"),
}


def require(ok, text):
    N.require(ok, text)


def mount_id(fd):
    for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines():
        if line.startswith("mnt_id:"):
            return int(line.split()[1])
    raise ValueError("Linux mount identity unavailable")


def mount_binding(path, directory=False):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | (os.O_DIRECTORY if directory else 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        return dict(device=st.st_dev, inode=st.st_ino, mount_id=mount_id(fd))
    finally:
        os.close(fd)


def small(path):
    value = R.small_binding(path)
    require(N.ident(path) == value["stat"], "Small input is not a regular bound file")
    return value


def small_json(path):
    bound = small(path)
    data = json.loads(Path(path).read_text())
    require(A.stamp(path) == bound["stat"], "Small receipt changed while parsing")
    return data, bound


def code_bindings():
    paths = set(R.PRODUCERS) | {Path(N.__file__), Path(__file__),
                              Path(__file__).parents[1]/"__init__.py",
                              A.GP/"explanatory_axes/__init__.py",A.GP/"explanatory_axes/multilevel/__init__.py"}
    result = {str(p):small(p) for p in sorted(paths)}
    for name, expected in FROZEN.items():
        require(result[str(Path(__file__).with_name(name))]["sha256"] == expected, "Frozen helper changed: "+name)
    return result


def runtime():
    return dict(python=sys.version, implementation=platform.python_implementation(), pyarrow=pa.__version__,
                numpy=importlib.metadata.version("numpy"), parquet_stream_threads=False,
                batch_rows=N.LIMITS["batch_rows"], executable=sys.executable)


def parquet_header(path, name, generated_generation=None):
    """Footer metadata only. No read_table, read_row_group or iter_batches call."""
    before = N.ident(path)
    mount = mount_binding(path)
    with pq.ParquetFile(path) as pf:
        metadata = pf.schema_arrow.metadata or {}
        if generated_generation is None:
            require(b"qualification_kind" not in metadata and b"qualification_generation" not in metadata,
                    "Generated markers cannot authorize actual national metadata")
        else:
            require(metadata.get(b"qualification_kind") == b"generated_fixture" and
                    metadata.get(b"qualification_generation") == generated_generation.encode(), "Generated marker mismatch")
            require(pf.metadata.num_rows <= N.LIMITS["fixture_rows"] and before["bytes"] <= N.LIMITS["fixture_source_bytes"],
                    "Generated fixture exceeds finite allowance")
        columns = N.COLUMNS[name]
        require(set(columns) <= set(pf.schema_arrow.names), "Missing required native fields: "+name)
        types = {c:str(pf.schema_arrow.field(c).type) for c in columns}
        require(types == TYPES[name], "Exact native field types changed: "+name)
        # N.rows indexes physical column chunks with Arrow field positions. Bind
        # that mapping explicitly; nested predecessors cannot silently shift it.
        for c in columns:
            i = pf.schema_arrow.get_field_index(c)
            require(pf.schema.column(i).path == c, "Physical/Arrow column mapping mismatch")
        groups = []
        for i in range(pf.metadata.num_row_groups):
            rg = pf.metadata.row_group(i)
            chunks = [rg.column(pf.schema_arrow.get_field_index(c)) for c in columns]
            groups.append(dict(rows=rg.num_rows, compressed_bytes=sum(x.total_compressed_size for x in chunks),
                               uncompressed_bytes=sum(x.total_uncompressed_size for x in chunks)))
        peak = max((g["uncompressed_bytes"] for g in groups), default=0)
        require(peak <= PROJECTED_RG_LIMIT, "Projected encoded row group exceeds preflight bound")
        result = dict(stat=before, mount=mount, columns=columns, schema=types,
                      nullable={c:pf.schema_arrow.field(c).nullable for c in columns}, missing_columns=[],
                      rows=pf.metadata.num_rows, row_groups=groups, footer_bytes=pf.metadata.serialized_size,
                      projected_compressed_bytes=sum(g["compressed_bytes"] for g in groups),
                      projected_uncompressed_bytes=sum(g["uncompressed_bytes"] for g in groups),
                      maximum_projected_row_group_uncompressed_bytes=peak,
                      maximum_row_group_rows=max((g["rows"] for g in groups),default=0),
                      body_hash_verified_in_this_preflight=False, explicit_key_order_verified=False)
    require(N.ident(path) == before and mount_binding(path) == mount, "Input header/mount drift")
    return result


def _authority(native, c0_path, header_path, generated_manifest=None):
    inputs, ib = small_json(native/"inputs.json")
    inv, vb = small_json(native/"receipts/inventory.done.json")
    part, pb = small_json(native/"receipts/partitions.done.json")
    c0, cb = small_json(c0_path)
    header, hb = small_json(header_path)
    generated = generated_manifest is not None
    if not generated:
        require(cb["sha256"] == C0_SHA and hb["sha256"] == N.HEADER_SHA, "Reviewed source-chain receipt changed")
    require(inv["inputs"] == part["inputs"] == ib["sha256"] and part["upstream"]["inventory"] == vb["sha256"],
            "Inventory/partition/input chain mismatch")
    require(c0["split_sha256"] == part["split_sha256"], "C0/native partition identity mismatch")
    code = code_bindings()
    for rec in (inv, part):
        for m in ("schema", "hashing", "archive", "identity"):
            path = str(A.GP/"explanatory_axes/multilevel"/(m+".py"))
            require(rec["code"][m] == code[path]["sha256"], "Native producer differs from inventory/partition receipt")
    for path, value in header["source_bindings"].items():
        if path in code:
            require(code[path]["sha256"] == value["sha256"], "Reviewed source producer changed")
    paths = dict(manifest=Path(inputs["manifest"]["path"]),rows=native/"rows.parquet",
                 captures=native/"captures_partition.parquet",groups=native/"groups_partition.parquet",views=native/"views.parquet")
    expected = dict(manifest=inputs["manifest"]["sha256"])
    for name in ("rows","captures","groups","views"):
        receipt = inv if name == "rows" else part
        product = receipt["products"][str(paths[name].resolve())]
        expected[name] = product["sha256"]
        require(product["bytes"] == N.ident(paths[name])["bytes"], "Native product size differs")
    for name,path in paths.items():
        prior = c0["source_bindings"][str(path)]
        require(prior["sha256"] == prior["expected_sha256"] == expected[name] and
                prior["verification"] == "fresh_full_file_sha256" and prior["stat"] == N.ident(path),
                "C0 full-file source binding is stale or mismatched: "+name)
    metadata = {str(p):v for p,v in [(native/"inputs.json",ib),(native/"receipts/inventory.done.json",vb),
                    (native/"receipts/partitions.done.json",pb),(c0_path,cb),(header_path,hb)]}
    for p,v in metadata.items():
        if p in header["source_bindings"]:
            require(v["sha256"] == header["source_bindings"][p]["sha256"], "Reviewed receipt changed")
    if generated:
        metadata[str(generated_manifest)] = small(generated_manifest)
    return paths,expected,part["split_sha256"],metadata,code


def forecast(sources, views, metadata, code):
    passes = dict(manifest=2,rows=2,captures=1,groups=1)
    source_hash = sum(s["stat"]["bytes"] for s in sources.values()) + views["stat"]["bytes"]
    split_hash = views["stat"]["bytes"] + sources["captures"]["stat"]["bytes"]
    compressed = sum(sources[k]["projected_compressed_bytes"]*n for k,n in passes.items())
    uncompressed = sum(sources[k]["projected_uncompressed_bytes"]*n for k,n in passes.items())
    small_bytes = sum(v["stat"]["bytes"] for v in (*metadata.values(),*code.values()))
    # Preflight/readback headers plus every projected pass; allow repeated tail
    # reads and header parsing without calling encoded bytes resident memory.
    header_io = sum((sources[k]["footer_bytes"] + (128 << 10))*(2+n) for k,n in passes.items())
    commit_validation = 64 << 20
    publication = 64 << 20
    # Initial preflight + admission reconstruction (JSON is read to hash and
    # parse), execution rehash and closure rehash. Six copies conservatively
    # cover every small binding, including the generated fixture declaration.
    io = source_hash+split_hash+compressed+6*small_bytes+header_io+commit_validation+publication+(8<<20)
    seconds = 1.30*(io/(20<<20)+900)
    return dict(full_metadata_hash_bytes_per_attempt=source_hash, concatenated_partition_hash_extra_bytes_per_attempt=split_hash,
                projected_passes_per_attempt=passes, projected_compressed_bytes_per_attempt=compressed,
                projected_encoded_uncompressed_bytes_per_attempt=uncompressed,
                repeated_small_source_receipt_bytes_per_attempt=6*small_bytes, footer_io_allowance_bytes_per_attempt=header_io,
                admission_generation_read_allowance_bytes_per_attempt=8<<20,
                checkpoint_validation_bytes_per_attempt=commit_validation, publication_write_bytes_per_attempt=publication,
                total_io_allowance_bytes_per_attempt=io, assumed_io_bytes_per_second=20<<20,
                assumed_stream_cpu_wall_seconds=900, forecast_with_1_30_seconds=seconds,
                fits_1800_second_attempt=seconds<=N.LIMITS["wall_seconds"],
                allowed_attempts=2, two_attempt_io_allowance_bytes=2*io, two_attempt_wall_reservation_seconds=3600,
                own_rss_stop_bytes=N.LIMITS["own_rss_bytes"], host_headroom_bytes=N.LIMITS["host_headroom_bytes"],
                disk_floor_bytes=N.LIMITS["disk_floor_bytes"], entry_available_bytes=ENTRY_HEADROOM,
                output_cap_bytes=N.LIMITS["output_bytes"], maximum_stage_payload_bytes=sum(N.ROLE_BYTES.values()),
                generation_commits_attempts_reserve_bytes=6<<20, one_pending_reserve_bytes=12<<20,
                decode_caveat="Parquet uncompressed sizes describe encoded pages, not a theorem bounding Arrow/Python expansion. Batch decode/resource guards are sampled boundaries, not instantaneous allocation caps; actual peak and throughput remain unmeasured.")


def _preflight(native, c0_path, header_path, output_parent, generated_manifest=None):
    output_parent = Path(output_parent).absolute()
    require(output_parent.is_dir(), "Output parent must already exist")
    generated_generation = None
    if generated_manifest is not None:
        declaration,_ = small_json(generated_manifest)
        require(declaration.get("kind") == "generated_fixture" and str(declaration.get("generation","")).startswith("generated:"),
                "Marked generated fixture declaration required")
        generated_generation = declaration["generation"]
    paths, expected, split, metadata, code = _authority(native,c0_path,header_path,generated_manifest)
    root = Path(os.path.commonpath([str(p.parent) for p in paths.values()]))
    if generated_manifest is not None:
        require(all(p.is_relative_to(Path(generated_manifest).parent) for p in paths.values()), "Fixture inputs escape their root")
    sources = {k:dict(parquet_header(p,k,generated_generation),sha256=expected[k]) for k,p in paths.items() if k != "views"}
    views = dict(stat=N.ident(paths["views"]),mount=mount_binding(paths["views"]),sha256=expected["views"],
                 use="hash only for exact partition identity; no projected view rows")
    for p,v in (*metadata.items(),*code.items()):
        require(A.stamp(p) == v["stat"], "Source/receipt drift during preflight")
    return dict(version=VERSION, scope="generated_fixture" if generated_manifest else "actual_national_metadata",
                generation=generated_generation or "national-metadata-20261223-v1", native=str(native), c0_path=str(c0_path),
                header_path=str(header_path), fixture_manifest=str(generated_manifest) if generated_manifest else None,
                root=str(root),root_identity=N.directory(root),root_mount=mount_binding(root,True),
                output_parent=str(output_parent),output_parent_mount=mount_binding(output_parent,True),
                sources=sources,partition_views=views,split_sha256=split,metadata=metadata,code=code,
                runtime=runtime(),limits=dict(N.LIMITS),columns=N.COLUMNS,keys=N.KEYS,
                cost_forecast=forecast(sources,views,metadata,code),
                actual_body_rows_read=False, actual_body_hashes_read=False, explicit_key_order_verified=False,
                source_chain="current inventory/input/partition receipts plus previously full-hashed C0 bindings; actual full rehash deferred to admitted execution",
                **CLOSED)


def preflight_actual(output_parent):
    return _preflight(A.NATIVE,C0,HEADER,output_parent)


def preflight_fixture(manifest, output_parent):
    p = Path(manifest).absolute()
    return _preflight(p.parent,p.parent/"c0.json",p.parent/"header.json",output_parent,p)


def disabled_admission(plan, output_name="national_metadata_actual_attempt"):
    return dict(version=VERSION,approved=False,approved_by="",scope=plan["scope"],plan=plan,
                cap=4096,output_name=output_name,acknowledged_limits=dict(N.LIMITS),
                metadata_rows_only=True,feature_access_authorized=False,raw_image_access_authorized=False)


def _admission(path, expected_sha):
    a,b = small_json(path)
    require(b["sha256"] == expected_sha,"Admission file identity mismatch")
    require(set(a)=={"version","approved","approved_by","scope","plan","cap","output_name","acknowledged_limits",
                     "metadata_rows_only","feature_access_authorized","raw_image_access_authorized"},"Unknown/missing admission fields")
    require(a["version"]==VERSION and a["approved"] is True and isinstance(a["approved_by"],str) and a["approved_by"].strip(),
            "Independent external metadata-only admission required")
    require(a["metadata_rows_only"] is True and a["feature_access_authorized"] is False and a["raw_image_access_authorized"] is False,
            "Image/feature access must remain closed")
    require(a["acknowledged_limits"]==N.LIMITS and R.integer(a["cap"],1,N.LIMITS["cap"]),"Finite limits/cap changed")
    name=a["output_name"]
    require(isinstance(name,str) and name not in (".","..") and Path(name).name==name and name,"Output must be one new directory name")
    old=a["plan"]
    require(a["scope"]==old["scope"] and a["scope"] in ("actual_national_metadata","generated_fixture"),"Unknown actual/generated scope")
    if a["scope"]=="actual_national_metadata":
        require(old["fixture_manifest"] is None and old["native"]==str(A.NATIVE) and old["c0_path"]==str(C0),"Actual scope cannot substitute fixture authority")
        now=preflight_actual(old["output_parent"])
    else:
        require(old["fixture_manifest"] is not None,"Generated authority missing")
        now=preflight_fixture(old["fixture_manifest"],old["output_parent"])
    require(now==old,"Preflight source/header/runtime/output binding changed")
    require(now["cost_forecast"]["fits_1800_second_attempt"],"Forecast exceeds finite attempt allowance")
    return a,b


class Output(N.Output):
    """Original publication/ownership, with additional admitted mount checks."""
    def __init__(self,path,plan,resume=False):
        self.plan=plan
        require(mount_binding(Path(path).parent,True)==plan['output_parent_mount'], 'Output parent changed before creation')
        super().__init__(path,resume)

    def check(self):
        require(mount_binding(self.parent,True)==self.plan["output_parent_mount"],"Admitted output parent mount changed")
        result=super().check()
        require(mount_id(self.fd)==self.plan["output_parent_mount"]["mount_id"],"Output opened on a different mount")
        require(mount_binding(self.plan["root"],True)==self.plan["root_mount"],"Input root mount changed")
        for value in (*self.plan["sources"].values(),self.plan["partition_views"]):
            require(mount_binding(value["stat"]["path"])==value["mount"] and N.ident(value["stat"]["path"])==value["stat"],
                    "Admitted input file/mount drift")
        return result


def verify_sources(plan,budget):
    """Full hashes are allowed only after external admission; never preflight."""
    for value in (*plan["metadata"].values(),*plan["code"].values()):
        require(N.hash_file(value["stat"]["path"],budget,2<<20)==value,"Source/receipt changed before body access")
    for value in (*plan["sources"].values(),plan["partition_views"]):
        observed=N.hash_file(value["stat"]["path"],budget,value["stat"]["bytes"])
        require(observed==dict(stat=value["stat"],sha256=value["sha256"]),"Metadata full-file identity mismatch")
    # Exact source-defined split: bytes of views followed by captures; additional
    # full reads are explicitly charged rather than hidden inside the forecast.
    h=hashlib.sha256()
    for value in (plan["partition_views"],plan["sources"]["captures"]):
        path=value["stat"]["path"];require(N.ident(path)==value["stat"],"Split source drift")
        with open(path,"rb") as f:
            st=os.fstat(f.fileno());require((st.st_dev,st.st_ino)==(value["stat"]["device"],value["stat"]["inode"]),"Split source open drift")
            for chunk in iter(lambda:f.read(1<<20),b""):
                budget.guard();h.update(chunk);budget.hash_bytes+=len(chunk)
        require(N.ident(path)==value["stat"],"Split source changed while hashing")
    require(h.hexdigest()==plan["split_sha256"],"Exact partition split hash mismatch")


def attempt_record(signature, number):
    return dict(attempt=number,signature=signature,resumed=number>1,
                checkpoint_validation_pending=True,source_verification_pending=True,**CLOSED)


def validate_end_report(value, signature, number, claim, scope):
    """Validate reporting domains, not authenticity against coordinated edits."""
    common={'status','completed_stages','costs','scope','actual_metadata_acquired',
            'attempt','signature','claim',*CLOSED}
    require(isinstance(value,dict),'Attempt end is not a report')
    status=value.get('status')
    require(status in ('complete','safe_checkpoint','failed_closed'),'Attempt end status changed')
    expected=common|({'error_type','error'} if status=='failed_closed' else set())
    require(set(value)==expected,'Attempt end report schema changed')
    require(type(value['attempt']) is int and value['attempt']==number
            and value['signature']==signature and value['claim']==claim,'Attempt end/claim correspondence changed')
    require(value['scope']==scope and value['actual_metadata_acquired'] is (scope=='actual_national_metadata')
            and all(type(value[k]) is type(v) and value[k]==v for k,v in CLOSED.items()),
            'Attempt end scope changed')
    stages=value['completed_stages']
    require(isinstance(stages,list) and len(stages)<=len(N.STAGES)
            and stages==list(N.STAGES[:len(stages)]),'Attempt end stages are not a valid prefix')
    require(status!='complete' or len(stages)==len(N.STAGES),'Attempt end complete status/stages disagree')
    require(status!='safe_checkpoint' or 0<len(stages)<len(N.STAGES),'Attempt end checkpoint status/stages disagree')
    if status=='failed_closed':
        # A failure may occur before any pass or after all stages at closure.
        require(isinstance(value['error_type'],str) and 0<len(value['error_type'])<=128
                and isinstance(value['error'],str) and len(value['error'])<=2048,'Attempt end error fields changed')
    costs=value['costs']
    require(isinstance(costs,dict) and set(costs)=={'wall_seconds','cpu_seconds','peak_rss_bytes','hash_bytes',
            'projected_compressed_bytes','projected_passes','io_delta'},'Attempt end cost schema changed')
    for name in ('wall_seconds','cpu_seconds'):
        v=costs[name]
        require(type(v) in (int,float) and v>=0 and (type(v) is int or math.isfinite(v)),
                'Attempt end time cost is not finite nonnegative')
    for name in ('peak_rss_bytes','hash_bytes','projected_compressed_bytes'):
        require(R.integer(costs[name]),'Attempt end byte cost is not a nonnegative integer')
    passes=costs['projected_passes'];io=costs['io_delta']
    require(isinstance(passes,dict) and set(passes)<=set(N.COLUMNS)
            and all(R.integer(v) for v in passes.values()),'Attempt end projected-pass costs changed')
    # Audit.io_counters returns these Linux counters, or {} if unavailable.
    require(isinstance(io,dict) and set(io)<={'rchar','wchar','syscr','syscw','read_bytes','write_bytes','cancelled_write_bytes'}
            and all(R.integer(v) for v in io.values()),'Attempt end process-I/O costs changed')


def prior_attempts(owner, signature, resume):
    """Validate the finite claim ledger before paying for another full hash."""
    observed={}; gap=False
    for number in range(1,N.LIMITS['attempts']+1):
        name=f'attempt_{number}.json';end=f'attempt_{number}_end.json'
        present=(owner.path/name).exists();ended=(owner.path/end).exists()
        require(not ended or present,'Attempt end has no corresponding claim; review required')
        if not present:
            gap=True
            continue
        require(not gap,'Noncontiguous attempt claims; review required')
        value,binding=owner.read(name,16<<10)
        require(value==attempt_record(signature,number),'Attempt claim content/binding changed')
        observed[number]=binding
        if ended:
            value,_=owner.read(end,64<<10)
            validate_end_report(value,signature,number,binding,owner.plan['scope'])
    require(not resume or observed,'Resume has no durable attempt claim; review required')
    require(resume or not observed,'Fresh generation contains prior attempt claims')
    return observed


def run_admitted(admission_path,admission_sha256,resume=False,stop_after=None):
    """Original N.compute/N.rows algorithm, source-qualified actual or fixture IO."""
    require(stop_after is None or stop_after in N.STAGES,"Invalid safe checkpoint")
    admission_path=Path(admission_path).absolute()
    # Include admission and repeated header checks in the attempt clock and
    # process I/O delta; the separate earlier review preflight is forecast too.
    budget=N.Budget(admission_path.parent)
    budget.guard()
    a,admission_binding=_admission(admission_path,admission_sha256)
    plan=a["plan"];budget.guard()
    available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    require(available>=ENTRY_HEADROOM,"Shared-gate entry requires 28 GiB available")
    out=Path(plan["output_parent"])/a["output_name"]
    owner=Output(out,plan,resume);budget.out=out;budget.owner=owner
    attempt=None;claim_binding=None;completed={}
    # Identity and transaction semantics are copied from the independently
    # accepted runner; numerical/selection/closure functions are called directly.
    try:
        signature=R.digest(dict(plan=plan,admission=admission_binding,cap=a["cap"],limits=N.LIMITS))
        expected_generation=dict(version=VERSION,signature=signature,binding=plan,admission=admission_binding,cap=a['cap'],limits=N.LIMITS,
                                 output_identity=owner.identity,parent_identity=owner.parent_identity,**CLOSED)
        if resume:
            generation,generation_binding=owner.read('generation.json',1<<20)
            require(generation==expected_generation,
                    'Generation/source/runtime/admission binding changed')
        else:
            generation_binding=owner.write('generation.json',expected_generation)
        claims=prior_attempts(owner,signature,resume)
        require(len(claims)<N.LIMITS['attempts'],'Bounded resume allowance exhausted')
        attempt=len(claims)+1
        # Claim the finite attempt before any full source hash or checkpoint
        # payload replay. A process death during verification consumes this slot.
        claim_binding=owner.write(f'attempt_{attempt}.json',attempt_record(signature,attempt),16<<10)
        verify_sources(plan,budget)
        previous=signature
        for stage in N.STAGES:
            path=owner.path/(stage+'.json');cp=owner.path/(stage+'.commit.json')
            if path.exists() or cp.exists():
                require(path.exists() and cp.exists(),'Uncommitted stage requires review')
                commit,_=owner.read(cp.name,16<<10);value,observed=owner.read(path.name,N.ROLE_BYTES[stage])
                require(commit==dict(previous=previous,payload=observed,signature=signature),'Checkpoint content/identity integrity failed')
                completed[stage]=value;previous=R.digest(commit)
            else:break
        remaining=N.STAGES[len(completed):]
        require(all(not (owner.path/(s+'.json')).exists() and not (owner.path/(s+'.commit.json')).exists() for s in remaining),'Noncontiguous checkpoints')
        for stage in remaining:
            budget.guard();value=N.compute(stage,completed,plan,budget,a['cap'])
            if stage=='summary':
                # Scope label only: preserve every denominator, key, selection,
                # unknown/protection and closure computation from frozen N.
                value=dict(value,actual_metadata_acquired=plan['scope']=='actual_national_metadata')
            budget.guard();payload=owner.write(stage+'.json',value,N.ROLE_BYTES[stage])
            commit=dict(previous=previous,payload=payload,signature=signature)
            owner.write(stage+'.commit.json',commit,16<<10);completed[stage]=value;previous=R.digest(commit)
            if stage==stop_after:break
        budget.guard()
        for value in (*plan['metadata'].values(),*plan['code'].values()):
            require(N.hash_file(value['stat']['path'],budget,2<<20)==value,'Source/receipt drift at closure')
        require(N.hash_file(admission_path,budget,2<<20)==admission_binding,'Admission changed during run')
        require(owner.read('generation.json',1<<20)==(expected_generation,generation_binding),'Generation changed during run')
        require(owner.read(f'attempt_{attempt}.json',16<<10)==(attempt_record(signature,attempt),claim_binding),
                'Attempt claim changed during run')
        result=dict(status='complete' if len(completed)==len(N.STAGES) else 'safe_checkpoint',completed_stages=list(completed),
                    costs=budget.costs(),scope=plan['scope'],actual_metadata_acquired=plan['scope']=='actual_national_metadata',
                    attempt=attempt,signature=signature,claim=claim_binding,**CLOSED)
        validate_end_report(result,signature,attempt,claim_binding,plan['scope'])
        owner.write(f'attempt_{attempt}_end.json',result,64<<10)
        return result
    except BaseException as error:
        try:
            name=f'attempt_{attempt}_end.json' if claim_binding is not None else 'preflight_failure.json'
            report=dict(status='failed_closed',error_type=type(error).__name__,error=str(error)[:2048],
                        completed_stages=list(completed),costs=budget.costs(),scope=plan['scope'],
                        actual_metadata_acquired=plan['scope']=='actual_national_metadata',attempt=attempt,
                        signature=signature,claim=claim_binding,**CLOSED)
            if claim_binding is not None:
                validate_end_report(report,signature,attempt,claim_binding,plan['scope'])
            owner.write(name,report,64<<10)
        except BaseException:pass
        raise
    finally:owner.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission',type=Path,required=True);parser.add_argument('--admission-sha256',required=True)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--stop-after',choices=N.STAGES)
    a=parser.parse_args()
    print(json.dumps(run_admitted(a.admission,a.admission_sha256,a.resume,a.stop_after)))


if __name__=='__main__':main()
