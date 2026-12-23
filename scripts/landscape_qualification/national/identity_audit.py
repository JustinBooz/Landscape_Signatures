"""Bounded metadata-only city identity/protection audit; never a feature admission.

Run through the repository memory gate. Full metadata-file hashes are checked
against the located receipts; only a deterministic city/source panel is joined.
No image, feature bank, score, model tensor or empirical outcome is opened.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import sqlite3
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

VERSION = "qualification_identity_panel_v1"
REPO = Path(__file__).resolve().parents[3]
GP = REPO / "graph_pipeline"
CITY = GP / "outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929"
NATIVE = GP / "outputs_v2_vitl_multilevel_axes_20261002"
RELEASE = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
BIEL = Path("/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle")
CATALOG = Path("/media/jubooz/EXTERNAL_2/representation_catalog_20261223/cities.sqlite")
# Hash of bundle/manifest.json, not metadata/partition.parquet. The latter's
# distinct 69ed47... hash is obtained from this verified manifest's file entry.
BIEL_MANIFEST_SHA = "0ec91e55bb26acf7d7abe948b0b815f372ee59e9e5471591da75bb58756b864c"
HOST_HEADROOM_BYTES = 24 << 30
IDENTITY_FIELDS = ("global_index", "image_uid", "embedding_file", "row_index_in_file", "sample_key", "image_type", "source")
TRACKS = ("fit", "selection", "calibration", "test")
STRATA = ("verified_sequence", "pair_only", "parent_only", "image_fallback")
COORD_BASES = ("own_manifest", "census", "pair_anchor", "missing")
ROW_ROLES = ("canonical", "duplicate_export")
SOURCE_NAMES = ("google", "mapillary_pano", "mapillary_pano_ch", "apple", "commons", "flickr", "mapillary_sequence", "mapillary_expansion")
PANO = re.compile(r"^(?:unified_|mlypanoch_)(.+)_(\d+_\d+|face\d+_face\d+)$")
SEQUENCE = re.compile(r"^unified_(\d+)_(\d+)_seq$")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stamp(path):
    p = Path(path)
    st = p.stat()
    return dict(path=str(p.absolute()), resolved=str(p.resolve()), bytes=st.st_size,
                mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns, device=st.st_dev, inode=st.st_ino)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def plain(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


class Audit:
    def __init__(self, out, batch_rows=8192, max_seconds=1800):
        self.out = Path(out)
        self.batch_rows = batch_rows
        self.max_seconds = max_seconds
        self.started = time.monotonic()
        self.files = {}
        self.costs = []
        self.errors = []
        self.hash_bytes = 0
        self.rchar_before = self.io_counters()

    @staticmethod
    def io_counters():
        try:
            return {k: int(v) for k, v in (line.split(":") for line in Path("/proc/self/io").read_text().splitlines())}
        except OSError:
            return {}

    def guard(self):
        if time.monotonic() - self.started > self.max_seconds:
            raise RuntimeError("bounded audit wall-time limit reached")
        mem = {line.split()[0].rstrip(":"): int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")}
        if mem["MemAvailable"] < HOST_HEADROOM_BYTES:
            raise RuntimeError("less than 24 GiB host memory headroom")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 << 30:
            raise RuntimeError("audit exceeded 2 GiB peak RSS")
        st = os.statvfs(self.out)
        if st.f_bavail * st.f_frsize < 40 << 30:
            raise RuntimeError("less than 40 GiB output-volume headroom")

    def bind(self, path, expected=None):
        path = Path(path).absolute()
        key = str(path)
        if key in self.files:
            rec = self.files[key]
            if stamp(path) != rec["stat"]:
                raise ValueError("source drift: " + key)
        else:
            self.guard()
            before = stamp(path)
            t0 = time.monotonic()
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block); self.hash_bytes += len(block); self.guard()
            if stamp(path) != before:
                raise ValueError("source changed while hashing: " + key)
            rec = dict(stat=before, sha256=h.hexdigest(), verification="fresh_full_file_sha256",
                       expected_sha256=expected, hash_seconds=time.monotonic()-t0)
            self.files[key] = rec
        if expected is not None and rec["sha256"] != expected:
            raise ValueError("source hash differs from existing receipt: " + key)
        return rec

    def read_json(self, path, expected=None):
        self.bind(path, expected)
        if Path(path).stat().st_size > 8 << 20:
            raise ValueError("metadata JSON exceeds 8 MiB bound")
        return json.loads(Path(path).read_text())

    def batches(self, path, columns, key=None, values=None):
        """Project columns; prune safely by footer ranges, filter before Python rows."""
        self.guard()
        before = stamp(path)
        if str(Path(path).absolute()) not in self.files:
            raise ValueError("unbound metadata source")
        if before != self.files[str(Path(path).absolute())]["stat"]:
            raise ValueError("source changed before projected read")
        t0 = time.monotonic(); scanned = kept = compressed = groups = 0
        pf = pq.ParquetFile(path)
        try:
            missing = set(columns)-set(pf.schema_arrow.names)
            if missing:
                raise ValueError("missing columns: " + repr(sorted(missing)))
            wanted = None if values is None else pa.array(sorted(values), type=pf.schema_arrow.field(key).type)
            key_index = pf.schema_arrow.get_field_index(key) if key else -1
            for rg in range(pf.metadata.num_row_groups):
                self.guard()
                if wanted is not None and not len(wanted):
                    break
                meta = pf.metadata.row_group(rg)
                if wanted is not None:
                    stats = meta.column(key_index).statistics
                    if stats and stats.has_min_max and not any(stats.min <= v <= stats.max for v in values):
                        continue
                groups += 1
                compressed += sum(meta.column(pf.schema_arrow.get_field_index(c)).total_compressed_size for c in columns)
                for batch in pf.iter_batches(batch_size=self.batch_rows, row_groups=[rg], columns=columns, use_threads=False):
                    self.guard(); scanned += batch.num_rows
                    if wanted is not None:
                        batch = batch.filter(pc.is_in(batch.column(batch.schema.get_field_index(key)), value_set=wanted))
                    kept += batch.num_rows
                    yield plain(batch.to_pylist())
        finally:
            pf.close()
            self.costs.append(dict(path=str(path), columns=columns, row_groups_read=groups,
                                   scanned_rows=scanned, returned_rows=kept,
                                   projected_compressed_bytes=compressed,
                                   seconds=time.monotonic()-t0))
        if stamp(path) != before:
            raise ValueError("source changed during projected read")

    def selected(self, path, columns, key, values):
        result = defaultdict(list)
        for batch in self.batches(path, columns, key, values):
            for row in batch:
                result[row[key]].append(row)
        return dict(result)

    def checkpoint(self, name, binding, work):
        path = self.out / (name + ".json")
        if path.exists():
            rec = json.loads(path.read_text())
            if rec.get("binding") != digest(binding) or digest(rec["data"]) != rec.get("data_sha256"):
                raise ValueError("changed or corrupt checkpoint: " + name)
            return rec["data"]
        data = plain(work())
        atomic_json(path, dict(binding=digest(binding), data_sha256=digest(data), data=data))
        return data


def panel_from_batches(batches, per_cohort=4):
    """Smallest seeded UID hashes within each city/source; no outcome selection."""
    if not 1 <= per_cohort <= 8:
        raise ValueError("per-cohort count must be 1..8")
    counts = Counter(); chosen = defaultdict(list)
    for batch in batches:
        for row in batch:
            city, source, uid = row["city"], row["source"], row["image_uid"]
            if city not in ("biel", "zurich") or source not in SOURCE_NAMES or not uid:
                raise ValueError("unknown candidate city/source/UID")
            cohort = (city, source); counts[cohort] += 1
            rank = digest([VERSION, "panel", uid])
            chosen[cohort].append((rank, row["global_index"], row))
            chosen[cohort].sort(key=lambda x: x[:2])
            del chosen[cohort][per_cohort:]
    rows = [r for c in sorted(chosen) for _, _, r in chosen[c]]
    if len({r["global_index"] for r in rows}) != len(rows) or len({r["image_uid"] for r in rows}) != len(rows):
        raise ValueError("panel duplicates native identities")
    if {r["city"] for r in rows} != {"biel", "zurich"}:
        raise ValueError("panel does not cover both declared cities")
    return dict(rows=rows, counts=[dict(city=c, source=s, rows=n) for (c,s),n in sorted(counts.items())],
                selection="smallest SHA256([version,'panel',image_uid]) per city/source; global_index tie-break",
                per_cohort=per_cohort, represents="engineering identity/protection panel; not a statistical sample")


def one(mapping, key, label, errors):
    rows = mapping.get(key, mapping.get(str(key), []))
    if len(rows) != 1:
        errors.append(dict(kind="nonunique_or_missing_join", table=label, key=key, rows=len(rows)))
        return None
    return rows[0]


def compare_fields(a, b, fields, label, errors):
    for key in fields:
        if key not in a or key not in b or a[key] != b[key]:
            errors.append(dict(kind="identity_mismatch", table=label, global_index=a.get("global_index"),
                               field=key, expected=a.get(key), observed=b.get(key)))


def enum_value(value, labels, name):
    """Never let a negative sentinel alias a valid Python tuple position."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(labels):
        raise ValueError(f"unknown {name} code {value!r}; membership remains unknown_closed")
    return labels[value]


def validate_enums(row, table):
    fields = {"source_code": SOURCE_NAMES, "capture_track": TRACKS,
              "identity_stratum": STRATA, "coord_basis": COORD_BASES,
              "row_role": ROW_ROLES}
    for key, labels in fields.items():
        if key in row:
            enum_value(row[key], labels, table + "." + key)


def source_groups(row):
    """Same semantic parser/digest as cloud/biel/collection.py, narrowly reused."""
    source, key, typ = row["source"], row["sample_key"], row["image_type"]
    provider = "mapillary" if source.startswith("mapillary_") else source
    seq, pano = SEQUENCE.fullmatch(key), PANO.fullmatch(key)
    if seq:
        if typ not in ("img1", "img2"):
            raise ValueError("invalid sequence image type")
        provider_id, view = seq.group(1 if typ == "img1" else 2), "img"
    elif pano:
        if typ not in ("img1", "img2"):
            raise ValueError("invalid panorama image type")
        provider_id, view = pano.group(1), pano.group(2) + "." + typ
    elif typ == "img":
        provider_id, view = key, "img"
    else:
        raise ValueError("unrecognized source identity")
    return dict(provider=provider, source_capture_group=digest([provider,provider_id]),
                source_view_group=digest([provider,provider_id,view]))


def match_biel(batches, observations):
    """Retain all direct, recorded-component and geographic protection metadata.

    Matches are metadata exposure, never independent-repeat labels. The second
    invocation can expand already found capture components/recorded groups.
    """
    indexes = {k: defaultdict(set) for k in ("native_global_index", "pixel_sha256", "source_capture_group",
                                           "source_view_group", "recorded_sequence_group", "capture_component", "block")}
    for i, row in enumerate(observations):
        for k in indexes:
            vals = row.get("biel_match_keys", {}).get(k, [])
            for value in vals:
                if value is not None and value != "" and value != -1:
                    indexes[k][value].add(i)
    matches = [dict(matched_rows=0, split_counts=Counter(), identity_split_counts=Counter(),
                    geographic_block_split_counts=Counter(), match_field_counts=Counter(),
                    capture_components=set(), examples=[]) for _ in observations]
    for batch in batches:
        for row in batch:
            targets = defaultdict(list)
            for key, lookup in indexes.items():
                for i in lookup.get(row.get(key), ()):
                    targets[i].append(key)
            for i, reasons in targets.items():
                record = dict(row, match_fields=sorted(reasons))
                if row["split"] not in ("train","val","test","excluded") or row["block_m"] != 500 or row["global_index"] != row["student_row_id"]:
                    raise ValueError("unknown Biel split, block or local identity semantics")
                summary=matches[i];summary["matched_rows"]+=1
                summary["split_counts"][row["split"]]+=1
                summary["match_field_counts"].update(reasons)
                if set(reasons)-{"block"}:
                    summary["identity_split_counts"][row["split"]]+=1
                    if row["capture_component"]:
                        summary["capture_components"].add(row["capture_component"])
                        if len(summary["capture_components"])>4096:
                            raise ValueError("Biel component expansion exceeds bounded panel contract")
                if "block" in reasons:
                    summary["geographic_block_split_counts"][row["split"]]+=1
                # Full counts determine protection. Examples are explicitly bounded.
                summary["examples"].append(record)
                summary["examples"].sort(key=lambda x:x["observation_id"])
                del summary["examples"][16:]
    for summary in matches:
        summary["capture_components"]=sorted(summary["capture_components"])
        summary["examples_complete"]=summary["matched_rows"]<=16
    return matches


def load_sources(audit, catalog, city, native, release, biel):
    inv = audit.read_json(native/"receipts/inventory.done.json")
    par = audit.read_json(native/"receipts/partitions.done.json")
    inputs = audit.read_json(native/"inputs.json", inv["inputs"])
    sel = audit.read_json(city/"selection_receipt.json")
    bman = audit.read_json(biel/"manifest.json", BIEL_MANIFEST_SHA)
    if not sel.get("complete") or not sel.get("selected"):
        raise ValueError("city candidate selection is incomplete")
    paths = dict(catalog=Path(catalog), candidates=city/"candidates.parquet",
                 manifest=Path(inputs["manifest"]["path"]), rows=native/"rows.parquet",
                 captures=native/"captures_partition.parquet", groups=native/"groups_partition.parquet",
                 views=native/"views.parquet", biel=biel/"metadata/partition.parquet")
    audit.bind(paths["catalog"])
    audit.bind(paths["candidates"], sel["candidates_sha256"])
    audit.bind(paths["manifest"], inputs["manifest"]["sha256"])
    for key in ("rows", "captures", "groups", "views"):
        receipt = inv if key == "rows" else par
        expected = receipt["products"][str(paths[key].resolve())]["sha256"]
        audit.bind(paths[key], expected)
    audit.bind(paths["biel"], bman["files"]["metadata/partition.parquet"]["sha256"])
    # Bind interpretation code; this audit does not claim model/exposure qualification.
    for p in [Path(__file__), REPO/"scripts/representation_catalog/catalog.py",
              REPO/"scripts/cloud/biel/collection.py", REPO/"scripts/cloud/biel/common.py",
              GP/"explanatory_axes/multilevel/schema.py", GP/"explanatory_axes/multilevel/config.py"]:
        audit.bind(p)
    return paths, sel, par["split_sha256"]


def catalog_panel(audit, path, city, selected):
    rows = []
    with sqlite3.connect(Path(path).as_uri()+"?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON"); db.execute("PRAGMA cache_size=-8192")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        if meta != dict(schema="representation_catalog_v1", source=str(city.resolve()), identity_namespace="national_native_global_index"):
            raise ValueError("catalogue generation or namespace differs")
        for target in selected:
            record = db.execute("SELECT global_index,image_uid,embedding_file,array_row,source,payload FROM images WHERE global_index=?", (target["global_index"],)).fetchone()
            if record is None:
                audit.errors.append(dict(kind="missing_catalogue_row", global_index=target["global_index"])); continue
            row = json.loads(record[-1])
            compare_fields(dict(zip(("global_index","image_uid","embedding_file","array_row","source"), record[:-1])), row,
                           ("global_index","image_uid","embedding_file","array_row","source"), "catalogue_payload", audit.errors)
            compare_fields(target,row,("global_index","image_uid","source"),"candidate_catalogue",audit.errors)
            name=Path(row["embedding_file"])
            if name.name != row["embedding_file"] or name.suffix != ".pt":
                raise ValueError("unsafe embedding basename")
            side=city/"store"/(name.stem+".sidecar.parquet"); receipt=city/"store"/(name.stem+".receipt.json")
            rr=audit.read_json(receipt,row["source_receipt_sha256"])
            audit.bind(side,row["source_sidecar_sha256"])
            if (rr.get("schema") != "scene_graph_v2_20260928" or not rr.get("complete") or rr.get("sidecar_sha256") != row["source_sidecar_sha256"]):
                raise ValueError("source receipt disagrees with catalogue")
            checked=audit.selected(side,[*IDENTITY_FIELDS,"array_row","status","pixel_sha256","E_bits_hex"],"array_row",{row["array_row"]})
            original=one(checked,row["array_row"],"compact_sidecar",audit.errors)
            if original:
                compare_fields(row,original,(*IDENTITY_FIELDS,"array_row","status","pixel_sha256","E_bits_hex"),"compact_sidecar",audit.errors)
            camera=json.loads(row["camera_json"])
            keep={k:row[k] for k in (*IDENTITY_FIELDS,"array_row","status","pixel_sha256","E_bits_hex","E","U","C","support_patches","place")}
            keep.update(city=target["city"],camera_metadata=dict(crop_hfov_deg=camera.get("crop_hfov_deg"),fov_src=camera.get("fov_src"),gravity_source=camera.get("gravity_source")),orientation_status="global_crop_azimuth_not_qualified")
            rows.append(keep)
    return rows


def run(audit, per_cohort, catalog=CATALOG, city=CITY, native=NATIVE, release=RELEASE, biel=BIEL):
    paths, sel, split_sha = load_sources(audit, catalog, city, native, release, biel)
    binding = dict(version=VERSION, per_cohort=per_cohort,
                   files={k:v["sha256"] for k,v in audit.files.items()})
    panel = audit.checkpoint("01_panel",binding,lambda:panel_from_batches(audit.batches(paths["candidates"],["global_index","image_uid","city","source"]),per_cohort))
    expected={(c,s):n for c,spec in sel["cities"].items() for s,n in spec["sources"].items()}
    actual={(r["city"],r["source"]):r["rows"] for r in panel["counts"]}
    if actual != expected or sum(actual.values()) != sel["selected"]:
        raise ValueError("candidate cohort counts disagree with selection receipt")
    # Selected sidecars are checked every run, including completed-checkpoint resumes.
    observations=catalog_panel(audit,paths["catalog"],city,panel["rows"])
    ids={r["global_index"] for r in observations}
    def selected_stage(name,key,cols,field,want):
        return audit.checkpoint(name,dict(binding=binding,values=sorted(want),columns=cols),lambda:audit.selected(paths[key],cols,field,want))
    manifests=selected_stage("02_native_manifest","manifest",[*IDENTITY_FIELDS,"lv95_easting","lv95_northing","capture_date","spatial_split"],"global_index",ids)
    rows=selected_stage("03_native_rows","rows",["global_index","capture_id","canonical_row","row_role","source_code","pair_role","retained_bits","usable_bits","zero_code_bits","n_usable","support_status","legacy_split"],"global_index",ids)
    capture_ids=set()
    for obs in observations:
        gi=obs["global_index"]; m=one(manifests,gi,"native_manifest",audit.errors); r=one(rows,gi,"native_rows",audit.errors)
        obs["native_manifest"]=m; obs["native_row"]=r
        if m: compare_fields(obs,m,IDENTITY_FIELDS,"native_manifest",audit.errors)
        if r:
            validate_enums(r,"native_rows")
            capture_ids.add(r["capture_id"])
            if enum_value(r["source_code"],SOURCE_NAMES,"source_code") != obs["source"]:
                audit.errors.append(dict(kind="source_code_mismatch",global_index=gi))
            if int(obs["E_bits_hex"],16) != r["retained_bits"]:
                audit.errors.append(dict(kind="retained_support_mismatch",global_index=gi))
    captures=selected_stage("04_capture_partition","captures",["capture_id","capture_key","group_id","identity_stratum","sequence_id","creator_id","capture_track","development_only","capture_e","capture_n","coord_basis","date_resolution","date_basis","season","year","census_captured_at","capture_supported","panel_photo"],"capture_id",capture_ids)
    group_ids=set()
    for obs in observations:
        row=obs["native_row"]; cap=one(captures,row["capture_id"],"captures_partition",audit.errors) if row else None; obs["capture"]=cap
        if cap:
            validate_enums(cap,"captures_partition")
            group_ids.add(cap["group_id"])
    groups=selected_stage("05_group_partition","groups",["group_id","group_key","capture_track","identity_stratum","development_only","n_captures","n_sequences"],"group_id",group_ids)
    views=selected_stage("06_supported_views","views",["global_index","capture_id","group_id","capture_track","usable_bits","n_usable","development_only"],"global_index",ids)
    for obs in observations:
        cap,row=obs["capture"],obs["native_row"]; gi=obs["global_index"]
        group=one(groups,cap["group_id"],"groups_partition",audit.errors) if cap else None;obs["dependence"]=group
        if group:validate_enums(group,"groups_partition")
        if cap and group and cap["capture_track"] != group["capture_track"]:
            audit.errors.append(dict(kind="capture_group_track_mismatch",global_index=gi))
        vv=views.get(gi,views.get(str(gi),[]));obs["supported_views"]=vv
        if row and row["row_role"]==0 and row["n_usable"]>0:
            v=one(views,gi,"supported_views",audit.errors)
            if v and cap:
                validate_enums(v,"supported_views")
                compare_fields(cap,v,("capture_id","group_id","capture_track","development_only"),"capture_view",audit.errors)
                compare_fields(row,v,("usable_bits","n_usable"),"row_view",audit.errors)
        elif vv:
            audit.errors.append(dict(kind="unexpected_supported_view",global_index=gi))
        keys=dict(native_global_index=[gi],pixel_sha256=[obs["pixel_sha256"]],capture_component=[],recorded_sequence_group=[],block=[])
        try:
            sk=source_groups(obs);keys.update(source_capture_group=[sk["source_capture_group"]],source_view_group=[sk["source_view_group"]])
            if cap and cap["sequence_id"]:
                keys["recorded_sequence_group"]=[digest([sk["provider"],cap["sequence_id"]])]
        except ValueError as exc:
            obs["source_identity_unknown"]=str(exc)
        if obs["native_manifest"]:
            e,n=(obs["native_manifest"][k] for k in ("lv95_easting","lv95_northing"))
            if e is not None and n is not None:
                keys["block"]=[f"{math.floor(e/500)}:{math.floor(n/500)}"]
        obs["biel_match_keys"]=keys
    bcols=["observation_id","native_global_index","global_index","student_row_id","provider","pixel_sha256","source_capture_group","source_view_group","recorded_sequence_group","capture_component","block","split","split_exclusion_reason","sequence_known","block_m"]
    def biel_pass():
        return match_biel(audit.batches(paths["biel"],bcols),observations)
    matched=audit.checkpoint("07_biel_direct",dict(binding=binding,observations=observations),biel_pass)
    for obs,matches in zip(observations,matched):
        # Existing capture components already close the recorded identity union.
        # Geographic neighbours never manufacture identity relationships.
        obs["biel_match_keys"]["capture_component"].extend(matches["capture_components"])
        for key in obs["biel_match_keys"]:obs["biel_match_keys"][key]=sorted(set(obs["biel_match_keys"][key]))
    matched=audit.checkpoint("08_biel_components",dict(binding=binding,observations=observations),biel_pass)
    for obs,matches in zip(observations,matched):
        obs["biel_memberships"]=matches
        cap=obs["capture"]
        track=enum_value(cap["capture_track"],TRACKS,"capture_track") if cap else "unknown_closed"
        obs["protection"]=dict(native_track=track,
            native_test_or_local_extension_test=track=="test",
            biel_identity_test=matches["identity_split_counts"].get("test",0)>0,
            biel_geographic_test_block=matches["geographic_block_split_counts"].get("test",0)>0,
            biel_splits=sorted(matches["split_counts"]),
            feature_access_authorized=False,
            reason="metadata audit only; all empirical/protected access remains closed")
        obs["capture_independence_qualified"]=False;obs["repeat_place_qualified"]=False;obs["training_exposure_qualified"]=False
    for path,rec in audit.files.items():
        if stamp(path)!=rec["stat"]:raise ValueError("source changed before audit closure: "+path)
    rusage=resource.getrusage(resource.RUSAGE_SELF);io=audit.io_counters()
    result=dict(version=VERSION,status="panel_identity_checks_passed" if not audit.errors else "panel_identity_discrepancies",
        empirical_contract_qualified=False,gate_B_complete=False,population="deterministic metadata panel only",
        panel=panel,observations=observations,errors=audit.errors,split_sha256=split_sha,
        source_bindings=audit.files,costs=dict(wall_seconds=time.monotonic()-audit.started,
        cpu_user_seconds=rusage.ru_utime,cpu_system_seconds=rusage.ru_stime,peak_rss_bytes=rusage.ru_maxrss*1024,
        full_hash_bytes=audit.hash_bytes,projected_reads=audit.costs,
        process_io_delta={k:io[k]-audit.rchar_before.get(k,0) for k in io}),
        limits=dict(cpu_threads=1,batch_rows=audit.batch_rows,rss_stop_bytes=2<<30,host_headroom_bytes=HOST_HEADROOM_BYTES,disk_floor_bytes=40<<30,max_seconds=audit.max_seconds),
        next="Review discrepancies/protections and schema independently; then propose a bounded full-city metadata join. No repeat, exposure or feature contract admission follows from this panel.")
    atomic_json(audit.out/"audit.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--per-cohort",type=int,default=4);p.add_argument("--batch-rows",type=int,default=8192);p.add_argument("--max-seconds",type=int,default=1800);a=p.parse_args()
    if not 1<=a.batch_rows<=16384 or not 60<=a.max_seconds<=3600:raise ValueError("invalid bounded resource arguments")
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.out.resolve().is_relative_to(Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C0_join")):
        raise ValueError("audit output must be inside its assigned C0_join directory")
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    with (a.out/"audit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit=Audit(a.out,a.batch_rows,a.max_seconds)
        try:
            result=run(audit,a.per_cohort)
        except Exception as exc:
            atomic_json(a.out/"failure.json",dict(status="failed_closed",error=type(exc).__name__+": "+str(exc),source_bindings=audit.files,errors=audit.errors,costs=audit.costs))
            raise
    print(json.dumps(dict(status=result["status"],rows=len(result["observations"]),errors=len(result["errors"]),empirical_contract_qualified=False,wall_seconds=result["costs"]["wall_seconds"],peak_rss_bytes=result["costs"]["peak_rss_bytes"])))


if __name__=="__main__":
    main()
