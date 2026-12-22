#!/usr/bin/env python3
"""Exact, bounded national-model context for a supplied human-study site list.

This does not select sites, fit a model, download photographs, or scan national
scores. Capture IDs are resolved to their modulo-256 score shard and exact row.
Prepared municipality/environment records are read only for requested 50k-ID
blocks. Raw fields and missingness are retained; no nearest-location fallback.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
RELEASE = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
SHARDS = RELEASE / "trials/_release_scores" / MODEL / "captures"
PREPARED = Path("/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1")
OPTIONS = Path("/media/jubooz/EXTERNAL_3/human_study_options_20261009")
MANIFEST = ROOT / "graph_pipeline/outputs_v2_vitl/manifest.parquet"
AXES = RELEASE / "production/axes" / MODEL / "axes.npz"
BOUNDARY = Path("/media/jubooz/DISK_2/proxy_data/bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip")
RADII = (512, 1024, 2048)
SCHEMA = "human-study-reselection-context-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(clean(value), handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def write_array(path, value):
    with path.with_suffix(path.suffix + ".tmp").open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
        handle.flush(); os.fsync(handle.fileno())
    path.with_suffix(path.suffix + ".tmp").replace(path)


def file_record(path, *, full=True):
    path = Path(path)
    before = path.stat()
    record = dict(path=str(path), resolved_path=str(path.resolve()),
                  bytes=before.st_size, mtime_ns=before.st_mtime_ns)
    if full:
        record["sha256"] = sha(path)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"Input changed while identifying it: {path}")
    return record


def json_input(path):
    binding = file_record(path)
    value = json.loads(Path(path).read_text())
    require(sha(path) == binding["sha256"], f"Receipt changed while reading: {path}")
    return value, binding


def validate_ids(values):
    require(isinstance(values, list) and bool(values), "IDs must be a nonempty JSON list")
    require(all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 9_945_391
                for v in values), "Every capture ID must be an integer in the national canonical ledger")
    require(len(set(values)) == len(values), "Duplicate capture IDs are not separate sites")
    # An operational guard against accidentally supplying an entire population;
    # it is not an eligibility rule or a scientific sample-size limit.
    require(len(values) <= 1024, "This selected-site adapter accepts at most 1,024 IDs per invocation")
    return values


def keyed(records, ids, label):
    result = {}
    for record in records:
        cid = int(record["capture_id"])
        require(cid not in result, f"Duplicate identity in {label}: {cid}")
        result[cid] = record
    require(set(result) == set(ids), f"Missing or additional identities in {label}")
    return result


def selected_parts(directory, ids, receipt, digits):
    """Check declared part hashes and select exact IDs, retaining every field."""
    expected = {Path(r["path"]).name: r for r in receipt["outputs"]}
    groups = defaultdict(list)
    for cid in ids:
        groups[cid // 50000].append(cid)
    rows, bindings = [], []
    for block, wanted in sorted(groups.items()):
        path = directory / f"part-{block:0{digits}d}.parquet"
        require(path.name in expected, f"Part absent from verified receipt: {path}")
        binding = file_record(path)
        require(binding["sha256"] == expected[path.name]["sha256"],
                f"Metadata part differs from its completion receipt: {path}")
        table = pq.read_table(path, filters=[("capture_id", "in", wanted)], use_threads=False)
        part_rows = table.to_pylist()
        keyed(part_rows, wanted, str(path))
        require(all(int(r["capture_id"]) // 50000 == block for r in part_rows), "Wrong metadata block")
        require(path.stat().st_mtime_ns == binding["mtime_ns"] and path.stat().st_size == binding["bytes"],
                f"Metadata changed during read: {path}")
        rows.extend(part_rows); bindings.append(binding)
    return keyed(rows, ids, str(directory)), bindings


def sampled_identity(path, expected):
    """Validate actual score-copy bytes using the producer's 64-block recipe.

    Historical receipts may name an earlier mount. The actual read path must
    match basename, byte count, mtime and sampled digest; no path-only trust.
    This is sampled verification, explicitly not a complete file hash.
    """
    binding = file_record(path, full=False)
    require(Path(expected["path"]).name == Path(path).name, "Score receipt filename mismatch")
    require(binding["bytes"] == expected["bytes"], "Score receipt size mismatch")
    require(binding["mtime_ns"] == expected["mtime_ns"], "Score receipt mtime mismatch")
    require(bool(expected.get("sampled_sha256")), "Score receipt has no sampled digest")
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for offset in np.linspace(0, max(0, binding["bytes"] - (1 << 20)), 64).astype(np.int64):
            handle.seek(int(offset)); h.update(handle.read(1 << 20))
    require(h.hexdigest() == expected["sampled_sha256"], "Score receipt sampled bytes mismatch")
    require(Path(path).stat().st_mtime_ns == binding["mtime_ns"], "Score file changed during verification")
    binding.update(sampled_sha256=h.hexdigest(), producer_record=expected,
                   verification="size, mtime and producer 64 x 1 MiB sampled SHA256; not full-file SHA256")
    return binding


def exact_profiles(ids, scores_receipt):
    profile = np.empty((len(ids), 2112), np.float32)
    wanted = np.asarray(ids, np.int64)
    declared = {Path(p).name for p in scores_receipt["capture_shards"]}
    bindings, row_locations = [], {}
    for shard in sorted(set(wanted % 256)):
        path = SHARDS / f"captures_{shard:03d}.npz"
        require(path.name in declared, "Score shard absent from frozen release receipt")
        receipt, receipt_binding = json_input(path.with_suffix(".json"))
        npz_binding = sampled_identity(path, receipt["file"])
        output_rows = np.flatnonzero(wanted % 256 == shard)
        with np.load(path, allow_pickle=False) as z:
            shard_ids = z["capture_id"]
            require(shard_ids.dtype == np.int64 and np.all(np.diff(shard_ids) > 0), "Invalid shard ID order")
            require(np.all(shard_ids % 256 == shard), "Invalid shard modulo assignment")
            positions = np.searchsorted(shard_ids, wanted[output_rows])
            require(np.all(positions < len(shard_ids)), "Requested capture lacks frozen score")
            require(np.array_equal(shard_ids[positions], wanted[output_rows]), "Requested capture lacks exact score ID")
            mean_path = Path(str(z["mean_path"]))
            expected = [a for a in receipt["arrays"] if Path(a["path"]).name == mean_path.name]
            require(len(expected) == 1, "Ambiguous mean-array receipt")
            mean_binding = sampled_identity(mean_path, expected[0])
            means = np.load(mean_path, mmap_mode="r", allow_pickle=False)
            require(means.shape == (len(shard_ids), 2112) and means.dtype == np.float32,
                    "Unexpected frozen score shape or precision")
            profile[output_rows] = means[positions]
            for output_row, position in zip(output_rows, positions):
                row_locations[int(wanted[output_row])] = dict(shard=int(shard), shard_row=int(position),
                    output_row=int(output_row), n_supported_views=int(z["n_views"][position]))
            del means
            require(mean_path.stat().st_mtime_ns == mean_binding["mtime_ns"], "Score input changed during read")
        bindings.append(dict(receipt=receipt_binding, shard=npz_binding, mean=mean_binding))
    require(np.isfinite(profile).all(), "Nonfinite frozen score; no imputation permitted")
    return profile, row_locations, bindings


def configuration(profile, scene_v, scene_mean):
    require(scene_v.shape == (2112, 2112) and scene_mean.shape == (2112,), "Unexpected axes shape")
    # Scores = (theta - scene_mean) @ scene_V. Include the intercept for actual
    # configuration coordinates (it cancels only in pairwise distances).
    return np.asarray(profile, np.float64) @ np.asarray(scene_v[2048:, :].T, np.float64) + scene_mean[2048:]


def environment_summary(raw):
    """Readable measurement names, retaining all raw fields separately."""
    mapping = dict(building_cover="building_union_cover_fraction_estimate",
        building_cover_lower="building_union_cover_fraction_lower", building_cover_upper="building_union_cover_fraction_upper",
        known_building_period_share="building_known_period_record_area_share_estimate",
        mean_building_footprint_m2="building_full_record_area_mean_m2_centre_allocation",
        forest_cover="forest_cover_fraction_estimate", water_cover="water_cover_fraction_estimate",
        road_m_per_ha="road_source_group_union_length_m_per_ha_estimate",
        path_m_per_ha="path_source_group_union_length_m_per_ha_estimate",
        land_use_entropy="landuse_AS72_entropy", agriculture_fraction="landuse_agriculture_point_fraction",
        settlement_fraction="landuse_settlement_point_fraction", sealed_fraction="sealed_point_fraction",
        land_use_support="landuse_point_support_fraction", ndvi="ndvi_mean",
        ndvi_support="ndvi_valid_area_fraction_pixel_centre_estimate", elevation_m="terrain_elevation_mean_m",
        relief_lower_m="terrain_relief_p95_p05_lower_m", relief_upper_m="terrain_relief_p95_p05_upper_m",
        terrain_support="terrain_valid_area_fraction_pixel_centre_estimate",
        population_per_ha="population_BBTOT_reported_density_per_ha_cell_centre_estimate")
    out = {label: raw.get(field) for label, field in mapping.items()}
    known = raw.get("building_known_period_record_area_share_estimate")
    pieces = [raw.get(f"building_period_{p}_record_area_share_estimate") for p in (8011, 8012)]
    valid = known is not None and np.isfinite(known) and known > 0 and all(v is not None and np.isfinite(v) for v in pieces)
    out["pre1946_share_among_known_period_record_area"] = sum(pieces) / known if valid else None
    out["interpretation"] = "Current prepared neighborhood measurements at stated radius; missing remains missing; not historical change or field-access certification"
    return clean(out)


def border_measurements(geometry, xy):
    import shapely
    points = shapely.points(np.asarray(xy, np.float64))
    inside = shapely.contains(geometry, points)
    distance = shapely.distance(points, geometry.boundary) * np.where(inside, 1., -1.)
    return [dict(inside_switzerland=bool(ok), exact_G1_signed_border_distance_m=float(d),
                 whole_1024m_window_inside=bool(ok and d >= 1024.),
                 windows_inside={str(r): bool(ok and d >= r) for r in RADII},
                 qualification="Exact distance to generalized BFS G1 2025 national polygon; generalization uncertainty remains")
            for ok, d in zip(inside, distance)]


def exact_boundary(locations, ids):
    import shapely
    archive_binding = file_record(BOUNDARY)
    with zipfile.ZipFile(BOUNDARY) as archive:
        members = [name for name in archive.namelist()
                   if "G1 20250101/Country_G1_20250101_2056.geojson" in name]
        require(len(members) == 1, "Ambiguous generalized national boundary source")
        raw = archive.read(members[0]); source = json.loads(raw)
    geometry = shapely.union_all([shapely.from_geojson(json.dumps(f["geometry"])) for f in source["features"]])
    require(not geometry.is_empty and geometry.is_valid, "Invalid generalized national boundary")
    rows = border_measurements(geometry, [[locations[c]["capture_e"], locations[c]["capture_n"]] for c in ids])
    return dict(zip(ids, rows)), dict(archive=archive_binding, member=members[0],
                                    geojson_sha256=hashlib.sha256(raw).hexdigest(), coordinate_system="EPSG:2056")


def run(ids_file, out):
    began = time.time()
    supplied, ids_binding = json_input(ids_file)
    ids = validate_ids(supplied)
    if (out / "CONTEXT.json").exists():
        old = json.loads((out / "CONTEXT.json").read_text())
        require(old.get("capture_ids") == ids and old.get("model") == MODEL,
                "Output directory belongs to different IDs/model; use a new directory")
    freeze, freeze_binding = json_input(RELEASE / "release/freeze.json")
    scores, scores_binding = json_input(RELEASE / "release/scores.json")
    require(freeze["primary"] == MODEL and scores["model"] == MODEL and scores["axes"] == 2112,
            "Wrong frozen national model")
    bundle, bundle_binding = json_input(PREPARED / "verified_bundle/DONE.json")
    require(bundle["rows"] == 9_945_391 and all(r in bundle["radii"] for r in RADII),
            "Wrong prepared metadata population or radii")
    canonical_receipt, canonical_receipt_binding = json_input(PREPARED / "verified_bundle/captures.json")
    canonical, canonical_parts = selected_parts(PREPARED / "captures", ids, canonical_receipt, 5)
    location_path = RELEASE / "release/places/capture_locations.parquet"
    location_binding = file_record(location_path, full=False)
    locations = keyed(pq.read_table(location_path, filters=[("capture_id", "in", ids)],
                                  use_threads=False).to_pylist(), ids, "frozen supported locations")
    borders, boundary_binding = exact_boundary(locations, ids)
    environmental, environmental_bindings = {}, {}
    for radius in RADII:
        directory = OPTIONS / f"metadata_r{radius}"
        inputs, input_binding = json_input(directory / "INPUTS.json")
        done, done_binding = json_input(directory / "DONE.json")
        require(inputs["radius"] == radius and done["radius"] == radius, "Environment radius mismatch")
        require(inputs["bundle_receipt_sha256"] == bundle_binding["sha256"], "Environment binds a different verified metadata bundle")
        require(done["inputs_sha256"] == input_binding["sha256"], "Environment completion does not bind its inputs")
        rows, parts = selected_parts(directory, ids, done, 6)
        require(all(record["radius_m"] == radius for record in rows.values()), "Prepared environmental row radius mismatch")
        environmental[radius] = rows
        environmental_bindings[radius] = dict(inputs=input_binding, completion=done_binding, selected_parts=parts,
                                              declared_columns=inputs["columns"])
    for cid in ids:
        for record in [canonical[cid]] + [environmental[r][cid] for r in RADII]:
            for coordinate in ("capture_e", "capture_n"):
                require(record[coordinate] == locations[cid][coordinate], f"Exact coordinate mismatch for {cid}")
        require(canonical[cid]["capture_supported"] and locations[cid]["capture_supported"], "Unsupported capture supplied")
    profile, score_rows, score_bindings = exact_profiles(ids, scores)
    axes_binding = file_record(AXES)
    with np.load(AXES, allow_pickle=False) as z:
        config = configuration(profile, z["scene_V"], z["scene_mean"])
    require(np.isfinite(config).all(), "Nonfinite configuration coordinates")
    views_path = RELEASE / "views.parquet"
    views_binding = file_record(views_path, full=False)
    views = pq.read_table(views_path, columns=["capture_id", "global_index", "view_in_capture", "n_usable", "usable_bits"],
                          filters=[("capture_id", "in", ids)], use_threads=False).to_pylist()
    gids = [int(v["global_index"]) for v in views]
    require(len(gids) == len(set(gids)), "Duplicate supported view global identity")
    manifest_binding = file_record(MANIFEST, full=False)
    fields = ["global_index", "image_uid", "source", "embedding_file", "sample_key", "image_type", "suffix",
              "crop_version", "pano_id", "lat", "lon", "capture_date", "fov", "camera_type", "mapillary_image_id"]
    frames = pq.read_table(MANIFEST, columns=fields, filters=[("global_index", "in", gids)], use_threads=False).to_pylist()
    manifest_rows = {int(f["global_index"]): f for f in frames}
    require(len(manifest_rows) == len(frames) and set(manifest_rows) == set(gids), "Canonical manifest identity mismatch")
    by_capture = defaultdict(list)
    for v in views:
        gid = int(v["global_index"]); merged = dict(manifest_rows[gid], **v)
        require(0 < int(v["n_usable"]) <= 64 and int(v["usable_bits"]).bit_count() == int(v["n_usable"]),
                "Invalid supported-view mask")
        merged["usable_bits_hex"] = f"{int(v['usable_bits']):016x}"
        by_capture[int(v["capture_id"])].append(merged)
    records = []
    for cid in ids:
        view_rows = sorted(by_capture[cid], key=lambda v: (v["view_in_capture"], v["global_index"]))
        require(len(view_rows) == int(locations[cid]["n_supported_views"]) == score_rows[cid]["n_supported_views"],
                f"Supported-view count mismatch for {cid}")
        env = {str(r): clean(environmental[r][cid]) for r in RADII}
        records.append(dict(capture_id=cid, score_row=score_rows[cid], canonical=clean(canonical[cid]),
            release_location=clean(locations[cid]), boundary=borders[cid], views=clean(view_rows),
            source_dates=sorted({str(v["capture_date"]) for v in view_rows if v.get("capture_date") is not None}),
            environment=env, environment_summary={str(r): environment_summary(environmental[r][cid]) for r in RADII},
            missing_fields=dict(canonical=[k for k,v in clean(canonical[cid]).items() if v is None],
                                environment={str(r): [k for k,v in env[str(r)].items() if v is None] for r in RADII}),
            municipality_status="exact polygon membership" if canonical[cid]["municipality_polygon_match_count"] == 1
                                else "unresolved or multiple polygon membership; no nearby place substituted"))
    # Large immutable parquet inputs are bound by stat rather than rehashed in
    # full; selected records, output arrays and relevant metadata parts are fully
    # hashed. Make that scope explicit rather than claiming full-ledger re-audit.
    for binding in [location_binding, views_binding, manifest_binding]:
        st = Path(binding["path"]).stat()
        require(st.st_size == binding["bytes"] and st.st_mtime_ns == binding["mtime_ns"], "Ledger changed during context read")
    out.mkdir(parents=True, exist_ok=True)
    write_array(out / "exact_profile.npy", profile)
    write_array(out / "configuration64.npy", config)
    record = dict(schema=SCHEMA, complete=True, model=MODEL, capture_ids=ids, capture_count=len(ids),
        coordinate_system="EPSG:2056", profile_shape=list(profile.shape), configuration_shape=list(config.shape),
        profile_definition="Frozen float32 observed capture-mean scores in all 2,112 raw axes, unwhitened; exact requested ID order",
        configuration_definition="exact_profile.astype(float64) @ scene_V[2048:,:].T + scene_mean[2048:]",
        arrays={name:file_record(out/name) for name in ["exact_profile.npy", "configuration64.npy"]},
        sites=records, inputs=dict(ids=ids_binding, release_freeze=freeze_binding, release_scores=scores_binding,
            axes=axes_binding, verified_metadata_bundle=bundle_binding, canonical_completion=canonical_receipt_binding, canonical_parts=canonical_parts,
            environment=environmental_bindings, score_shards=score_bindings,
            supported_locations=location_binding, supported_views=views_binding, frame_manifest=manifest_binding,
            exact_generalized_boundary=boundary_binding),
        verification_scope="Exact selected IDs/coordinates/score rows/view identities; full SHA256 of selected prepared metadata parts and small receipts; producer sampled score identities; large source parquet ledgers stat-bound, not exhaustively re-audited",
        no_new_fit=True, no_gpu=True, no_download=True, no_nearest_location_fallback=True,
        limitations=["No site selection or landscape-signature validation is performed",
                     "Existing captured scene may differ from the current field scene",
                     "Mapped path proximity and motorway exclusions do not certify access or safe recording",
                     "New field stimuli need their own model scores; historical scores are not transferred"],
        code_sha256=sha(__file__), created_at=datetime.now(timezone.utc).isoformat(), seconds=time.time()-began)
    write_json(out / "CONTEXT.json", record)
    print(json.dumps(dict(complete=True, captures=len(ids), output=str(out / "CONTEXT.json"), seconds=record["seconds"])))


def self_test():
    require(clean({"a":np.nan, "b":[np.inf, np.float32(2)]}) == {"a":None, "b":[None, 2.0]}, "Missing-value serialization")
    for invalid in [[], [True], [1,1], [-1], [9_945_391], [1.0]]:
        try: validate_ids(invalid)
        except ValueError: pass
        else: raise AssertionError(f"Accepted invalid IDs {invalid}")
    require(validate_ids([7,2]) == [7,2], "ID order changed")
    require(list(keyed([{"capture_id":2},{"capture_id":7}], [7,2], "fixture")) == [2,7], "Identity mapping changed")
    for rows in [[{"capture_id":7},{"capture_id":7}], [{"capture_id":7}]]:
        try: keyed(rows, [7,2], "fixture")
        except ValueError: pass
        else: raise AssertionError("Accepted duplicate/missing identities")
    # An explicit axis permutation catches treating the last 64 raw scores as
    # configuration, and a nonzero intercept catches centering-only output.
    v = np.eye(2112); v[[0,2048]] = v[[2048,0]]
    mean = np.arange(2112, dtype=float) / 10
    score = np.zeros((2,2112), np.float32); score[0,0]=3; score[1,2048]=5
    expected = np.zeros((2,64)); expected[0,0]=3; expected += mean[2048:]
    np.testing.assert_array_equal(configuration(score,v,mean),expected)
    require(environment_summary({})["pre1946_share_among_known_period_record_area"] is None, "Missing environment imputed")
    import shapely
    border = border_measurements(shapely.box(0.,0.,10000.,10000.), [[2000.,2000.],[500.,500.],[-10.,500.]])
    require(border[0]["whole_1024m_window_inside"] and not border[1]["whole_1024m_window_inside"]
            and not border[2]["inside_switzerland"] and border[2]["exact_G1_signed_border_distance_m"] == -10.,
            "Exact border/window eligibility failed")
    with tempfile.TemporaryDirectory() as tmp:
        import pyarrow as pa
        directory = Path(tmp); part=directory/'part-00000.parquet'
        pq.write_table(pa.table(dict(capture_id=[2,7], capture_e=[10.,20.])),part)
        receipt=dict(outputs=[dict(path=str(part),sha256=sha(part))])
        found,_=selected_parts(directory,[7,2],receipt,5)
        require(found[7]["capture_e"]==20., "Part keyed lookup failed")
        receipt["outputs"][0]["sha256"]="0"*64
        try:selected_parts(directory,[7,2],receipt,5)
        except ValueError:pass
        else:raise AssertionError("Accepted changed metadata part")
    print("Selected-site context self-test passed: ID validation, missingness, keyed parts, changed-input rejection, inverse rotation/intercept and exact border/window eligibility")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-json", type=Path, help="JSON list of distinct canonical capture integer IDs")
    parser.add_argument("--out", type=Path, help="New bounded context output directory")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.self_test:
            self_test()
        else:
            parser.error("--ids-json and --out are required") if args.ids_json is None or args.out is None else run(args.ids_json,args.out)
