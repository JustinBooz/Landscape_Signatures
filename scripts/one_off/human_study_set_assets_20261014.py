#!/usr/bin/env python3
"""Bounded CPU assembly of existing scores for ten-exposure study-set design.

No model inference, fitting, image decoding, downloads or national score scan.
The reference bank is used only to fix environmental midrank scales. All 63
reviewed singles and all repaired, supported temporal pairs are retained.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/human_study_20261001/reselection_20261013"
NAT = Path("/media/jubooz/DISK_4/study_panel_20261010/national")
OPT = Path("/media/jubooz/EXTERNAL_3/human_study_options_20261009")
TEMP = Path("/media/jubooz/DISK_4/study_panel_20261010/audit_20261011/temporal_context")
DESIGN = Path("/media/jubooz/DISK_4/human_study_panel_design_20261009")
ANALYSIS = Path("/home/jubooz/.cache/landscape-signatures/national-structure-20261013")
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
AXES = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/production/axes") / MODEL / "axes.npz"
FIELDS = ["built", "pre1946_known", "mean_footprint", "land_entropy", "ndvi", "forest", "water", "roads", "elevation", "population"]


def require(ok, text):
    if not ok:
        raise ValueError(text)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bind(path, full=True):
    p = Path(path); s = p.stat()
    d = dict(path=str(p.resolve()), bytes=s.st_size, mtime_ns=s.st_mtime_ns)
    if full:
        d["sha256"] = sha(p)
    else:
        d["verification"] = "stat binding only; not a full-file hash"
    require((p.stat().st_size, p.stat().st_mtime_ns) == (s.st_size, s.st_mtime_ns), f"Input changed: {p}")
    return d


def load(path, inputs):
    b = bind(path); inputs[str(path)] = b
    return json.loads(Path(path).read_text())


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [clean(x) for x in v]
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def save_json(path, x):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(clean(x), f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def save_array(path, x):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, x, allow_pickle=False); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)
    return dict(**bind(path), shape=list(x.shape), dtype=str(x.dtype))


def env_single(site):
    e = site["environment"]["1024"]
    known = e["building_known_period_record_area_share_estimate"]
    pre = ((e["building_period_8011_record_area_share_estimate"] + e["building_period_8012_record_area_share_estimate"]) / known
           if known is not None and known > 0 else None)
    return [e["building_union_cover_fraction_estimate"], pre,
            e["building_full_record_area_mean_m2_centre_allocation"], e["landuse_AS72_entropy"], e["ndvi_mean"],
            e["forest_cover_fraction_estimate"], e["water_cover_fraction_estimate"],
            e["road_source_group_union_length_m_per_ha_estimate"], e["terrain_elevation_mean_m"],
            e["population_BBTOT_reported_density_per_ha_cell_centre_estimate"]]


def picture(path, record):
    p = Path(path)
    return dict(**record, path=str(p.resolve()), exists=p.is_file(),
                bytes=p.stat().st_size if p.is_file() else None,
                verification="path existence and preserved producer identity; image bytes not rehashed here")


def reference_environment(inputs, single_ids):
    """Exact ID map over small national index; no profile matrix is scanned."""
    membership = load(ANALYSIS / "MEMBERSHIPS_COMPLETE.json", inputs)
    mp = Path(membership["artifacts"]["bank_metadata"]["path"])
    inputs[str(mp)] = bind(mp)
    require(inputs[str(mp)]["sha256"] == membership["artifacts"]["bank_metadata"]["sha256"], "Bank metadata hash differs")
    meta = pq.read_table(mp, columns=["capture_id", "split"], use_threads=False).to_pandas()
    nid = np.load(NAT / "capture_id.npy", mmap_mode="r")
    require(len(nid) == 9570939, "Unexpected supported national population")
    lookup = np.full(9945391, -1, np.int32)
    # Bounded 76 MB ID index, not scores; exact canonical ID mapping.
    for a in range(0, len(nid), 262144):
        lookup[nid[a:a+262144]] = np.arange(a, min(a+262144, len(nid)), dtype=np.int32)
    ids = meta.capture_id.to_numpy(); ix = lookup[ids]
    sx = lookup[np.asarray(single_ids)]
    require(np.all(ix >= 0) and np.all(sx >= 0), "Unmapped exact capture ID")
    require(np.array_equal(nid[ix], ids) and np.array_equal(nid[sx], single_ids), "Wrong national row identity")
    del lookup
    raw = np.asarray(np.load(NAT / "env10.npy", mmap_mode="r")[ix], np.float64)
    with np.load(NAT / "border.npz") as z:
        border = z["border_distance_m"][ix]
    eligible = (meta.split.to_numpy() != 2) & (border >= 1024)
    refs = [np.sort(raw[eligible & np.isfinite(raw[:, j]), j]) for j in range(10)]
    geo = np.array(np.load(NAT / "geo8.npy", mmap_mode="r")[sx], dtype=np.float64)
    coords = np.column_stack([np.load(NAT / f"{k}.npy", mmap_mode="r")[sx] for k in ("e", "n")])
    for name in ("capture_id.npy", "env10.npy", "border.npz", "geo8.npy", "e.npy", "n.npy"):
        inputs[str(NAT / name)] = bind(NAT / name, full=False)
    inputs[str(NAT / "geo_basis.npz")] = bind(NAT / "geo_basis.npz")
    return refs, geo, coords, dict(population="262144-capture frozen reference bank; split2 excluded; raster border >=1024m; finite separately per field",
        eligible_rows=int(eligible.sum()), finite_counts=[len(v) for v in refs],
        values_precision="national environmental table float32; exact selected-site raw values retained separately",
        interpretation="Reference-bank midranks, not national percentiles. The environmental reference population stays fixed across all proposed sets.",
        source=membership["artifacts"]["bank_metadata"])


def run(out):
    started = time.time(); inputs = {}
    context = load(BASE / "context/CONTEXT.json", inputs)
    require(context["complete"] and context["model"] == MODEL, "Wrong context/model")
    singles_menu = load(BASE / "SITE_OPTIONS.json", inputs)
    menu = {s["capture_id"]: s for s in singles_menu["sites"]}
    visual = {}
    for name in ("VISUAL_REVIEW_AGRICULTURE.json", "VISUAL_REVIEW_MOUNTAIN_WATER.json", "VISUAL_REVIEW_WOODLAND_SETTLEMENT_INFRA.json"):
        visual.update({r["capture_id"]: r for r in load(BASE / name, inputs)["records"]})
    photo = load(BASE / "PHOTO_REVIEW_INPUT.json", inputs)
    photos = {r["nominee"]["capture_id"]: r["photo"] for r in photo["records"]}
    for name, value in context["arrays"].items():
        p = BASE / "context" / name
        inputs[str(p)] = bind(p)
        require(inputs[str(p)]["sha256"] == value["sha256"], "Context array hash mismatch")
    xs = np.load(BASE / "context/exact_profile.npy").astype(np.float64)
    qs = np.load(BASE / "context/configuration64.npy")
    ids = context["capture_ids"]
    require(len(ids) == 63 and set(ids) == set(menu) == set(visual) == set(photos), "Single-site inventory disagreement")
    sites = {s["capture_id"]: s for s in context["sites"]}
    inputs[str(AXES)] = bind(AXES)
    with np.load(AXES) as z:
        vq = np.asarray(z["scene_V"][2048:, :].T, np.float64)
        qm = np.asarray(z["scene_mean"][2048:], np.float64)
    require(np.max(np.abs(xs @ vq + qm - qs)) < 1e-10, "Configuration rotation mismatch")
    refs, sg, sxy, reference = reference_environment(inputs, ids)
    table = load(NAT / "TABLE.json", inputs)
    require(table["env_fields"] == FIELDS, "Environmental field order differs")
    library = load(OPT / "review/data.json", inputs)
    tc = load(TEMP / "contexts.json", inputs)
    td = load(TEMP / "DONE.json", inputs)
    require(inputs[str(TEMP / "contexts.json")]["sha256"] == td["contexts_sha256"], "Temporal context receipt mismatch")
    require(tc["fields"] == FIELDS, "Temporal context fields differ")
    contexts = {r["before_id"]: r for r in tc["rows"]}
    manifest = {r["scene_id"]: r for r in load(DESIGN / "sphere_faces/temporal_manifest.json", inputs)["records"]}
    score_binding = load(OPT / "temporal/scores/INPUTS.json", inputs)
    require(score_binding["model"] == MODEL and score_binding["axes_sha256"] == inputs[str(AXES)]["sha256"], "Temporal score/model binding differs")
    require(score_binding.get("coordinates_used") is False, "Primary visual scores unexpectedly used coordinates")
    score_cache = {}

    def score(scene_id):
        if scene_id in score_cache: return score_cache[scene_id]
        entry = manifest[scene_id]; p = OPT / "temporal/scores" / (entry["asset_key"] + ".npz")
        rec = load(p.with_suffix(".json"), inputs)
        require(rec["endpoint_id"] == scene_id and rec["binding_sha256"] == inputs[str(OPT / "temporal/scores/INPUTS.json")]["sha256"], "Temporal endpoint identity/binding differs")
        inputs[str(p)] = bind(p)
        require(rec["scores_sha256"] == inputs[str(p)]["sha256"], "Temporal score hash differs")
        with np.load(p) as z:
            x = z["scores"].astype(np.float64); use = z["supported"].astype(np.int64)
            require(x.ndim == 2 and x.shape[1] == 2112 and np.all((use >= 0) & (use < len(x))), "Malformed temporal score")
            require(len(np.unique(use)) == len(use), "Duplicate supported temporal view")
            value = x[use].mean(0) if len(use) and np.isfinite(x[use]).all() else None
            details = dict(score_file=str(p), score_sha256=inputs[str(p)]["sha256"], supported_views=use.tolist(),
                           view_count=len(x), primary_recipe="equal-weight mean of supported original camera-crop scores",
                           score_precision="float32 stored per-view scores averaged in float64", score_receipt=rec)
        score_cache[scene_id] = value, details
        return value, details

    profiles = list(xs); configs = list(qs); env = []; xy = []; capture_xy = []; geo = list(sg)
    single_records = []; endpoint_records = []; pair_records = []; rejected = []; endpoint_rows = {}
    for i, cid in enumerate(ids):
        s = sites[cid]; m = menu[cid]; vis = visual[cid]
        point = [s["canonical"]["capture_e"], s["canonical"]["capture_n"]]
        require(np.max(np.abs(sxy[i] - point)) < 1e-7, "Single geographic row coordinate mismatch")
        require(s["boundary"]["whole_1024m_window_inside"], "Single fails exact Swiss-window check")
        env.append(env_single(s)); xy.append(point); capture_xy.append(point)
        pics = [picture(BASE / v["file"], {k: v.get(k) for k in ("global_index", "image_uid", "image_sha256", "capture_date", "n_usable", "identity_status")}) for v in photos[cid]["views"]]
        flags = dict(rail_vehicle_visible=cid in {1143753, 1108213, 1386775, 1514924},
            enclosed_interior=bool(vis.get("enclosed_interior", vis.get("visible_enclosed_interior", vis.get("indoor_or_tunnel", False)))),
            night_or_black=bool(vis.get("night", vis.get("nighttime_or_black", False))),
            entire_capture_unusable=bool(vis.get("entire_capture_unreadable", vis.get("whole_capture_unusable", False))),
            no_individual_view_matches_nominated_role=not bool(m["same_view_role"].get("matching_view_ids")),
            constituent_mean_contains_joint_view=bool(m["constituent_mean_contains_joint_view"]),
            missing_photograph=any(not p["exists"] for p in pics))
        single_records.append(dict(id=f"capture:{cid}", capture_id=cid, profile_row=i, place_id=f"capture:{cid}",
            e=point[0], n=point[1], label=m["label"], municipality=m["municipality"], canton=m["canton"],
            source=m["source"], capture_dates=m["capture_dates"], description=m["description"],
            nomination=dict(pattern_id=m["pattern_id"], role=m["role"], meaning="exploratory capture-average role, not an eligibility stratum or quota"),
            photos=pics, cautions=m["cautions"], flags=flags, visual_review=vis,
            exact_border=s["boundary"], retained_support_fraction=m["retained_support_fraction"],
            access_summary=m["access_summary"], access_evidence=m["access_evidence"], map_url=m["map_url"],
            geographic_status="exact capture-ID cached intact-reference prediction in stored rank8 affine basis; quantized source prediction",
            current_environment_source=inputs[str(BASE / "context/CONTEXT.json")], source_dates=s["source_dates"]))

    def endpoint(record, place, c):
        # Three endpoint IDs are shared between inventoried places. Repeat the
        # profile row per place context; preserve scene_id for duplicate checks.
        key = (place["id"], record["id"])
        if key in endpoint_rows: return endpoint_rows[key]
        sc, detail = score(record["id"]); require(sc is not None, "Rejected endpoint entered admitted pair")
        i = len(profiles); endpoint_rows[key] = i
        profiles.append(sc); configs.append(sc @ vq + qm); env.append([c[f] for f in FIELDS])
        xy.append([c["e"], c["n"]]); capture_xy.append([record["e"], record["n"]]); geo.append(np.full(8, np.nan))
        pics = [picture(OPT / "review" / v["image"], dict(face=v["face"], fov=v.get("fov"))) for v in record["views"]]
        pano = picture(OPT / "review" / record["panorama"]["image"], record["panorama"])
        endpoint_records.append(dict(id=f"{place['id']}::{record['id']}", scene_id=record["id"], place_id=place["id"],
            profile_row=i, e=record["e"], n=record["n"], context_e=c["e"], context_n=c["n"],
            municipality=place["municipality"], canton=place["canton"], source="apple", date=record["date"],
            camera=record.get("camera"), heading=record.get("heading"), quality_note=record.get("quality_note"),
            photos=pics, panorama=pano, score=detail, geographic_status="missing; exact-coordinate prediction vectors were not saved; no nearest-location substitute",
            environment_status="current 1024m context at exact BEFORE coordinate shared by endpoints; not historical environmental change"))
        return i

    for place in library["temporal"]:
        c = contexts[place["before"]["id"]]
        require(max(abs(c[k] - place[k]) for k in ("e", "n")) < 1e-7, "Temporal exact-context coordinate mismatch")
        require(np.isfinite([c[f] for f in FIELDS]).all(), "Temporal context missing a required field")
        for pair in place["pairs"]:
            sb, _ = score(place["before"]["id"]); sa, _ = score(pair["after"]["id"])
            reasons = []
            if sb is None: reasons.append("before has no finite supported primary scores")
            if sa is None: reasons.append("after has no finite supported primary scores")
            if not c["whole_window_inside_switzerland"]: reasons.append("before-location full1024m window fails exact generalized boundary")
            if reasons:
                rejected.append(dict(pair_id=pair["id"], reasons=reasons)); continue
            before = endpoint(place["before"], place, c); after = endpoint(pair["after"], place, c)
            dx = sb - sa; dq = dx @ vq; full2 = float(dx @ dx); q2 = float(dq @ dq)
            require(full2 - q2 > -1e-9, "Invalid content/configuration decomposition")
            rec = {k: v for k, v in pair.items() if k != "after"}
            rec.update(pair_id=pair["id"], place_id=place["id"], before_row=before, after_row=after,
                before_scene_id=place["before"]["id"], after_scene_id=pair["after"]["id"],
                before_date=place["before"]["date"], after_date=pair["after"]["date"],
                e=c["e"], n=c["n"], municipality=place["municipality"], canton=place["canton"],
                full_profile_distance=math.sqrt(full2), content_distance=math.sqrt(max(0., full2-q2)), configuration_distance=math.sqrt(q2),
                dramatic_visual_change_status="awaiting separate photographic review; numerical distance and registered building activity are not dramatic-change certification",
                current_context=c, context_receipt=td,
                exact_boundary_scope="before-coordinate complete1024m circle under generalized G1 2025 polygon; generalization uncertainty remains")
            pair_records.append(rec)
    require(len(pair_records) == 296 and len(rejected) == 15, "Repaired temporal eligibility count changed")
    profiles = np.asarray(profiles, np.float64); configs = np.asarray(configs, np.float64)
    env = np.asarray(env, np.float64); ranked = np.full_like(env, np.nan)
    for j, ref in enumerate(refs):
        ok = np.isfinite(env[:, j]); val = env[ok, j]
        ranked[ok, j] = (np.searchsorted(ref, val, "left") + np.searchsorted(ref, val, "right")) / (2 * len(ref))
    require(np.isfinite(profiles).all() and np.isfinite(configs).all() and np.isfinite(env).all(), "Admitted candidate data contain missing primary values")
    require(all(p["before_row"] != p["after_row"] for p in pair_records), "Same endpoint used twice")
    out.mkdir(parents=True, exist_ok=True)
    arrays = {name: save_array(out / name, value) for name, value in {
        "profiles.npy": profiles, "configuration64.npy": configs, "environment_raw10.npy": env,
        "environment_rank10.npy": ranked, "site_xy.npy": np.asarray(xy, np.float64),
        "capture_xy.npy": np.asarray(capture_xy, np.float64), "geographic8.npy": np.asarray(geo, np.float64)}.items()}
    result = dict(schema="human-study-ten-image-set-assets-v1", complete=True, model=MODEL,
        protocol=dict(single_locations=6, temporal_pairs=2, exposures=10, physical_locations=8,
                      source="user protocol change communicated by root 2026-10-14; multiple complete-set options"),
        row_count=len(profiles), single_count=len(single_records), temporal_pair_count=len(pair_records),
        temporal_place_count=len({p["place_id"] for p in pair_records}),
        temporal_endpoint_context_rows=len(endpoint_records), unique_temporal_scene_ids=len({p["scene_id"] for p in endpoint_records}),
        arrays=arrays, singles=single_records, temporal_endpoints=endpoint_records, temporal_pairs=pair_records,
        temporal_rejections=rejected, inputs=inputs, environment_fields=FIELDS, environment_reference=reference,
        definitions=dict(profile="Original frozen2112 scene-score coordinates. Singles exact released float32 capture means; temporal means of existing supported float32 primary view scores, averaged float64.",
            configuration="profile @ scene_V[2048:,:].T + scene_mean[2048:]. Content squared distance equals full squared distance minus configuration squared distance.",
            environment_distance="RMS difference of ten equally weighted fixed reference-bank midranks; no outcome-adaptive scaling, imputation or per-panel reranking.",
            geographic="Singles only: cached quantized intact-reference geographic predictions in rank8 affine span; temporal values explicitly NaN. Never use mixed missing values as zero distances.",
            coordinates="EPSG:2056. site_xy is exact selected location; both temporal rows use BEFORE site coordinates for current context. capture_xy retains actual endpoint camera coordinates.",
            temporal_duplicates="Endpoint rows are unique by place_id plus scene_id; some scene IDs recur at different inventoried places. Optimizer must disallow reused scene IDs and overlapping places within a panel.",
            picture_scope="Archival original camera views and panoramas identify field candidates, not newly recorded stimuli. Panorama may show content outside scored original crops."),
        limitations=["Candidate pool is63 reviewed reference-bank nominees plus repaired temporal inventory, not all canonical national locations.",
            "No full-set optimization, final site choice, new scientific threshold or site quota is performed by this adapter.",
            "No field-access permission or current physical-site suitability is established by archival photographs.",
            "Temporal dramatic-change review is separate; retain subtle changes until explicit scoring or review policy is supplied.",
            "Missing temporal geographic prediction is material; current assets cannot reproduce the old full geographic-profile panel objective without a separate exact-coordinate prediction export.",
            "Large existing national index/context tables are stat-bound here; exact selected arrays and small receipts are hashed. Original upstream receipts preserve their validation scope."],
        no_model_inference=True, no_model_fit=True, no_gpu=True, no_network=True, no_full_corpus_decode=True,
        code_sha256=sha(Path(__file__)), created_at=datetime.now(timezone.utc).isoformat(), seconds=time.time()-started)
    save_json(out / "ASSETS.json", result)
    print(json.dumps({k: result[k] for k in ("complete", "row_count", "single_count", "temporal_pair_count", "temporal_place_count", "temporal_endpoint_context_rows", "unique_temporal_scene_ids", "seconds")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "sets_10images")
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.out)
