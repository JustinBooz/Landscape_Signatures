#!/usr/bin/env python3
"""Rank the existing repaired temporal pool by explicit dated GWR proximity.

This is an exploratory geospatial construction-burden heuristic, not measured
land-cover change or a substitute for exact-panorama and project verification.
No national image/model work, provider requests, or nearby-view substitution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import re
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from human_study_set_assets_20261014 import ROOT, BASE, bind, clean, load, require, save_json, sha

SOURCE = ROOT / "outputs/human_study_20261001/apple_2021_2026_20261008"
INV = SOURCE / "pair_inventory_v1"
DEFAULT_OUT = ROOT / "outputs/human_study_20261001/set_design_10_20261013/temporal"
RADII = (50., 100., 200.)
GROUPS = ("explicit_underground", "garage_or_parking_depth_unknown", "known_non_garage", "class_unknown")
CLASS_RULES = {
    "source": "https://www.housing-stat.ch/catalog/index.html?final=true&lang=de&version=5.0",
    "GKLAS1242": "Garage buildings include above- and below-ground garages, covered parking and bicycle shelters. This class alone does not identify underground construction.",
    "priority": list(GROUPS),
    "explicit_underground": "GBEZ starts with Tiefgarage, Tiefen garage, Unterird, Souterrain, Garage souterrain, Autorimessa sotterranea or Parcheggio sotterraneo (case-insensitive). Explicit label overrides GKLAS, including miscoded 1274. No depth inference from GKAT, AEH, ESH, Einstellhalle or UN-Garage.",
    "garage_or_parking_depth_unknown": "Remaining GKLAS1242, or GBEZ begins with standalone Carport, Doppelcarport, Autounterstand, Parkplatzplattform, Couvert à voitures/vélos or Parc à vélos. These can be visible above-ground structures. A residence described as containing a garage retains its primary non-garage class.",
    "known_non_garage": "Remaining finite GKLAS other than1242. This is a register-class sensitivity proxy, NOT proof of above-ground footprint, permanence, habitable floor area or photographic visibility.",
    "class_unknown": "Remaining missing GKLAS; excluded from main non-garage ranking and retained explicitly.",
    "temporary_name_flag": "GBEZ contains provisor, provior, provisoir or provvisor. Separate sensitivity only; not an exhaustive inventory of temporary buildings.",
}


def classify(rec):
    name = str(rec.get("GBEZ") or "").strip().casefold()
    code = rec.get("GKLAS")
    known = code is not None and math.isfinite(float(code))
    underground = bool(re.search(r"^(tiefgarage|tiefen\s*garage|unterird|souterrain|garage\s+souterrain|autorimessa\s+sotterranea|parcheggio\s+sotterraneo)", name))
    parking_name = bool(re.search(r"^(carport|doppelcarport|autounterstand|parkplatzplattform|couvert à (voitures|vélos)|parc à vélos)\b", name))
    if underground: group = GROUPS[0]
    elif (known and int(code) == 1242) or parking_name: group = GROUPS[1]
    elif known: group = GROUPS[2]
    else: group = GROUPS[3]
    return dict(group=group, explicitly_underground_name=underground, garage_class=bool(known and int(code) == 1242),
        parking_name_flag=parking_name, missing_gklas=not known,
        explicit_underground_with_other_class=bool(underground and known and int(code) != 1242),
        temporary_name_flag=bool(re.search(r"provisor|provior|provisoir|provvisor",name)),
        above_ground_status="not established by this classification")


def summarize(ix, b, area, area_ok):
    g = b.iloc[ix]; aa = area_ok[ix]; known_area = area[ix][aa]
    floors = g.GASTW.to_numpy(float); dwellings = g.GANZWHG.to_numpy(float)
    sf = aa & np.isfinite(floors) & (floors > 0)
    return dict(shared_qualifying_egid_count=len(ix), known_ground_area_buildings=int(aa.sum()),
        registered_ground_area_sum_m2=float(known_area.sum()),
        largest_registered_ground_area_m2=float(known_area.max()) if len(known_area) else 0.,
        registered_floor_count_max=float(np.nanmax(floors)) if np.isfinite(floors).any() else None,
        ground_area_times_floors_proxy_m2=float((area[ix][sf] * floors[sf]).sum()),
        area_floor_proxy_known_buildings=int(sf.sum()),
        registered_dwellings_sum=float(np.nansum(dwellings)), dwellings_known_buildings=int(np.isfinite(dwellings).sum()),
        registered_years=sorted(set(g.GBAUJ.to_numpy(int).tolist())))


def date(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def ranks(values):
    a = np.asarray(values, float); r = np.sort(a)
    return (np.searchsorted(r, a, "left") + np.searchsorted(r, a, "right")) / (2 * len(a))


def run(out, assets_path):
    started = time.time(); inputs = {}
    assets = load(assets_path, inputs)
    require(assets["complete"] and assets["temporal_pair_count"] == 296, "Expected repaired296-pair pool")
    receipt = load(INV / "inventory_receipt.json", inputs)
    original = load(SOURCE / "inventory/DONE.json", inputs)
    for name in ("buildings.parquet", "pairs.parquet", "pair_buildings.parquet"):
        inputs[str(INV / name)] = bind(INV / name)
        require(inputs[str(INV / name)]["sha256"] == receipt["outputs"][name]["sha256"], f"Inventory receipt hash mismatch: {name}")
    require(inputs[str(SOURCE / "inventory/DONE.json")]["sha256"] == receipt["binding"]["inventory/DONE.json"], "Source inventory receipt changed")
    b = pq.read_table(INV / "buildings.parquet", use_threads=False).to_pandas()
    require(b.EGID.is_unique and len(b) == 68108, "Wrong GWR construction inventory")
    require(b.GBAUJ.between(2022, 2025).all(), "Construction-year inventory changed")
    valid = b.query_eligible.fillna(False).to_numpy(bool)
    require(np.array_equal(valid, (b.is_existing.fillna(False) & b.coordinate_valid.fillna(False) & b.year_valid.fillna(False) & ~b.year_period_conflict.fillna(True)).to_numpy(bool)), "Eligibility flag disagreement")
    b = b.loc[valid].reset_index(drop=True)
    require(len(b) == original["query_eligible_buildings"], "Eligibility count changed")
    xy = b[["GKODE", "GKODN"]].to_numpy(float); tree = cKDTree(xy)
    pids = [p["pair_id"] for p in assets["temporal_pairs"]]
    source_pairs = pq.read_table(INV / "pairs.parquet", filters=[("pair_id", "in", pids)], use_threads=False).to_pandas().set_index("pair_id")
    bridge = pq.read_table(INV / "pair_buildings.parquet", filters=[("pair_id", "in", pids)], use_threads=False).to_pandas()
    require(set(source_pairs.index) == set(pids), "Missing exact pair identity")
    endpoints = {e["profile_row"]: e for e in assets["temporal_endpoints"]}
    area = b.GAREA.to_numpy(float)
    area_ok = b.ground_area_valid.to_numpy(bool) & np.isfinite(area) & (area > 0)
    years = b.GBAUJ.to_numpy(int)
    classifications = [classify(clean(rec)) for rec in b.to_dict(orient="records")]
    group_labels = np.array([c["group"] for c in classifications])
    temporary = np.array([c["temporary_name_flag"] for c in classifications])
    rows = []; building_rows = {}
    for p in assets["temporal_pairs"]:
        s = source_pairs.loc[p["pair_id"]]
        a = endpoints[p["before_row"]]; z = endpoints[p["after_row"]]
        require(a["scene_id"] == s.before_endpoint_id and z["scene_id"] == s.after_endpoint_id, "Endpoint identity mismatch")
        pa = np.array([a["e"], a["n"]]); pz = np.array([z["e"], z["n"]])
        require(max(np.max(np.abs(pa - [s.before_e, s.before_n])), np.max(np.abs(pz - [s.after_e, s.after_n]))) < 1e-7, "Endpoint-coordinate mismatch")
        da, dz = date(a["date"]), date(z["date"])
        interval_days = (dz - da).total_seconds() / 86400
        require(interval_days > 365.25 * 2 and da.year == 2021 and dz.year == 2026, "Unexpected temporal interval")
        candidate = np.array(tree.query_ball_point(pa, max(RADII) + 1e-7), dtype=np.int64)
        d0 = np.linalg.norm(xy[candidate] - pa, axis=1); d1 = np.linalg.norm(xy[candidate] - pz, axis=1)
        interval = (years[candidate] > da.year) & (years[candidate] < dz.year)
        metrics = {}; memberships = {}
        for radius in RADII:
            use = interval & (d0 <= radius + 1e-7) & (d1 <= radius + 1e-7)
            ix = candidate[use]
            summary = summarize(ix,b,area,area_ok)
            summary.update(nearest_before_registered_point_m=float(d0[use].min()) if len(ix) else None,
                nearest_after_registered_point_m=float(d1[use].min()) if len(ix) else None)
            summary["classification_groups"] = {label:dict(summarize(ix[group_labels[ix] == label],b,area,area_ok),
                egids=b.iloc[ix[group_labels[ix] == label]].EGID.astype(int).tolist()) for label in GROUPS}
            nongarage = ix[group_labels[ix] == "known_non_garage"]
            summary["known_non_garage_excluding_temporary_name"] = summarize(nongarage[~temporary[nongarage]],b,area,area_ok)
            summary["temporary_name_egids"] = b.iloc[ix[temporary[ix]]].EGID.astype(int).tolist()
            summary["missing_gklas_egids"] = b.iloc[[i for i in ix if classifications[i]["missing_gklas"]]].EGID.astype(int).tolist()
            for field in ("shared_qualifying_egid_count","registered_ground_area_sum_m2","registered_dwellings_sum"):
                require(abs(sum(g[field] for g in summary["classification_groups"].values())-summary[field])<1e-7,"Classification groups do not reconcile")
            metrics[str(int(radius))] = summary
            memberships[str(int(radius))] = [int(x) for x in b.iloc[ix].EGID]
        expected = sorted(int(x) for x in bridge.loc[bridge.pair_id == p["pair_id"], "EGID"])
        require(sorted(memberships["100"]) == expected == sorted(int(v) for v in s.egids), "Recomputed100m GWR association differs from source bridge")
        require(metrics["100"]["shared_qualifying_egid_count"] == s.building_count == p["building_count"], "Building count mismatch")
        require(abs(metrics["100"]["registered_ground_area_sum_m2"] - float(p["building_area"])) < 1e-7, "Ground area mismatch")
        nearest = float(np.linalg.norm(pa-pz))
        require(abs(nearest - float(s.separation_m)) < 1e-7, "Pair camera displacement mismatch")
        for ix in candidate[interval & (d1 <= 200 + 1e-7)]:
            rec = clean(b.iloc[int(ix)].to_dict()); rec["construction_classification"] = classifications[int(ix)]
            building_rows[int(rec["EGID"])] = rec
        row = dict(pair_id=p["pair_id"], place_id=p["place_id"], before_scene_id=a["scene_id"], after_scene_id=z["scene_id"],
            before_row=p["before_row"], after_row=p["after_row"], before_lv95=pa.tolist(), after_lv95=pz.tolist(),
            before_date=a["date"], after_date=z["date"], capture_interval_days=interval_days,
            before_camera=a["camera"], after_camera=z["camera"], same_camera=s.same_camera_type,
            separation_m=nearest, month_offset_circular=int(s.month_offset_circular), heading_difference_rad=float(s.heading_difference_rad),
            municipality=p["municipality"], canton=p["canton"], registered_addresses=p["addresses"],
            radius_metrics=metrics, shared_egids_by_radius=memberships,
            before_panorama=a["panorama"], after_panorama=z["panorama"], before_photos=a["photos"], after_photos=z["photos"],
            original_model_distances={k:p[k] for k in ("full_profile_distance", "content_distance", "configuration_distance")},
            independent_visual_review_status="separate catalog; no visual judgment used in this geospatial ranking",
            exact_before_1024m_window_inside_switzerland=True,
            current_1024m_environment={f:p["current_context"][f] for f in assets["environment_fields"]},
            project_extent_status="GWR registered points and ground areas; no union polygons, project boundaries, demolition baseline or observed net change",
            national_search_scope="Existing68108 GWR2022–25 records and296 previously recovered/scored eligible panorama pairs; no new provider search")
        rows.append(row)
    # The ranking's primary quantity is transparent and dimensional, not a
    # hand-weighted score. Sensitivities retain50m/200m and floor/extent proxies.
    rows.sort(key=lambda r:(-r["radius_metrics"]["100"]["registered_ground_area_sum_m2"],
                            -r["radius_metrics"]["100"]["shared_qualifying_egid_count"],r["separation_m"],r["pair_id"]))
    for i,r in enumerate(rows): r["pair_area_rank"] = i+1
    places = {}
    for r in rows:
        if r["place_id"] not in places: places[r["place_id"]] = r
    place_values = list(places.values())
    pct = ranks([r["radius_metrics"]["100"]["registered_ground_area_sum_m2"] for r in place_values])
    area50 = ranks([r["radius_metrics"]["50"]["registered_ground_area_sum_m2"] for r in place_values])
    area200 = ranks([r["radius_metrics"]["200"]["registered_ground_area_sum_m2"] for r in place_values])
    for i, (r, p100, p50, p200) in enumerate(zip(place_values, pct, area50, area200)):
        r["place_area_rank"] = i+1
        r["place_pool_area_midpercentiles"] = dict(r50=float(p50), r100=float(p100), r200=float(p200))
    for r in rows:
        ref = places[r["place_id"]]
        r["place_area_rank"] = ref["place_area_rank"]
        r["place_best_pair_id"] = ref["pair_id"]
        r["place_pool_area_midpercentiles"] = ref["place_pool_area_midpercentiles"]
    # Nondominated places across registered area and building count, descriptive
    # only; multiple EGIDs do not establish independent development projects.
    d = np.array([[r["radius_metrics"]["100"]["registered_ground_area_sum_m2"],r["radius_metrics"]["100"]["shared_qualifying_egid_count"]] for r in place_values])
    frontier = [place_values[i]["place_id"] for i in range(len(d)) if not np.any(np.all(d >= d[i], axis=1) & np.any(d > d[i], axis=1))]
    # Main ranking removes explicit underground and garage/parking-class records,
    # while preserving the original total-area ranking for an auditable sensitivity.
    def non_garage(r, radius="100"):
        return r["radius_metrics"][radius]["classification_groups"]["known_non_garage"]
    main_rows = sorted(rows,key=lambda r:(-non_garage(r)["registered_ground_area_sum_m2"],
        -non_garage(r)["shared_qualifying_egid_count"],r["separation_m"],r["pair_id"]))
    main_places = {}
    for i,r in enumerate(main_rows):
        r["pair_non_garage_area_rank"] = i+1
        if r["place_id"] not in main_places: main_places[r["place_id"]] = r
    main_values = list(main_places.values())
    main_pcts = {radius:ranks([non_garage(r,radius)["registered_ground_area_sum_m2"] for r in main_values]) for radius in ("50","100","200")}
    for i,r in enumerate(main_values):
        r["place_non_garage_area_rank"] = i+1
        r["place_pool_non_garage_area_midpercentiles"] = {"r"+radius:float(values[i]) for radius,values in main_pcts.items()}
    for r in rows:
        ref = main_places[r["place_id"]]
        r["place_non_garage_area_rank"] = ref["place_non_garage_area_rank"]
        r["place_best_non_garage_pair_id"] = ref["pair_id"]
        r["place_pool_non_garage_area_midpercentiles"] = ref["place_pool_non_garage_area_midpercentiles"]
    out.mkdir(parents=True, exist_ok=True)
    buildings_path = out / "GWR_BUILDINGS_USED.json"
    save_json(buildings_path, dict(records=list(building_rows.values()), classification_rules=CLASS_RULES, source=inputs[str(INV / "buildings.parquet")], export_dates=original["export_dates"]))
    report = dict(schema="temporal-geospatial-construction-ranking-v2", complete=True,
        pair_count=len(rows), place_count=len(places), coordinate_system="EPSG:2056", records=rows,
        place_representatives=[dict(place_id=r["place_id"], pair_id=r["pair_id"], rank=r["place_area_rank"],
            municipality=r["municipality"], registered_addresses=r["registered_addresses"],radius_metrics=r["radius_metrics"],
            place_pool_area_midpercentiles=r["place_pool_area_midpercentiles"], before_date=r["before_date"],after_date=r["after_date"]) for r in place_values],
        area_count_pareto_place_ids=frontier, inputs=inputs, used_buildings=bind(buildings_path),
        main_pair_order=[r["pair_id"] for r in main_rows],
        main_place_representatives=[dict(place_id=r["place_id"],pair_id=r["pair_id"],rank=r["place_non_garage_area_rank"],
            municipality=r["municipality"],registered_addresses=r["registered_addresses"],radius_metrics=r["radius_metrics"],
            place_pool_non_garage_area_midpercentiles=r["place_pool_non_garage_area_midpercentiles"],before_date=r["before_date"],after_date=r["after_date"]) for r in main_values],
        main_ranking="Known non-garage registered ground-area proxy at100m from BOTH exact cameras, descending; tie non-garage count descending, camera displacement ascending, pairID. Explicit underground, garage/parking-depth-unknown and class-unknown groups are excluded from this main proxy, separately reported and retained in the original total-area ranks. This is not a measured above-ground or visible footprint.",
        classification_rules=CLASS_RULES,
        ranking_rule="Descending sum of known registered GAREA over existing valid nonconflicted construction-year EGIDs strictly between capture years, with registered point <=100m from BOTH exact panorama cameras; tie count descending, displacement ascending, stable pairID.50/200m provided as sensitivity, no result used as an automatic dramatic-change or major-project certification.",
        years=dict(before=2021, construction=[2022,2023,2024,2025], after=2026, register_export_dates=original["export_dates"]),
        verification=dict(all296_pairs_recomputed=True, exact_100m_membership_matches_source_bridge=True,
            exact_100m_area_and_count_match_packaged_review=True, no_nearby_panorama_substitution=True,
            original_inventory_source_rows=original["source_rows"], original_inventory_missing_exact_year_rows=original["source_exact_year_missing"]),
        limitations=["GAREA is registered ground area, not observed footprint-union area, net construction gain, visible area or project extent.",
            "GAREA times floor count is only a scale proxy, not measured gross floor area.",
            "Known non-garage classification does not prove above-ground status or visibility; mixed-use buildings may still include basements/garages. Garage-class records can be visible above-ground structures and are not all called underground.",
            "Explicit underground names and missing/discordant class records are reported. GBEZ temporary-name sensitivity is incomplete and does not establish permanence.",
            "Eligible current buildings exclude demolished structures and unknown/conflicting construction years; no historical baseline or demolition magnitude is inferred.",
            "A registered construction year does not prove when groundworks began or which phase is visible in either panorama.",
            "Proximity to BOTH cameras ensures spatial association, not line of sight or visibility; exact photographic and project checks remain necessary.",
            "Ranking is within the existing81-place recovered panorama pool, not a national optimum or complete census of major construction.",
            "Physical recording feasibility and current equipment access are not certified."],
        no_model_jobs=True, no_gpu=True, no_image_decode=True, no_network=True,
        created_at=datetime.now(timezone.utc).isoformat(),code_sha256=sha(Path(__file__)),seconds=time.time()-started)
    save_json(out / "GEOSPATIAL_RANKED_TEMPORAL_POOL.json", report)
    print(json.dumps(dict(complete=True,pairs=len(rows),places=len(places),used_buildings=len(building_rows),seconds=report["seconds"],top=[(r["municipality"],r["radius_metrics"]["100"]["registered_ground_area_sum_m2"]) for r in place_values[:8]])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=BASE/"sets_10images/ASSETS.json")
    p.add_argument("--out",type=Path,default=DEFAULT_OUT)
    a = p.parse_args()
    with threadpool_limits(2): run(a.out,a.assets)
