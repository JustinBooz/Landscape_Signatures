#!/usr/bin/env python3
"""Read-only acquisition audit and a frozen, unscored development proposal.

Copies exported tables, reads native camera records for those downloaded IDs,
and retains every overlapping POLY label. No network, reprojection, or encoder.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer
import shapely

from inventory import membership_bits
from new_images import WORK, sha, digest, write, spatial_selection


def camera_record(row, metadata, transformer):
    """Audit source-record geometry and the exact adapter's projection inputs."""
    reason = []
    e = n = None
    views = 0
    camera = None
    fovs = []
    if row.provider == "mapillary":
        exact = metadata.get("exact_image_metadata", {})
        coordinates = (exact.get("geometry") or {}).get("coordinates") or []
        if str(exact.get("id")) != str(row.provider_id) or len(coordinates) != 2:
            reason.append("exact_image_identity_or_geometry_absent")
        else:
            e, n = transformer.transform(*coordinates)
        camera = exact.get("camera_type")
        explicit = exact.get("is_pano")
        kind = True if camera in ("spherical", "equirectangular") else False if camera in ("perspective", "fisheye", "brown", "radial") else None
        if isinstance(explicit, bool) and kind is not None and explicit != kind:
            reason.append("conflicting_panorama_metadata")
        pano = explicit if isinstance(explicit, bool) else kind
        if pano is None:
            reason.append("unknown_panorama_geometry")
        elif bool(row.is_pano) != pano:
            reason.append("panorama_flag_disagrees_with_exact_metadata")
        else:
            views = 4 if pano else 1
    elif row.provider == "apple":
        try:
            pid, build = str(row.provider_id).split("_")
            if str(metadata.get("id")) != pid or str(metadata.get("build_id")) != build:
                reason.append("apple_identity_mismatch")
            e, n = transformer.transform(float(metadata["lon"]), float(metadata["lat"]))
        except (KeyError, ValueError, TypeError):
            reason.append("exact_panorama_identity_or_geometry_absent")
        cameras = metadata.get("camera_metadata")
        if not isinstance(cameras, list) or len(cameras) < 4:
            reason.append("apple_exact_camera_metadata_absent")
        else:
            for face in range(4):
                lens = cameras[face].get("lens_projection") or {}
                try:
                    s, h, cy = [float(lens[k]) for k in ("fov_s", "fov_h", "cy")]
                    if not all(math.isfinite(v) for v in (s,h,cy)) or not 0 < s <= 2*math.pi or not 0 < h <= math.pi:
                        raise ValueError("invalid_lens")
                    fov = min(2*math.degrees(h/2-cy)*.95, math.degrees(s)*.95, 72.)
                    if not 0 < fov <= 72:
                        raise ValueError("invalid_fov")
                    fovs.append(fov)
                except (KeyError, ValueError, TypeError):
                    reason.append(f"apple_face{face}_unsupported_calibration")
            if len(fovs) == 4:
                views = 4
    else:
        reason.append("provider_not_audited_by_this_adapter")
    if e is None or n is None or not np.isfinite([e,n]).all():
        reason.append("exact_coordinate_unavailable")
        e, n, distance = float(row.e), float(row.n), None
    else:
        distance = float(np.hypot(e-row.e, n-row.n))
        if distance > .01:
            reason.append("candidate_position_differs_from_exact_record")
    return dict(e=float(e), n=float(n), coordinate_delta_m=distance,
                camera_type=camera, expected_views=views, achieved_apple_fovs=fovs,
                preflight_reasons=reason, metadata_record_sha256=digest(metadata))


def counts(frame, stage, codes, names):
    result = []
    for provider, group in frame.groupby("provider", sort=True):
        for j, code in enumerate(codes):
            part = group[(group.wsl_poly_bits.to_numpy(np.uint32) & (1 << j)) != 0]
            result.append(dict(stage=stage, provider=provider, code=code, name=names[code],
                               captures=len(part), cells_500m=part.cell500.nunique(),
                               cells_1000m=part.cell1000.nunique(),
                               known_sequences=part.sequence_id.dropna().nunique(),
                               dates=part.captured_at.fillna("").str[:10].replace("",np.nan).nunique()))
    return result


def add_cells(frame):
    for width in (500,1000):
        frame[f"cell{width}"] = ((np.floor(frame.e/width).astype(np.int64).astype(str)) + ":"
                                   + np.floor(frame.n/width).astype(np.int64).astype(str))


def run(args):
    target = args.output
    if target.exists():
        raise ValueError("Use a fresh timestamped audit output to preserve the snapshot")
    target.mkdir(parents=True)
    # Each export is atomically replaced by acquisition. Downloaded rows are
    # admitted here only when all their asset rows exist in the copied manifest.
    for name in ("candidates.parquet", "assets.parquet", "acquisition_counts.json"):
        (target/name).write_bytes((args.work/name).read_bytes())
    candidates = pd.read_parquet(target/"candidates.parquet")
    assets = pd.read_parquet(target/"assets.parquet")
    reference = json.loads((args.work/"reference_inventory.json").read_text())
    spec = reference["layers"]["POLY"]
    if sha(spec["path"]) != spec["sha256"]:
        raise ValueError("WSL POLY source changed")
    geo = gpd.read_file(spec["path"]).to_crs(2056).dissolve("lt").geometry
    geometries = [geo.loc[code] for code in spec["class_order"]]
    candidates["wsl_poly_bits"] = membership_bits(shapely.points(candidates.e,candidates.n), geometries)
    add_cells(candidates)
    downloaded = candidates[(candidates.status=="downloaded") & (candidates.held==0)].copy()
    db = sqlite3.connect(f"file:{(args.work/'acquisition.sqlite').resolve()}?mode=ro", uri=True, timeout=2)
    transformer = Transformer.from_crs(4326,2056,always_xy=True)
    audit = []
    grouped_assets = {k:g for k,g in assets.groupby(["provider","provider_id"])}
    for row in downloaded.itertuples(index=False):
        native = db.execute("select metadata from candidates where provider=? and provider_id=?",
                            (row.provider,str(row.provider_id))).fetchone()
        metadata = json.loads(native[0]) if native else {}
        record = camera_record(row, metadata, transformer)
        aa = grouped_assets.get((row.provider,row.provider_id), assets.iloc[:0])
        parts = set(aa.part)
        needed = {"face0","face1","face2","face3"} if row.provider=="apple" else {"native_2048"}
        if parts != needed:
            record["preflight_reasons"].append("incomplete_or_unexpected_source_asset_parts")
        for a in aa.itertuples():
            path = (args.bulk/a.path).resolve()
            if args.bulk.resolve() not in path.parents or not path.is_file() or path.stat().st_size != a.bytes:
                record["preflight_reasons"].append("source_asset_missing_or_size_changed")
        record.update(provider=row.provider, provider_id=row.provider_id, asset_parts=len(aa),
                      asset_bytes=int(aa.bytes.sum()), source_assets_sha256=digest(aa.to_dict("records")))
        audit.append(record)
    db.close()
    checked = pd.DataFrame(audit)
    downloaded = downloaded.drop(columns=["e","n"]).merge(checked,on=["provider","provider_id"],validate="1:1")
    downloaded["wsl_poly_bits"] = membership_bits(shapely.points(downloaded.e,downloaded.n),geometries)
    add_cells(downloaded)
    downloaded["preflight_ready"] = downloaded.preflight_reasons.map(len)==0
    held_path = args.work/"held_national_provider_ids.parquet"
    held_receipt = json.loads(held_path.with_suffix(".json").read_text())
    if sha(held_path) != held_receipt["sha256"]:
        raise ValueError("National provider-ID catalogue changed")
    ids = downloaded.provider_id.astype(str).tolist()
    ids += downloaded.loc[downloaded.provider=="apple","provider_id"].str.split("_").str[0].tolist()
    held = pq.read_table(held_path,filters=[("provider_id","in",ids)]).to_pandas()
    held_keys = set(zip(held.provider.astype(str),held.provider_id.astype(str)))
    downloaded["national_id_overlap"] = [
        (p,str(i)) in held_keys or (p=="apple" and (p,str(i).split("_")[0]) in held_keys)
        for p,i in zip(downloaded.provider,downloaded.provider_id)]
    downloaded["preflight_ready"] &= ~downloaded.national_id_overlap
    # Remove already scored development captures from the *proposed* follow-up.
    used = set()
    prepared_views = []
    for path in sorted((args.work/"new_images").glob("*/PREPARED.json")):
        d = json.loads(path.read_text())
        for view in d.get("views",[]):
            used.add((view["provider"],view["provider_id"]))
            prepared_views.append(dict(provider=view["provider"],provider_id=view["provider_id"],view=view["view"],cohort=path.parent.name))
    downloaded["already_prepared"] = [(p,str(i)) in used for p,i in zip(downloaded.provider,downloaded.provider_id)]
    proposal=[]
    for provider, count in (("mapillary",256),("apple",32)):
        eligible = downloaded[(downloaded.provider==provider)&downloaded.preflight_ready&~downloaded.already_prepared]
        if len(eligible):
            proposal.append(spatial_selection(eligible,count))
    proposal=pd.concat(proposal,ignore_index=True) if proposal else downloaded.iloc[:0]
    tables = counts(candidates[candidates.held==0],"available_metadata_provisional_coordinates",spec["class_order"],spec["class_names"])
    tables += counts(downloaded,"downloaded_exact_records",spec["class_order"],spec["class_names"])
    tables += counts(downloaded[downloaded.preflight_ready],"projection_preflight_ready",spec["class_order"],spec["class_names"])
    tables += counts(proposal,"proposed_development002",spec["class_order"],spec["class_names"])
    classes = pd.DataFrame(tables)
    downloaded.to_parquet(target/"downloaded_captures.parquet",index=False)
    proposal.to_parquet(target/"proposed_development002.parquet",index=False)
    classes.to_parquet(target/"per_type_support.parquet",index=False)
    classes.to_csv(target/"per_type_support.csv",index=False)
    pd.DataFrame(prepared_views).to_parquet(target/"already_prepared_views.parquet",index=False)
    provider=[]
    for p,g in downloaded.groupby("provider"):
        valid=g[g.preflight_ready]
        pp=proposal[proposal.provider==p]
        provider.append(dict(provider=p, downloaded_captures=len(g), downloaded_source_parts=int(g.asset_parts.sum()),
            occupied_500m_cells=int(g.cell500.nunique()), occupied_1000m_cells=int(g.cell1000.nunique()),
            known_poly_captures=int((g.wsl_poly_bits!=0).sum()), unknown_poly_captures=int((g.wsl_poly_bits==0).sum()),
            overlap_captures=int(g.wsl_poly_bits.map(lambda b:int(b).bit_count()>1).sum()),
            supported_types=int(sum(bool((g.wsl_poly_bits.to_numpy()&(1<<i)).any()) for i in range(15))),
            preflight_ready_captures=len(valid), preflight_unsupported_captures=len(g)-len(valid),
            potential_canonical_views=int(valid.expected_views.sum()), already_prepared_captures=int(g.already_prepared.sum()),
            known_sequences=int(g.sequence_id.dropna().nunique()),capture_dates=int(g.captured_at.fillna("").str[:10].nunique()),
            national_id_overlap=int(g.national_id_overlap.sum()),
            proposed_captures=len(pp),proposed_views=int(pp.expected_views.sum()),proposed_500m_cells=int(pp.cell500.nunique()),
            proposal_unknown_poly=int((pp.wsl_poly_bits==0).sum())))
    outputs=["downloaded_captures.parquet","proposed_development002.parquet","per_type_support.parquet","per_type_support.csv","already_prepared_views.parquet"]
    result=dict(complete=True,restricted=True,created_utc=datetime.now(timezone.utc).isoformat(),
        source_export=json.loads((target/"acquisition_counts.json").read_text())["written"],
        providers=provider, class_order=spec["class_order"],
        preflight_reasons=downloaded.preflight_reasons.explode().dropna().value_counts().to_dict(),
        inputs={n:sha(target/n) for n in ("candidates.parquet","assets.parquet","acquisition_counts.json")},
        bindings=dict(code_sha256=sha(__file__),reference_sha256=sha(args.work/"reference_inventory.json"),national_catalogue_sha256=held_receipt["sha256"]),
        outputs={n:sha(target/n) for n in outputs},
        proposal=dict(role="unscored development proposal, not a final test",mapillary_limit=256,apple_limit=32,
            selection="Existing deterministic hash rounds over provider × occupied 500m cells; labels and scores do not influence selection. Already prepared captures excluded.",
            runtime="CPU2112 historically 18–28 seconds per canonical view; native7B existing adapter reloads worker per view. Exact current runtime not promised."),
        limitations=["Metadata coverage includes provisional coordinates; downloaded rows use checked exact native records and every overlapping POLY membership.",
            "Downloaded original assets and projection preflight are not generated canonical crops or model-supported profiles. No new images are projected or scored here.",
            "Asset manifest, path, and byte size are checked; existing acquisition hashes are bound but all image bytes are not reread or decoded by this audit.",
            "Apple camera inputs are tested for availability and the registered FOV formula; projection pixels and corruption gates still require the existing adapter.",
            "500m/1000m occupied cells and capture dates are descriptive support, not proven independent units. Apple sequence/campaign independence is unresolved.",
            "Capture-ID absence does not establish absence of cross-provider, repeat-visit, or backbone-pretraining exposure.",
            "The copied export tables can straddle a live export; incomplete candidate/asset combinations are withheld from preflight readiness."])
    write(target/"DOWNLOADED_COVERAGE.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--bulk",type=Path,default=Path("/media/jubooz/Data_2/zug_wsl_20261102"))
    p.add_argument("--output",type=Path,required=True)
    print(json.dumps(run(p.parse_args()),indent=2))
