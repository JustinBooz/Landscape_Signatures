#!/usr/bin/env python3
"""Bounded development-only Zug image preparation and frozen CPU2112 inference.

Uses the existing corrected panorama producer and the existing national upload
encoder. No public service, model modification, GPU, or final-test claim.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "v2_data/zug_wsl_20261102"
PRODUCER = ROOT / "scripts/archive_ingestion/reproject_fix.py"
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def optional_text(value):
    return None if pd.isna(value) else str(value)


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def spatial_selection(frame, count):
    """Label-blind deterministic rounds over provider × occupied 500 m cells."""
    d = frame.copy()
    d["_stratum"] = (d.provider.astype(str) + ":" + np.floor(d.e / 500).astype(int).astype(str)
                     + ":" + np.floor(d.n / 500).astype(int).astype(str))
    d["_rank"] = [digest(["zug-development-20261102", p, str(i)]) for p, i in zip(d.provider, d.provider_id)]
    d = d.sort_values(["_stratum", "_rank"])
    d["_round"] = d.groupby("_stratum").cumcount()
    return d.sort_values(["_round", "_rank"]).head(count).drop(columns=["_stratum", "_rank", "_round"])


def manifest_selection(candidates, manifest, previous, include_panoramas):
    """Use every requested capture exactly once, in frozen manifest order."""
    keys = ["provider", "provider_id"]
    if not set(keys).issubset(manifest.columns) or manifest.empty or len(manifest) > 1000:
        raise ValueError("Capture manifest requires 1–1000 provider/provider_id rows")
    wanted = manifest[keys].copy()
    if wanted.isna().any().any() or wanted.duplicated(keys).any():
        raise ValueError("Capture manifest has missing or duplicate identities")
    wanted = wanted.astype(str)
    if not wanted.provider.isin(["mapillary", "apple", "google"]).all():
        raise ValueError("Capture manifest contains an unsupported provider")
    if any(tuple(row) in previous for row in wanted.itertuples(index=False, name=None)):
        raise ValueError("Capture manifest includes a previously prepared development capture")
    selected = wanted.merge(candidates, on=keys, how="left", validate="1:1", sort=False, indicator=True)
    if not selected._merge.eq("both").all():
        raise ValueError("Capture manifest includes missing acquisition identities; no reselection")
    if not selected.status.eq("downloaded").all() or not selected.held.eq(0).all():
        raise ValueError("Capture manifest includes held or not-downloaded captures; no reselection")
    if not include_panoramas and selected.is_pano.any():
        raise ValueError("Capture manifest includes panoramas; --include-panoramas is required")
    if {"e", "n"}.issubset(manifest.columns):
        xy = selected[["e", "n"]].to_numpy(float)
        expected = manifest[["e", "n"]].to_numpy(float)
        if not np.isfinite(xy).all() or not np.isfinite(expected).all() or np.any(np.linalg.norm(xy-expected, axis=1) > .01):
            raise ValueError("Capture coordinates changed from the frozen manifest")
    return selected.drop(columns="_merge")


def checked_assets(assets, bulk):
    out = {}
    for row in assets.itertuples():
        path = (bulk / row.path).resolve()
        if bulk.resolve() not in path.parents:
            raise ValueError("Asset path escapes acquisition root")
        if not path.is_file() or path.stat().st_size != row.bytes or sha(path) != row.sha256:
            raise ValueError(f"Acquisition asset missing or corrupt: {row.provider}/{row.provider_id}/{row.part}")
        out[str(row.part)] = {"path": str(path), "sha256": row.sha256, "bytes": int(row.bytes)}
    return out


def producer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("zug_existing_reproject", PRODUCER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepared_views(row, assets, metadata, folder, module):
    """Return canonical projected/native files; refuse unsupported geometry."""
    from PIL import Image
    provider, pid = str(row.provider), str(row.provider_id)
    if provider == "mapillary" and not bool(row.is_pano):
        a = assets.get("native_2048")
        if a is None:
            raise ValueError("Native Mapillary asset absent")
        with Image.open(a["path"]) as im:
            im.verify()
        return [dict(view="native", input_path=a["path"], input_sha256=a["sha256"],
                     framing="original non-panorama image; encoder's bound centre-crop operator",
                     fov_deg=None, source_assets=[a])]
    images = []
    if provider in ("mapillary", "google"):
        if len(assets) != 1:
            raise ValueError("Expected one complete panorama asset")
        a = next(iter(assets.values()))
        if provider == "google" and Path(a["path"]).suffix.lower() != ".png":
            raise ValueError("Google stitched source must be lossless PNG; no intermediate JPEG re-encode")
        with Image.open(a["path"]) as im:
            equi = im.convert("RGB")
            if equi.width != 2 * equi.height:
                raise ValueError("Panorama is not a documented complete 2:1 equirectangular source")
            for degrees in (0, 90, 180, 270):
                images.append((f"yaw{degrees}_fov90", module.equi_to_pers(equi, math.radians(degrees), 90.),
                               90., dict(projection="reproject_fix.equi_to_pers", yaw_rad=math.radians(degrees)), [a]))
    elif provider == "apple":
        cameras = metadata.get("camera_metadata")
        if not isinstance(cameras, list) or len(cameras) < 4:
            raise ValueError("Exact per-face Apple camera_metadata absent; no donor/fallback calibration")
        import pillow_heif
        pillow_heif.register_heif_opener()
        for face in range(4):
            a = assets.get(f"face{face}")
            lens = cameras[face].get("lens_projection", {})
            values = [lens.get(k) for k in ("fov_s", "fov_h", "cy")]
            if a is None or any(v is None or not math.isfinite(float(v)) for v in values):
                raise ValueError("Incomplete Apple face/calibration record")
            if not 0 < float(values[0]) <= 2*math.pi or not 0 < float(values[1]) <= math.pi:
                raise ValueError("Apple calibration angular range invalid")
            with Image.open(a["path"]) as im:
                projected, fov = module._apple_face_to_rect_p(im.convert("RGB"), *map(float, values))
            if not 0 < fov <= 72:
                raise ValueError("Apple achieved FOV invalid")
            images.append((f"face{face}_fov_capped", projected, fov,
                           dict(projection="reproject_fix._apple_face_to_rect_p", face=face,
                                exact_lens_projection=dict(zip(("fov_s", "fov_h", "cy"), values))), [a]))
    else:
        raise ValueError("No registered projection for this provider")
    result = []
    folder.mkdir(parents=True, exist_ok=True)
    for name, im, fov, projection, source in images:
        if im.size != (518, 518):
            raise ValueError("Canonical projection did not return 518-square pixels")
        flags = module.crop_qc_flags(np.asarray(im))
        if "magenta_glitch" in flags:
            raise ValueError("Existing corpus corruption gate: magenta source glitch")
        path = folder / f"{name}.jpg"
        buffer = io.BytesIO()
        im.save(buffer, format="JPEG", quality=90)
        data = buffer.getvalue()
        if path.exists() and path.read_bytes() != data:
            raise ValueError("Existing canonical crop differs; choose a new development generation")
        if not path.exists():
            path.write_bytes(data)
        result.append(dict(view=name, input_path=str(path.resolve()), input_sha256=sha(path),
                           framing="registered corrected panorama crop, JPEG quality90", fov_deg=float(fov),
                           projection=projection, qc_flags=flags, source_assets=source))
    return result


def prepare(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = getattr(args, "capture_manifest", None)
    manifest = pd.read_parquet(manifest_path) if manifest_path else None
    contract = dict(schema="zug-new-images-development-v1", code_sha256=sha(__file__),
                    projection_sha256=sha(PRODUCER), requested_captures=args.captures,
                    selection="fixed hash rounds across provider × 500m cells; no WSL labels or scores",
                    provider=args.provider, include_panoramas=args.include_panoramas,
                    model=MODEL, role="development; not final blind test",
                    runtime={p: importlib.metadata.version(p) for p in ("Pillow", "numpy", "equilib", "pillow-heif")})
    if manifest is not None:
        contract.update(requested_captures=len(manifest), provider="capture_manifest",
                        selection="Exact frozen manifest identities and order; no reselection or replacement",
                        capture_manifest=dict(path=str(manifest_path.resolve()), sha256=sha(manifest_path)))
    done = out / "PREPARED.json"
    if done.exists():
        old = json.loads(done.read_text())
        if old["contract"] != contract:
            raise ValueError("Prepared generation contract changed; use another output directory")
        for record in old["views"]:
            if sha(record["input_path"]) != record["input_sha256"]:
                raise ValueError("Prepared image changed")
        return old
    # Bind the actual atomic export bytes read, even while collection continues.
    candidate_bytes = (args.work / "candidates.parquet").read_bytes()
    asset_bytes = (args.work / "assets.parquet").read_bytes()
    candidates = pd.read_parquet(io.BytesIO(candidate_bytes))
    assets = pd.read_parquet(io.BytesIO(asset_bytes))
    if manifest is None:
        good = candidates[(candidates.status == "downloaded") & (candidates.held == 0)
                          & (candidates.provider == args.provider)].copy()
        if not args.include_panoramas:
            good = good[good.is_pano == 0]
        if good.empty:
            raise ValueError("No downloaded new-to-local-inventory images eligible for the requested development cohort")
        selected = spatial_selection(good, args.captures)
        expected_records = {}
    else:
        previous = set()
        for path in (args.work / "new_images").glob("*/PREPARED.json"):
            if path.parent.resolve() == out.resolve():
                continue
            previous.update((str(v["provider"]), str(v["provider_id"]))
                            for v in json.loads(path.read_text()).get("views", []))
        selected = manifest_selection(candidates, manifest, previous, args.include_panoramas)
        expected_records = {(str(r["provider"]), str(r["provider_id"])): r for r in manifest.to_dict("records")}
    # The acquisition held flag is checked again against the complete national
    # catalogue, independent of the AOI-limited inventory.
    import pyarrow.parquet as pq
    held_path = args.work / "held_national_provider_ids.parquet"
    held_receipt = json.loads(held_path.with_suffix('.json').read_text())
    if sha(held_path) != held_receipt["sha256"]:
        raise ValueError("National identity catalogue changed")
    held_ids = selected.provider_id.astype(str).tolist()
    held_ids += selected.loc[selected.provider == "apple", "provider_id"].str.split("_").str[0].tolist()
    held = pq.read_table(held_path, filters=[("provider_id", "in", held_ids)]).to_pandas()
    held_keys = set(zip(held.provider.astype(str), held.provider_id.astype(str)))
    if any((str(p), str(i)) in held_keys or (p == "apple" and (p, str(i).split("_")[0]) in held_keys)
           for p, i in zip(selected.provider, selected.provider_id)):
        raise ValueError("Development cohort includes a nationally held capture")
    db = sqlite3.connect(f"file:{args.work/'acquisition.sqlite'}?mode=ro", uri=True)
    views, rejected = [], []
    module = producer() if selected.is_pano.any() else None
    for row in selected.itertuples():
        try:
            source_assets = assets[(assets.provider == row.provider) & (assets.provider_id == row.provider_id)]
            a = checked_assets(source_assets, args.bulk)
            native = db.execute("select metadata from candidates where provider=? and provider_id=?",
                                (row.provider, str(row.provider_id))).fetchone()
            metadata = json.loads(native[0]) if native else {}
            expected = expected_records.get((str(row.provider), str(row.provider_id)), {})
            if "metadata_record_sha256" in expected and digest(metadata) != expected["metadata_record_sha256"]:
                raise ValueError("Exact native metadata changed from the frozen manifest")
            if "source_assets_sha256" in expected and digest(source_assets.to_dict("records")) != expected["source_assets_sha256"]:
                raise ValueError("Source asset manifest changed from the frozen manifest")
            if row.provider == "mapillary":
                exact = metadata.get("exact_image_metadata", {})
                camera_type = exact.get("camera_type")
                if camera_type == "spherical" and not bool(row.is_pano):
                    raise ValueError("Exact spherical camera conflicts with native-image candidate flag")
            key = digest([row.provider, str(row.provider_id)])[:24]
            generated = prepared_views(row, a, metadata, out / "crops" / key, module)
            if "expected_views" in expected and len(generated) != int(expected["expected_views"]):
                raise ValueError("Prepared view count differs from the frozen manifest")
            for view in generated:
                views.append(dict(provider=str(row.provider), provider_id=str(row.provider_id),
                                  capture_key=f"{row.provider}:{row.provider_id}",
                                  e=float(row.e), n=float(row.n), captured_at=optional_text(row.captured_at),
                                  sequence_id=optional_text(row.sequence_id), role="development",
                                  novelty="provider capture absent from complete national catalogue; cross-provider/campaign and backbone-pretraining exposure not established",
                                  view_key=digest([row.provider, str(row.provider_id), view["view"]]), **view))
        except ValueError as ex:
            rejected.append(dict(provider=str(row.provider), provider_id=str(row.provider_id), reason=str(ex)))
    db.close()
    if not views or (manifest is not None and rejected):
        write(out / "REFUSED.json", dict(contract=contract, rejected=rejected))
        raise ValueError("Frozen cohort preparation incomplete; see REFUSED.json; no reselection")
    if manifest is not None and len({v["capture_key"] for v in views}) != len(manifest):
        raise ValueError("Frozen cohort capture count differs")
    result = dict(complete=True, restricted=True, contract=contract,
                  created_utc=datetime.now(timezone.utc).isoformat(), views=views, rejected=rejected,
                  candidate_snapshot_sha256=hashlib.sha256(candidate_bytes).hexdigest(),
                  asset_snapshot_sha256=hashlib.sha256(asset_bytes).hexdigest(),
                  national_identity_catalogue_sha256=held_receipt["sha256"],
                  limitations=["The cohort is development material and has no final-test status.",
                               "Projection calls reuse the corpus implementation; cross-runtime pixel parity is not assumed.",
                               "Source geometry and acquisition/campaign dependence still require audit before scientific inference."])
    write(done, result)
    return result


def national(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "scripts/landscape_index"))
    import unseen
    prepared = json.loads((args.output / "PREPARED.json").read_text())
    if prepared["contract"]["code_sha256"] != sha(__file__):
        raise ValueError("Development adapter changed after cohort preparation")
    if unseen.MODEL != MODEL:
        raise ValueError("Frozen national model changed")
    rows, scores = [], []
    for view in prepared["views"]:
        if sha(view["input_path"]) != view["input_sha256"]:
            raise ValueError("Prepared source changed")
        started = time.monotonic()
        folder = args.output / "national" / view["view_key"]
        result = unseen.encode(view["input_path"], folder)
        if result["input_sha256"] != view["input_sha256"]:
            raise ValueError("National encoder scored different bytes")
        record = {k: view[k] for k in ("provider", "provider_id", "capture_key", "view_key", "view", "e", "n", "role", "novelty")}
        record.update(status=result["status"], n_usable=int(result["n_usable"]),
                      result_path=str((folder / "result.json").resolve()), result_sha256=sha(folder / "result.json"),
                      producer_contract=result["provenance"]["contract"],
                      numerical_compatibility=result["compatibility"]["status"], seconds=time.monotonic()-started)
        score = np.asarray(result.get("scores", [np.nan]*2112), np.float64)
        if score.shape != (2112,):
            raise ValueError("Unexpected national feature dimensions")
        rows.append(record)
        scores.append(score)
        print(json.dumps(dict(view=view["view_key"], status=result["status"], n_usable=result["n_usable"],
                              seconds=round(record["seconds"], 2))), flush=True)
    pd.DataFrame(rows).to_parquet(args.output / "national_views.parquet", index=False)
    np.save(args.output / "national_scores.npy", np.stack(scores), allow_pickle=False)
    receipt = dict(complete=True, restricted=True, model=MODEL, role="development",
                   prepared_sha256=sha(args.output / "PREPARED.json"),
                   counts=pd.Series([r["status"] for r in rows]).value_counts().to_dict(),
                   compatibility=unseen.COMPATIBILITY,
                   outputs={name: sha(args.output / name) for name in ("national_views.parquet", "national_scores.npy")},
                   limitation="Frozen national state with measured CPU/corpus numerical drift; no WSL recovery or independent transfer claim.")
    write(args.output / "NATIONAL_COMPLETE.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "national-cpu"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--bulk", type=Path, default=Path("/media/jubooz/Data_2/zug_wsl_20261102"))
    parser.add_argument("--output", type=Path, default=WORK / "new_images/development001")
    parser.add_argument("--provider", choices=("mapillary", "apple", "google"), default="mapillary")
    parser.add_argument("--captures", type=int, default=12)
    parser.add_argument("--include-panoramas", action="store_true")
    parser.add_argument("--capture-manifest", type=Path,
                        help="Exact frozen provider/provider_id parquet; no replacement or reselection (up to 1000 captures)")
    args = parser.parse_args()
    if args.capture_manifest is None and (args.captures < 1 or args.captures > 100):
        parser.error("This development adapter accepts 1–100 captures per frozen generation")
    result = prepare(args) if args.mode == "prepare" else national(args)
    print(json.dumps({k: v for k, v in result.items() if k not in ("views", "contract", "compatibility")}, indent=2))
