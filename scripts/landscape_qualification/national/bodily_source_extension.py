"""Bound the release footprint and acquire dated neighboring Geofabrik sources.

This source helper never changes the accepted graph or model domain.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np
from pyproj import Transformer
from scipy.spatial import ConvexHull
from shapely import contains_xy, from_geojson, intersects_xy, union_all
from shapely.geometry import mapping, Polygon
from shapely.ops import transform


BASE = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101")
OUT = BASE / "solver_revision/connections/source_extension"
COUNTRIES = ("switzerland", "france", "italy", "germany", "austria", "liechtenstein")
DOWNLOAD_COUNTRIES = ("france", "italy", "germany", "austria", "liechtenstein")
SOURCE_SIZES = {"france": 5144091284, "italy": 2266763221, "germany": 4912921784,
                "austria": 819129723, "liechtenstein": 3532274}
STAGE = Path("/media/jubooz/DISK_1/landscape_qualification_20270101/geofabrik_neighbors_261229_v1")
FREE_FLOOR_BYTES = 50_000_000_000


def country_geometry(country: str):
    if country == "switzerland":
        path = BASE / "solver_revision/connections/switzerland_geojson_20270101.geojson"
    else:
        path = OUT / f"{country}.geojson"
    obj = json.loads(path.read_text())
    if obj["type"] == "FeatureCollection":
        geometries = [from_geojson(json.dumps(f["geometry"])) for f in obj["features"]]
        geom = union_all(geometries)
    elif obj["type"] == "Feature":
        geom = from_geojson(json.dumps(obj["geometry"]))
    else:
        geom = from_geojson(json.dumps(obj))
    projector = Transformer.from_crs(4326, 2056, always_xy=True)
    return transform(projector.transform, geom)


def footprint():
    geoms = {c: country_geometry(c) for c in COUNTRIES}
    source_union = union_all(list(geoms.values()))
    vertices = []
    counts = {"all": 0, "unsupported": 0, "uncovered": 0, "uncovered_unsupported": 0}
    bounds = [np.inf, np.inf, -np.inf, -np.inf]
    files = sorted((BASE / "domain").glob("chunk_*.npz"))
    if len(files) != 96:
        raise RuntimeError(f"Expected 96 domain chunks; found {len(files)}")
    for index, path in enumerate(files):
        with np.load(path) as z:
            e = z["capture_e"]
            n = z["capture_n"]
            status = z["status"]
            capture_id = z["capture_id"]
            source_code = z["source_code"]
            track = z["capture_track"]
        if not (len(e) == len(n) == len(status) == len(capture_id) == len(source_code) == len(track)):
            raise RuntimeError(f"Misaligned arrays: {path}")
        if not (np.isfinite(e).all() and np.isfinite(n).all()):
            raise RuntimeError(f"Nonfinite coordinates: {path}")
        points = np.column_stack((e, n))
        hull = ConvexHull(points)
        vertices.append(points[hull.vertices])
        inside = intersects_xy(source_union, e, n)
        missing = status == 4
        counts["all"] += len(e)
        counts["unsupported"] += int(missing.sum())
        counts["uncovered"] += int((~inside).sum())
        counts["uncovered_unsupported"] += int((~inside & missing).sum())
        bounds[0] = min(bounds[0], float(e.min()))
        bounds[1] = min(bounds[1], float(n.min()))
        bounds[2] = max(bounds[2], float(e.max()))
        bounds[3] = max(bounds[3], float(n.max()))
        if index % 12 == 0:
            print(f"footprint chunk {index + 1}/96; uncovered {counts['uncovered']}", flush=True)
    all_vertices = np.concatenate(vertices)
    hull = ConvexHull(all_vertices)
    hull_polygon = Polygon(all_vertices[hull.vertices])
    area = lambda geom: geom.area / 1_000_000
    b10 = hull_polygon.buffer(10_000)
    b50 = hull_polygon.buffer(50_000)
    receipt = {
        "population": counts,
        "release_bounds_lv95_m": bounds,
        "source_polygon_area_km2": {c: area(g) for c, g in geoms.items()},
        "source_union_area_km2": area(source_union),
        "release_convex_hull_area_km2": area(hull_polygon),
        "release_hull_buffer_10km_area_km2": area(b10),
        "release_hull_buffer_50km_area_km2": area(b50),
        "hull_inside_source_union_area_fraction": area(hull_polygon.intersection(source_union)) / area(hull_polygon),
        "hull_buffer_10km_inside_source_union_area_fraction": area(b10.intersection(source_union)) / area(b10),
        "hull_buffer_50km_inside_source_union_area_fraction": area(b50.intersection(source_union)) / area(b50),
        "source_polygon_date_caveat": "Official current polygons fetched 2027-01-01; archived PBF sources dated 2026-12-29.",
        "buffer_use": "Resource diagnostic only; neither buffer is adopted as a model field domain or model scale.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "release_hull_lv95.geojson").write_text(json.dumps(mapping(hull_polygon)))
    (OUT / "footprint_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2), flush=True)
    if counts["uncovered"]:
        raise RuntimeError("Full source union does not cover every release point. Do not acquire PBFs.")


def _url(country: str) -> str:
    return f"https://download.geofabrik.de/europe/{country}/{country}-261229.osm.pbf"


def _save_json_atomic(path: Path, obj: dict):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2))
    temporary.replace(path)


def acquire():
    bound = json.loads((OUT / "footprint_receipt.json").read_text())
    if bound["population"]["uncovered"] != 0:
        raise RuntimeError("Refusing acquisition: uncovered release points")
    registration = json.loads((OUT / "acquisition_registration.json").read_text())
    assert registration["registered_before_execution"]
    STAGE.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT / "acquisition_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
    else:
        receipt = {"stage": str(STAGE), "source_date": "2026-12-29",
                   "files": {}, "source_bytes_expected": sum(SOURCE_SIZES.values()),
                   "download_attempts": {}, "note": "No graph or field-domain mutation."}
    revision_time = datetime.fromisoformat(registration["deadline_revision"]["time_utc"])
    deadline_utc = revision_time + timedelta(minutes=int(registration["network_deadline_minutes"]))
    deadline = time.monotonic() + max(0, (deadline_utc - datetime.now(timezone.utc)).total_seconds())
    for country in DOWNLOAD_COUNTRIES:
        url = _url(country)
        expected_size = SOURCE_SIZES[country]
        filename = f"{country}-261229.osm.pbf"
        target = STAGE / filename
        partial = STAGE / (filename + ".part")
        if country in receipt["files"] and target.exists():
            print(f"reuse verified {country}: {target}", flush=True)
            continue
        if target.exists():
            raise RuntimeError(f"Unreceipted target exists; inspect before reuse: {target}")
        if shutil.disk_usage(STAGE).free - max(0, expected_size - (partial.stat().st_size if partial.exists() else 0)) < FREE_FLOOR_BYTES:
            raise RuntimeError("DISK_1 free-space floor would be crossed")
        mirror = registration["sources"][country]["pinned_mirror"]
        resolve = f"download.geofabrik.de:443:{mirror['ip']}"
        head = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--head", "--resolve", resolve, url],
            capture_output=True, text=True, timeout=30, check=True,
        )
        headers = {key.lower(): value.strip() for key, value in
                   (line.split(":", 1) for line in head.stdout.splitlines() if ":" in line)}
        content_length = int(headers["content-length"])
        modified = headers["last-modified"]
        etag = headers["etag"]
        resolved = url
        if (content_length != expected_size or modified != mirror["last_modified"] or
                etag != mirror["etag"] or headers.get("accept-ranges") != "bytes"):
            raise RuntimeError(f"Pinned source changed for {country}: {content_length}, {modified}, {etag}")
        with urllib.request.urlopen(url + ".md5", timeout=30) as response:
            md5_bytes = response.read(1024)
        match = re.fullmatch(rb"([0-9a-f]{32})\s+" + filename.encode() + rb"\s*", md5_bytes)
        if match is None:
            raise RuntimeError(f"Invalid official MD5 metadata for {country}")
        official_md5 = match.group(1).decode()
        (OUT / (filename + ".md5")).write_bytes(md5_bytes)
        attempts_done = int(receipt["download_attempts"].get(country, 0))
        if attempts_done >= 2:
            raise RuntimeError(f"One targeted retry already exhausted for {country}")
        for attempt in range(attempts_done, 2):
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise RuntimeError("30-minute network acquisition deadline reached")
            receipt["download_attempts"][country] = attempt + 1
            _save_json_atomic(receipt_path, receipt)
            existing = partial.stat().st_size if partial.exists() else 0
            print(f"download {country} attempt {attempt + 1}, offset {existing}/{expected_size}", flush=True)
            result = subprocess.run(
                ["curl", "--fail", "--location", "--resolve", resolve,
                 "--continue-at", "-", "--output", str(partial),
                 "--max-time", str(remaining), "--silent", "--show-error", url],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            )
            if result.returncode == 0 and partial.stat().st_size == expected_size:
                break
            print(f"download failed {country}: code={result.returncode}, size={partial.stat().st_size if partial.exists() else 0}, stderr={result.stderr[-300:]}", flush=True)
            if attempt == 1:
                raise RuntimeError(f"Exhausted one targeted retry for {country}")
        md5 = hashlib.md5()
        sha256 = hashlib.sha256()
        with partial.open("rb") as stream:
            while block := stream.read(16 * 1024 * 1024):
                md5.update(block)
                sha256.update(block)
        if md5.hexdigest() != official_md5:
            raise RuntimeError(f"Official MD5 mismatch for {country}; partial retained")
        import osmium
        reader = osmium.io.Reader(osmium.io.File(str(partial), "pbf"))
        pbf_timestamp = reader.header().get("osmosis_replication_timestamp")
        reader.close()
        if not pbf_timestamp.startswith("2026-12-29T"):
            raise RuntimeError(f"Unexpected internal PBF timestamp for {country}: {pbf_timestamp}")
        partial.replace(target)
        receipt["files"][country] = {"path": str(target), "url": url,
                                     "resolved_url": resolved, "bytes": expected_size,
                                     "last_modified": modified, "official_md5": official_md5,
                                     "etag": etag, "pinned_mirror_ip": mirror["ip"],
                                     "computed_md5": md5.hexdigest(), "sha256": sha256.hexdigest(),
                                     "pbf_replication_timestamp": pbf_timestamp,
                                     "verified": True}
        receipt["free_bytes_after_file"] = shutil.disk_usage(STAGE).free
        _save_json_atomic(receipt_path, receipt)
        print(f"verified {country}: {sha256.hexdigest()}, free {receipt['free_bytes_after_file']}", flush=True)
    receipt["complete"] = len(receipt["files"]) == 5
    _save_json_atomic(receipt_path, receipt)


if __name__ == "__main__":
    if sys.argv[1:] == ["footprint"]:
        footprint()
    elif sys.argv[1:] == ["acquire"]:
        acquire()
    else:
        raise SystemExit("usage: bodily_source_extension.py footprint|acquire")
