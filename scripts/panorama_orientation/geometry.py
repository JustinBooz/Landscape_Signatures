"""Bounded, resumable swissSURFACE3D COPC patches for panorama orientation.

COPC sources use spatial range requests. Legacy LAS/LAZ/ZIP sources are SHA256-verified
and cached once per km tile, then read in bounded point chunks without extraction.
No network activity occurs at import. ``radius_m`` describes an LV95 square
half-width; the caller decides which points within it support a camera. Returned
coverage rectangles describe available source extents, not ray visibility.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import zipfile
from typing import Any
from urllib.parse import urlparse

import laspy
import numpy as np
from laspy.copc import Bounds
from pyproj import Transformer
import requests

VERSION = "swisssurface_patch_v2"
STAC_URL = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d/items"


class GeometryError(RuntimeError):
    """An actionable refusal; ``code`` is stable for caller reporting."""
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_npz(path: Path, xyz: np.ndarray, classification: np.ndarray) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        np.savez_compressed(f, xyz=xyz, classification=classification)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        raise GeometryError("corrupt_metadata", str(path)) from exc


def _load_points(path: Path, expected_sha: str) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists() or _sha(path) != expected_sha:
        raise GeometryError("corrupt_cache", f"Missing or changed point payload: {path}")
    try:
        with np.load(path, allow_pickle=False) as f:
            xyz = f["xyz"]
            classification = f["classification"]
        if xyz.ndim != 2 or xyz.shape[1] != 3 or classification.shape != (len(xyz),) or not np.isfinite(xyz).all():
            raise ValueError("invalid dimensions or coordinates")
    except Exception as exc:
        raise GeometryError("corrupt_cache", f"Unreadable point arrays: {path}") from exc
    return xyz, classification


class _Ledger:
    def __init__(self, path: Path, caps: dict):
        self.path = path
        if path.exists():
            self.data = _read_json(path)
            if self.data.get("version") != VERSION or self.data.get("caps") != caps:
                raise GeometryError("budget_identity_changed", "Use the same ledger caps, or explicitly start a separate budget.")
        else:
            self.data = dict(version=VERSION, caps=caps, bytes_received=0, requests_started=0,
                             network_seconds=0.0, requests=[], outputs={})
            self.save()
        self.session = requests.Session()
        # No SDK retries; no redirects are accepted by request().
        self.session.mount("https://", requests.adapters.HTTPAdapter(max_retries=0))

    def save(self) -> None:
        _write_json(self.path, self.data)

    def request(self, url: str, max_bytes: int, *, headers=None, params=None, method="GET", sink=None) -> tuple[bytes, dict]:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "data.geo.admin.ch" or parsed.username or parsed.password:
            raise GeometryError("source_endpoint_refused", url)
        d, caps = self.data, self.data["caps"]
        if max_bytes < 0 or d["bytes_received"] + max_bytes > caps["byte_cap"]:
            raise GeometryError("byte_budget_exhausted", f"Next response upper bound {max_bytes} bytes exceeds remaining budget.")
        if d["requests_started"] >= caps["max_requests"]:
            raise GeometryError("request_budget_exhausted", "No requests remain in this shared ledger.")
        remaining_time = caps["total_network_s"] - d["network_seconds"]
        if remaining_time <= 0:
            raise GeometryError("network_time_exhausted", "Shared network time budget exhausted.")
        event = dict(url=url, method=method, params=params, range=(headers or {}).get("Range"), received_bytes=0,
                     status="started", started_unix=time.time())
        d["requests_started"] += 1
        d["requests"].append(event)
        self.save()  # Charge attempts before any network access.
        begin = time.monotonic()
        accounted = 0.0
        try:
            with self.session.request(method, url, params=params, headers=headers, allow_redirects=False, stream=True,
                                  timeout=(min(10.0, caps["timeout_s"], remaining_time),
                                           min(caps["timeout_s"], remaining_time))) as response:
                event["http_status"] = response.status_code
                response_headers = dict(response.headers)
                if response.status_code not in (200, 206):
                    raise GeometryError("source_http_error", f"HTTP {response.status_code}: {url}")
                if headers and "Range" in headers:
                    want = headers["Range"].removeprefix("bytes=")
                    if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {want}/"):
                        raise GeometryError("range_refused", f"Server did not honor exact range {want}")
                elif response.status_code != 200:
                    raise GeometryError("metadata_http_error", f"Expected metadata HTTP 200, got {response.status_code}")
                pieces = []
                response_hash = hashlib.sha256()
                for chunk in response.iter_content(65536):
                    elapsed = time.monotonic() - begin
                    d["network_seconds"] += elapsed - accounted
                    accounted = elapsed
                    d["bytes_received"] += len(chunk)
                    event["received_bytes"] += len(chunk)
                    self.save()  # Includes partial bodies and interrupted/error responses.
                    if event["received_bytes"] > max_bytes or d["bytes_received"] > caps["byte_cap"]:
                        raise GeometryError("response_overflow", "Response exceeded its reserved size; stream closed.")
                    if d["network_seconds"] > caps["total_network_s"]:
                        raise GeometryError("network_time_exhausted", "Time limit reached while streaming; stream closed.")
                    response_hash.update(chunk)
                    if sink is None:
                        pieces.append(chunk)
                    else:
                        sink.write(chunk)
                body = b"".join(pieces)
                if headers and "Range" in headers and event["received_bytes"] != max_bytes:
                    raise GeometryError("partial_range", "Incomplete range body; no point payload committed.")
                event.update(status="complete", body_sha256=response_hash.hexdigest())
                return body, response_headers
        except GeometryError:
            event["status"] = "refused"
            raise
        except requests.RequestException as exc:
            event.update(status="failed", error_type=type(exc).__name__)
            raise GeometryError("network_failure", f"{type(exc).__name__}; attempt and received bytes retained") from exc
        finally:
            elapsed = time.monotonic() - begin
            d["network_seconds"] += max(0, elapsed - accounted)
            event["seconds"] = elapsed
            self.save()


class _RangeFile:
    """Sequential, pinned exact-range reader; deliberately not laspy HttpRangeStream."""
    def __init__(self, url: str, ledger: _Ledger):
        self.url, self.ledger, self.pos = url, ledger, 0
        self.source_headers = {}
        self.total_size = None

    def seek(self, position, whence=io.SEEK_SET):
        if whence != io.SEEK_SET or position < 0:
            raise GeometryError("unsupported_seek", "COPC reader must use nonnegative absolute offsets")
        self.pos = position
        return position

    def tell(self):
        return self.pos

    def read(self, size):
        if size == 0:
            return b""
        if size < 0:
            raise GeometryError("unbounded_read", "Whole-file reads are prohibited")
        end = self.pos + size - 1
        headers = {"Range": f"bytes={self.pos}-{end}"}
        etag = self.source_headers.get("ETag")
        if etag and not etag.startswith("W/"):
            headers["If-Match"] = etag
        elif self.source_headers.get("Last-Modified"):
            headers["If-Unmodified-Since"] = self.source_headers["Last-Modified"]
        body, raw_headers = self.ledger.request(self.url, size, headers=headers)
        rh = requests.structures.CaseInsensitiveDict(raw_headers)
        pinned = {k: rh[k] for k in ["ETag", "Last-Modified"] if k in rh}
        total = int(rh["Content-Range"].split("/")[-1])
        if self.total_size is not None and (total != self.total_size or pinned != self.source_headers):
            raise GeometryError("source_changed", "COPC size or validators changed during read")
        self.total_size, self.source_headers = total, pinned
        self.pos += size
        return body

    def close(self):
        pass


def _legacy_asset(tile: dict, ledger: _Ledger, cache_dir: Path) -> tuple[Path, dict]:
    """One shared, hash-verified raw source; resumable byte stream, no ZIP extraction."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_sha = tile["source_sha256"]
    suffix = ".las.zip" if tile["kind"] == "las_zip" else Path(urlparse(tile["url"]).path).suffix
    target = cache_dir/(source_sha+suffix)
    receipt = target.with_name(target.name+".json")
    identity = _digest(dict(url=tile["url"], sha256=source_sha, kind=tile["kind"]))
    if receipt.exists():
        rec = _read_json(receipt)
        if rec.get("identity") != identity or not target.exists() or _sha(target) != source_sha:
            raise GeometryError("corrupt_source_cache", str(target))
        return target, rec
    if target.exists():
        # Recover a crash between the atomic source rename and receipt publication.
        if _sha(target) != source_sha:
            raise GeometryError("corrupt_source_cache", str(target))
        rec = dict(identity=identity, sha256=source_sha, url=tile["url"], bytes=target.stat().st_size,
                   recovery="STAC SHA256 verified committed source")
        _write_json(receipt, rec)
        return target, rec
    _, raw_headers = ledger.request(tile["url"], 0, method="HEAD")
    headers = requests.structures.CaseInsensitiveDict(raw_headers)
    try:
        size = int(headers["Content-Length"])
    except Exception as exc:
        raise GeometryError("source_size_missing", tile["url"]) from exc
    if size <= 0:
        raise GeometryError("source_size_invalid", str(size))
    validators = {k:headers[k] for k in ["ETag", "Last-Modified"] if k in headers}
    partial = target.with_name(target.name+".partial")
    partial_receipt = partial.with_name(partial.name+".json")
    offset = 0
    if partial.exists():
        old = _read_json(partial_receipt)
        if old.get("identity") != identity or old.get("validators") != validators or old.get("source_bytes") != size:
            raise GeometryError("changed_partial_source", str(partial))
        if old.get("partial_bytes") != partial.stat().st_size or old.get("partial_sha256") != _sha(partial):
            raise GeometryError("corrupt_partial_source", str(partial))
        offset = partial.stat().st_size
    if offset > size:
        raise GeometryError("source_size_invalid", "Partial file exceeds declared source size")
    req_headers = {}
    if validators.get("ETag") and not validators["ETag"].startswith("W/"):
        req_headers["If-Match"] = validators["ETag"]
    elif validators.get("Last-Modified"):
        req_headers["If-Unmodified-Since"] = validators["Last-Modified"]
    if offset:
        req_headers["Range"] = f"bytes={offset}-{size-1}"
    try:
        if offset < size:
            with partial.open("ab" if offset else "wb") as sink:
                _, response_headers = ledger.request(tile["url"], size-offset, headers=req_headers, sink=sink)
                sink.flush(); os.fsync(sink.fileno())
            received_headers = requests.structures.CaseInsensitiveDict(response_headers)
            if any(received_headers.get(k) != v for k, v in validators.items()):
                raise GeometryError("source_changed", "Legacy source validators changed during download")
        if partial.stat().st_size != size:
            raise GeometryError("partial_source_download", "Incomplete legacy source; verified partial retained for resume")
        if _sha(partial) != source_sha:
            raise GeometryError("source_checksum_mismatch", "Legacy payload differs from authoritative STAC SHA256")
        os.replace(partial, target)
        rec = dict(identity=identity, sha256=source_sha, url=tile["url"], bytes=size, validators=validators)
        _write_json(receipt, rec)
        if partial_receipt.exists():
            partial_receipt.unlink()
        return target, rec
    finally:
        if partial.exists():
            _write_json(partial_receipt, dict(identity=identity, validators=validators, source_bytes=size,
                        partial_bytes=partial.stat().st_size, partial_sha256=_sha(partial)))


def _legacy_points(tile: dict, ledger: _Ledger, cache_dir: Path, requested_bounds: list,
                   max_points: int, max_uncompressed_bytes: int) -> tuple[np.ndarray, np.ndarray, dict]:
    target, source_receipt = _legacy_asset(tile, ledger, cache_dir)
    archive = None
    source = None
    try:
        if tile["kind"] == "las_zip":
            archive = zipfile.ZipFile(target)
            entries = [z for z in archive.infolist() if not z.is_dir() and z.filename.lower().endswith((".las", ".laz"))]
            if len(entries) != 1:
                raise GeometryError("unsupported_archive", "Expected exactly one LAS/LAZ member")
            info = entries[0]
            if info.flag_bits & 1 or info.file_size > max_uncompressed_bytes or info.file_size <= 0:
                raise GeometryError("archive_logical_size_limit", f"Encrypted, empty or oversized LAS member: {info.file_size} bytes")
            source = archive.open(info)
            member = dict(name=info.filename, uncompressed_bytes=info.file_size, compressed_bytes=info.compress_size,
                          compression_method=info.compress_type)
        else:
            source = target.open("rb")
            member = None
        with laspy.open(source, closefd=False) as reader:
            header = reader.header
            logical_bytes = int(header.point_count)*int(header.point_format.size)
            if logical_bytes > max_uncompressed_bytes:
                raise GeometryError("point_logical_size_limit", f"LAS logical point bytes exceed cap: {logical_bytes}")
            crs = header.parse_crs()
            stac_crs = {v.get("proj:epsg") for v in tile["stac_item"].get("assets", {}).values() if v.get("href") == tile["url"]}
            if crs is not None and crs.to_epsg() != 2056:
                raise GeometryError("source_crs_mismatch", f"LAS header is {crs}")
            if crs is None and stac_crs != {2056}:
                raise GeometryError("source_crs_missing", "Neither LAS header nor source STAC binds EPSG:2056")
            left, bottom, right, top = requested_bounds
            xyz_chunks, cls_chunks, count = [], [], 0
            for points in reader.chunk_iterator(250_000):
                x, y = np.asarray(points.x), np.asarray(points.y)
                keep = (x >= left)&(x <= right)&(y >= bottom)&(y <= top)
                n = int(np.sum(keep))
                if count+n > max_points:
                    raise GeometryError("point_budget_exhausted", "Legacy crop exceeds point budget; reduce patch radius")
                if n:
                    xyz_chunks.append(np.column_stack([x[keep], y[keep], np.asarray(points.z)[keep]]))
                    cls_chunks.append(np.asarray(points.classification)[keep].copy())
                    count += n
            xyz = np.concatenate(xyz_chunks) if xyz_chunks else np.empty((0,3), dtype=np.float64)
            classification = np.concatenate(cls_chunks) if cls_chunks else np.empty(0, dtype=np.uint8)
            rectangle = [max(left,float(header.mins[0])), max(bottom,float(header.mins[1])),
                         min(right,float(header.maxs[0])), min(top,float(header.maxs[1]))]
            rec = dict(source=tile, source_cache=str(target), source_cache_receipt=source_receipt,
                       archive_member=member, source_file_bytes=target.stat().st_size,
                       source_point_format=int(header.point_format.id), source_dimensions=list(header.point_format.dimension_names),
                       crs=str(crs) if crs is not None else "EPSG:2056 from source STAC", header_bounds=[header.mins.tolist(),header.maxs.tolist()],
                       coverage_rectangle=rectangle, points=len(xyz), sampling="full source point density in spatial crop; COPC resolution parameter not applied to legacy source",
                       vertical_datum="LN02, source asset suffix EPSG:5728")
        return xyz, classification, rec
    except zipfile.BadZipFile as exc:
        raise GeometryError("invalid_zip", str(target)) from exc
    finally:
        if source is not None:
            source.close()
        if archive is not None:
            archive.close()


def _make_plan(e: float, n: float, radius: float, ledger: _Ledger, allowed_tiles=None) -> dict:
    transform = Transformer.from_crs(2056, 4326, always_xy=True)
    corners = [transform.transform(x, y) for x in [e-radius, e+radius] for y in [n-radius, n+radius]]
    bbox = [min(x for x, y in corners)-1e-6, min(y for x, y in corners)-1e-6,
            max(x for x, y in corners)+1e-6, max(y for x, y in corners)+1e-6]
    body, _ = ledger.request(STAC_URL, 2_000_000, params={"bbox": ",".join(map(str, bbox)), "limit": 100})
    try:
        obj = json.loads(body)
    except Exception as exc:
        raise GeometryError("invalid_stac", "STAC response is not JSON") from exc
    if any(link.get("rel") == "next" for link in obj.get("links", [])):
        raise GeometryError("metadata_scope_too_large", "STAC paginated; reduce radius instead of uncontrolled enumeration")
    expected = {(tx, ty) for tx in range(math.floor((e-radius)/1000), math.floor((e+radius)/1000)+1)
                for ty in range(math.floor((n-radius)/1000), math.floor((n+radius)/1000)+1)}
    grouped = {key: [] for key in expected}
    for item in obj.get("features", []):
        match = re.fullmatch(r"swisssurface3d_(\d{4})_(\d{4})-(\d{4})", item.get("id", ""))
        if not match:
            continue
        year, tx, ty = map(int, match.groups())
        if (tx, ty) in grouped:
            grouped[tx, ty].append((year, item))
    tiles, missing = [], []
    for (tx, ty), items in sorted(grouped.items()):
        if allowed_tiles is not None and [tx, ty] not in allowed_tiles:
            missing.append(dict(tile=[tx, ty], reason="outside_allowed_tile_scope"))
            continue
        if not items:
            missing.append(dict(tile=[tx, ty], reason="no_stac_item"))
            continue
        year, item = max(items, key=lambda v: v[0])
        assets = [a for a in item.get("assets", {}).values() if a.get("href", "").endswith((".copc.laz", ".las.zip", ".laz", ".las"))]
        copc = [a for a in assets if a["href"].endswith(".copc.laz")]
        if len(copc) == 1:
            asset, kind = copc[0], "copc"
        elif len(assets) == 1:
            asset = assets[0]
            kind = "las_zip" if asset["href"].endswith(".zip") else "las_laz"
        else:
            missing.append(dict(tile=[tx, ty], reason="latest_survey_has_no_unique_supported_asset", item_id=item["id"]))
            continue
        checksum = asset.get("checksum:multihash", "")
        source_sha = checksum[4:].lower() if checksum.lower().startswith("1220") and len(checksum) == 68 else None
        if kind != "copc" and source_sha is None:
            missing.append(dict(tile=[tx, ty], reason="legacy_asset_missing_sha256", item_id=item["id"]))
            continue
        tiles.append(dict(tile=[tx, ty], year=year, item_id=item["id"], url=asset["href"], kind=kind,
                          source_sha256=source_sha, stac_item_sha256=_digest(item), stac_item=item))
    for item in missing:
        tx, ty = item["tile"]
        item["bounds_lv95"] = [max(e-radius, tx*1000), max(n-radius, ty*1000),
                               min(e+radius, (tx+1)*1000), min(n+radius, (ty+1)*1000)]
    return dict(tiles=tiles, missing=missing, requested_bounds=[e-radius, n-radius, e+radius, n+radius],
                stac_response_sha256=hashlib.sha256(body).hexdigest(), queried_unix=time.time())


def fetch_patch(e, n, output_path, ledger_path, *, byte_cap=250_000_000, radius_m=160.0,
                resolution_m=0.30, max_requests=256, timeout_s=30.0, total_network_s=180.0,
                max_points=10_000_000, allowed_tiles=None, source_cache_dir=None,
                max_uncompressed_tile_bytes=2_000_000_000) -> dict:
    """Fetch or verify an LV95 point patch; COPC range query or shared legacy tile cache.

    Returns ``xyz``, ``classification``, ``provenance``, ``coverage_rectangles``,
    ``missing_coverage`` and ``cache_hit``. Source holes and unsupported tiles
    are retained explicitly. Empty results have an actionable status.
    Network/identity failures raise GeometryError; completed per-tile shards
    remain reusable. Budgets are cumulative across all calls sharing a ledger.
    """
    e, n, radius_m, resolution_m = map(float, (e, n, radius_m, resolution_m))
    if not all(math.isfinite(v) for v in [e, n, radius_m, resolution_m]) or not (0 < radius_m <= 500) or not (0.1 <= resolution_m <= 5):
        raise GeometryError("invalid_scope", "Finite LV95 coordinates, radius (0,500]m and resolution [0.1,5]m required")
    out, ledger_path = Path(output_path).resolve(), Path(ledger_path).resolve()
    if out.suffix != ".npz":
        raise GeometryError("invalid_output", "output_path must end in .npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    caps = dict(byte_cap=int(byte_cap), max_requests=int(max_requests), timeout_s=float(timeout_s), total_network_s=float(total_network_s))
    if min(caps.values()) <= 0 or max_points <= 0:
        raise GeometryError("invalid_budget", "Budgets must be positive")
    allowed_tiles = sorted([list(map(int, t)) for t in allowed_tiles]) if allowed_tiles is not None else None
    source_cache = Path(source_cache_dir).resolve() if source_cache_dir is not None else ledger_path.parent/"geometry_sources"
    config = dict(version=VERSION, code_sha256=_sha(Path(__file__)), e=e, n=n, radius_m=radius_m,
                  resolution_m=resolution_m, max_points=int(max_points), source="latest_survey_copc_or_legacy_sha256", crs="EPSG:2056", allowed_tiles=allowed_tiles,
                  max_uncompressed_tile_bytes=int(max_uncompressed_tile_bytes), source_cache_dir=str(source_cache))
    identity = _digest(config)
    receipt_path = out.with_suffix(".json")
    plan_path = out.with_suffix(".plan.json")
    with ledger_path.with_suffix(ledger_path.suffix+".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = _Ledger(ledger_path, caps)
        try:
            state = ledger.data["outputs"].get(str(out))
            if state and state["config_sha256"] != identity:
                raise GeometryError("changed_input", f"This output path is bound to a different center/config/code: {out}")
            if receipt_path.exists():
                rec = _read_json(receipt_path)
                if rec.get("config_sha256") != identity or rec.get("config") != config:
                    raise GeometryError("changed_input", "Cached receipt config/code differs")
                if not state or state.get("receipt_sha256") != _sha(receipt_path):
                    raise GeometryError("untrusted_cache", "Receipt lacks matching shared-ledger identity")
                xyz, classification = _load_points(out, rec["npz_sha256"])
                return dict(xyz=xyz, classification=classification, provenance=rec,
                            coverage_rectangles=rec["coverage_rectangles"], missing_coverage=rec["missing_coverage"], cache_hit=True)
            if out.exists():
                raise GeometryError("incomplete_commit", "Point file exists without a committed receipt; preserve and inspect it")
            if state and state.get("receipt_sha256"):
                raise GeometryError("corrupt_cache", "Previously committed receipt is missing")
            if plan_path.exists():
                plan = _read_json(plan_path)
                if not state or state.get("plan_sha256") != _sha(plan_path):
                    raise GeometryError("untrusted_plan", "Partial plan differs from ledger identity")
            else:
                if state and state.get("plan_sha256"):
                    raise GeometryError("corrupt_cache", "Pinned partial plan is missing")
                plan = _make_plan(e, n, radius_m, ledger, allowed_tiles)
                _write_json(plan_path, plan)
                state = dict(config_sha256=identity, plan_sha256=_sha(plan_path))
                ledger.data["outputs"][str(out)] = state
                ledger.save()
            shards = out.with_name(out.stem+".tiles")
            shards.mkdir(exist_ok=True)
            all_xyz, all_cls, sources, coverage = [], [], [], []
            count = 0
            for tile in plan["tiles"]:
                p = shards/(tile["item_id"]+".npz")
                j = p.with_suffix(".json")
                tile_key = _digest(dict(config_sha256=identity, source=tile))
                if j.exists():
                    rec = _read_json(j)
                    if rec.get("identity") != tile_key:
                        raise GeometryError("changed_source", f"Cached tile binding differs: {j}")
                    xyz, classification = _load_points(p, rec["npz_sha256"])
                else:
                    if p.exists():
                        raise GeometryError("incomplete_tile_commit", f"Point shard exists without receipt: {p}")
                    if tile["kind"] == "copc":
                        stream = _RangeFile(tile["url"], ledger)
                        with laspy.CopcReader(stream, http_num_threads=1) as reader:
                            header = reader.header
                            crs = header.parse_crs()
                            if crs is None or crs.to_epsg() != 2056:
                                raise GeometryError("source_crs_mismatch", f"Expected EPSG:2056, got {crs}")
                            bounds = Bounds(np.array([e-radius_m, n-radius_m, header.mins[2]]),
                                            np.array([e+radius_m, n+radius_m, header.maxs[2]]))
                            points = reader.query(bounds=bounds, resolution=resolution_m)
                            xyz = np.column_stack([points.x, points.y, points.z])
                            classification = np.asarray(points.classification).copy()
                            rectangle = [max(e-radius_m, float(header.mins[0])), max(n-radius_m, float(header.mins[1])),
                                         min(e+radius_m, float(header.maxs[0])), min(n+radius_m, float(header.maxs[1]))]
                            rec = dict(identity=tile_key, source=tile, validators=stream.source_headers,
                                       source_file_bytes=stream.total_size, source_point_format=int(header.point_format.id),
                                       source_dimensions=list(header.point_format.dimension_names), crs=str(crs),
                                       header_bounds=[header.mins.tolist(), header.maxs.tolist()],
                                       coverage_rectangle=rectangle, points=len(xyz))
                    else:
                        xyz, classification, rec = _legacy_points(tile, ledger, source_cache,
                            [e-radius_m, n-radius_m, e+radius_m, n+radius_m],
                            max_points-count, max_uncompressed_tile_bytes)
                        rec["identity"] = tile_key
                    if count+len(xyz) > max_points:
                        raise GeometryError("point_budget_exhausted", "Requested patch exceeds configured point budget; reduce radius or increase resolution")
                    _write_npz(p, xyz, classification)
                    rec["npz_sha256"] = _sha(p)
                    _write_json(j, rec)
                count += len(xyz)
                if count > max_points:
                    raise GeometryError("point_budget_exhausted", "Cached tile combination exceeds point budget")
                all_xyz.append(xyz); all_cls.append(classification); sources.append(rec)
                coverage.append(dict(tile=tile["tile"], bounds_lv95=rec["coverage_rectangle"], points=len(xyz),
                                     meaning="source extent, not guaranteed sampling or visibility"))
            xyz = np.concatenate(all_xyz) if all_xyz else np.empty((0, 3), dtype=np.float64)
            classification = np.concatenate(all_cls) if all_cls else np.empty(0, dtype=np.uint8)
            _write_npz(out, xyz, classification)
            status = ("complete" if not plan["missing"] else "partial_coverage") if len(xyz) else ("empty_point_patch" if plan["tiles"] else "no_supported_geometry_coverage")
            rec = dict(status=status,
                       config=config, config_sha256=identity, npz_sha256=_sha(out), sources=sources,
                       coverage_rectangles=coverage, missing_coverage=plan["missing"], requested_bounds=plan["requested_bounds"],
                       points=len(xyz), created_unix=time.time(), budget_snapshot={k:ledger.data[k] for k in ["bytes_received", "requests_started", "network_seconds"]})
            _write_json(receipt_path, rec)
            state["receipt_sha256"] = _sha(receipt_path)
            ledger.save()
            return dict(xyz=xyz, classification=classification, provenance=rec,
                        coverage_rectangles=coverage, missing_coverage=plan["missing"], cache_hit=False)
        finally:
            ledger.session.close()
