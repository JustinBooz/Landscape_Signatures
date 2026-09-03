#!/usr/bin/env python
"""
acquire_proxies.py — Group-A proxy-data acquisition lane for the Rodewald indicator framework.

Reads the registered manifest `config/proxy_acquisition_manifest.yaml`, fetches every TIER-1
dataset into `/media/jubooz/DISK_2/proxy_data/<dataset_id>/`, measures (but never downloads)
the TIER-2 national rasters, records TIER-3 items that still need a formal request, and writes
`v2/proxy_acquisition_report.md`.

Design contract
---------------
* **resumable** — a JSON ledger on the destination volume; a dataset whose files are present with
  the recorded size is skipped. Partial `.part` files resume by HTTP Range where the server allows.
* **atomic**    — every file lands as `<name>.part` and is `os.replace`d into place only after the
  full body has been read. An interrupted run never leaves a truncated file that looks complete.
* **polite**    — per-host minimum interval, bounded retries with exponential backoff, and a
  descriptive User-Agent carrying the project contact address.
* **fail-soft** — one dead URL fails exactly one dataset. Everything else continues; the failure is
  recorded with its HTTP status and error text and surfaced in the report.
* **auditable** — for every file: bytes, sha256, HTTP status, retrieval timestamp, content-type,
  and the licence string carried from the inventory.

Adapters (`source.kind` in the manifest)
    http | stac | ckan | bfs_dam | pxweb | ods | sparql | geoadmin_identify | none

Usage
-----
    python acquire_proxies.py --tier 1                 # fetch tier 1, measure tier 2, write report
    python acquire_proxies.py --tier 1 --dry-run       # resolve URLs only, no bytes
    python acquire_proxies.py --only gwr_regbl_bulk,osm_switzerland
    python acquire_proxies.py --report-only            # regenerate the report from the ledger
    python acquire_proxies.py --selftest               # offline; local HTTP fixture, no network

Environment: /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse, urlsplit

import requests

# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO / "config" / "proxy_acquisition_manifest.yaml"
DEFAULT_DEST = Path("/media/jubooz/DISK_2/proxy_data")
DEFAULT_REPORT = REPO / "v2" / "proxy_acquisition_report.md"
LEDGER_NAME = "_acquisition_ledger.json"

CONTACT = "justinbooz@gmail.com"
DEFAULT_UA = (
    "swiss-landscape-signatures-research/1.0 "
    f"(academic landscape-typology research; contact {CONTACT}) python-requests"
)

STATUS_OK = "OK"
STATUS_FAILED = "FAILED"
STATUS_DEFERRED = "DEFERRED"
STATUS_SKIPPED = "SKIPPED"
STATUS_DRYRUN = "DRY_RUN"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def human(nbytes: Optional[float]) -> str:
    if nbytes is None:
        return "?"
    n = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TB"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------------------


class Ledger:
    """Append-only-ish JSON record of what has been acquired. Written atomically."""

    def __init__(self, path: Path):
        self.path = path
        self.data: Dict[str, Any] = {"version": 1, "datasets": {}, "sizing": {}, "updated": None}
        if path.exists():
            try:
                self.data = json.loads(path.read_text())
                self.data.setdefault("datasets", {})
                self.data.setdefault("sizing", {})
            except Exception as exc:  # a corrupt ledger must not kill the run
                log(f"WARNING: ledger unreadable ({exc}); starting a fresh one, old kept as .bad")
                try:
                    shutil.copy2(path, path.with_suffix(".bad"))
                except Exception:
                    pass

    def get(self, dataset_id: str) -> Dict[str, Any]:
        return self.data["datasets"].get(dataset_id, {})

    def put(self, dataset_id: str, record: Dict[str, Any]) -> None:
        self.data["datasets"][dataset_id] = record
        self.flush()

    def put_sizing(self, dataset_id: str, record: Dict[str, Any]) -> None:
        self.data["sizing"][dataset_id] = record
        self.flush()

    def flush(self) -> None:
        self.data["updated"] = utcnow()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.part")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        os.replace(tmp, self.path)

    def is_complete(self, dataset_id: str, dest_dir: Path) -> bool:
        rec = self.get(dataset_id)
        if rec.get("status") != STATUS_OK:
            return False
        files = rec.get("files") or []
        if not files:
            return False
        for f in files:
            p = Path(f["path"])
            if not p.is_absolute():
                p = dest_dir / p
            if not p.exists():
                return False
            if f.get("bytes") is not None and p.stat().st_size != f["bytes"]:
                return False
        return True


# --------------------------------------------------------------------------------------
# fetcher
# --------------------------------------------------------------------------------------


class Fetcher:
    """Rate-limited, retrying HTTP client. One instance per run."""

    def __init__(self, user_agent: str = DEFAULT_UA, min_interval_s: float = 1.0,
                 timeout_s: int = 120, retries: int = 3):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = float(min_interval_s)
        self.timeout = int(timeout_s)
        self.retries = int(retries)
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _wait(self, url: str) -> None:
        host = urlsplit(url).netloc
        with self._lock:
            last = self._last.get(host)
            now = time.monotonic()
            if last is not None:
                delta = self.min_interval - (now - last)
                if delta > 0:
                    time.sleep(delta)
            self._last[host] = time.monotonic()

    def request(self, method: str, url: str, **kw) -> requests.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            self._wait(url)
            try:
                kw.setdefault("timeout", self.timeout)
                resp = self.session.request(method, url, **kw)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    wait = min(60, 2 ** attempt)
                    log(f"    HTTP {resp.status_code} on {url[:80]} — retry {attempt}/{self.retries} in {wait}s")
                    time.sleep(wait)
                    continue
                return resp
            except Exception as exc:  # network-level
                last_exc = exc
                if attempt < self.retries:
                    wait = min(60, 2 ** attempt)
                    log(f"    {type(exc).__name__} on {url[:80]} — retry {attempt}/{self.retries} in {wait}s")
                    time.sleep(wait)
                    continue
        raise last_exc if last_exc else RuntimeError(f"request failed: {url}")

    def get_json(self, url: str, **kw) -> Any:
        r = self.request("GET", url, **kw)
        r.raise_for_status()
        return r.json()

    # ------------------------------------------------------------------ download

    def download(self, url: str, dest: Path, expect_name: Optional[str] = None) -> Dict[str, Any]:
        """Atomic, resumable download. Returns the ledger file record."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")

        headers: Dict[str, str] = {}
        resume_from = 0
        sha = hashlib.sha256()
        if part.exists() and part.stat().st_size > 0:
            resume_from = part.stat().st_size
            headers["Range"] = f"bytes={resume_from}-"

        self._wait(url)
        resp = self.request("GET", url, headers=headers, stream=True, allow_redirects=True)
        status = resp.status_code

        mode = "wb"
        if resume_from and status == 206:
            mode = "ab"
            with open(part, "rb") as fh:  # rehash what we already have
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    sha.update(chunk)
            log(f"    resuming at {human(resume_from)}")
        elif resume_from:
            # server ignored Range (200) or errored — start over
            resume_from = 0
            sha = hashlib.sha256()

        if status >= 400:
            resp.close()
            raise RuntimeError(f"HTTP {status} for {url}")

        written = resume_from
        with open(part, mode) as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                fh.write(chunk)
                sha.update(chunk)
                written += len(chunk)
        resp.close()

        os.replace(part, dest)
        return {
            "url": url,
            "path": str(dest),
            "filename": dest.name,
            "bytes": written,
            "sha256": sha.hexdigest(),
            "http_status": status,
            "content_type": resp.headers.get("content-type"),
            "etag": resp.headers.get("etag"),
            "last_modified": resp.headers.get("last-modified"),
            "retrieved_at": utcnow(),
        }

    def write_json_atomic(self, obj: Any, dest: Path) -> Dict[str, Any]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        part.write_bytes(payload)
        os.replace(part, dest)
        return {
            "url": "(assembled by API paging)",
            "path": str(dest),
            "filename": dest.name,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "http_status": 200,
            "content_type": "application/json",
            "etag": None,
            "last_modified": None,
            "retrieved_at": utcnow(),
        }


# --------------------------------------------------------------------------------------
# adapters — each resolves a manifest entry to a list of (url, filename) or does its own IO
# --------------------------------------------------------------------------------------


def _lang_text(value: Any) -> str:
    if isinstance(value, dict):
        for k in ("de", "fr", "it", "en"):
            if value.get(k):
                return str(value[k])
        for v in value.values():
            if v:
                return str(v)
        return ""
    return str(value or "")


def _safe_name(candidate: str, fallback: str) -> str:
    name = os.path.basename(urlsplit(candidate).path) or ""
    name = re.sub(r"[^A-Za-z0-9._+-]", "_", name).strip("_")
    return name or fallback


def resolve_http(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    out = []
    for spec in entry["source"]["urls"]:
        url = spec["url"]
        out.append((url, spec.get("filename") or _safe_name(url, f"{entry['id']}.bin")))
    return out


def resolve_stac(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    src = entry["source"]
    coll = src["collection"]
    base = src.get("base", "https://data.geo.admin.ch/api/stac/v1")
    want = src.get("item", "latest")
    pats = [re.compile(p) for p in src.get("asset_patterns", [".*"])]

    url = f"{base}/collections/{coll}/items?limit=100"
    feats: List[Dict[str, Any]] = []
    pages = 0
    while url and pages < int(src.get("max_pages", 40)):
        doc = fetcher.get_json(url)
        feats.extend(doc.get("features", []))
        nxt = [l["href"] for l in doc.get("links", []) if l.get("rel") == "next"]
        url = nxt[0] if nxt else None
        pages += 1
    if not feats:
        raise RuntimeError(f"STAC collection {coll}: no items")

    if want == "latest":
        item = sorted(feats, key=lambda f: str(f.get("id")))[-1]
    elif want == "all":
        item = None
    else:
        matches = [f for f in feats if str(f.get("id")) == want]
        if not matches:
            raise RuntimeError(f"STAC collection {coll}: item {want!r} not found")
        item = matches[0]

    chosen = feats if item is None else [item]
    out: List[Tuple[str, str]] = []
    for f in chosen:
        for key, asset in f.get("assets", {}).items():
            href = asset.get("href")
            if not href:
                continue
            if any(p.search(key) or p.search(href) for p in pats):
                out.append((href, _safe_name(href, key)))
    if not out:
        raise RuntimeError(
            f"STAC collection {coll}: item {chosen[0].get('id')} has no asset matching "
            f"{src.get('asset_patterns')} (available: {list(chosen[0].get('assets', {}))[:8]})"
        )
    return out


def resolve_ckan(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    src = entry["source"]
    url = f"{src['base'].rstrip('/')}/api/3/action/package_show"
    doc = fetcher.get_json(url, params={"id": src["package"]})
    if not doc.get("success"):
        raise RuntimeError(f"CKAN package_show failed for {src['package']}")
    resources = doc["result"].get("resources", [])
    pats = [re.compile(p) for p in src.get("resource_patterns", [".*"])]
    out: List[Tuple[str, str]] = []
    for res in resources:
        rurl = res.get("url") or ""
        rname = _lang_text(res.get("name"))
        # each field is tested on its own: an anchored pattern like `\.csv$` must be able to
        # match the end of the URL or of the resource name, not the end of a concatenation.
        fields = [rurl, rname, (res.get("format") or "")]
        if any(p.search(f) for p in pats for f in fields):
            fname = _safe_name(rname, "") or _safe_name(rurl, f"{entry['id']}.bin")
            if "." not in fname:
                fmt = (res.get("format") or "bin").lower()
                fname = f"{fname}.{fmt}"
            out.append((rurl, fname))
    if not out:
        avail = [f"{(r.get('format') or '?')}:{_lang_text(r.get('name'))[:30]}" for r in resources][:10]
        raise RuntimeError(f"CKAN {src['package']}: no resource matched {src.get('resource_patterns')} (have: {avail})")
    return out


def resolve_bfs_dam(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    src = entry["source"]
    base = src.get("base", "https://dam-api.bfs.admin.ch/hub/api/dam/assets")
    doc = fetcher.get_json(base, params={"title": src["title"], "limit": src.get("limit", 200)})
    pat = re.compile(src.get("match", ".*"))
    cands = []
    for asset in doc.get("data", []):
        title = (asset.get("description", {}).get("titles", {}) or {}).get("main") or ""
        if pat.search(title):
            cands.append((asset["ids"]["damId"], title))
    if not cands:
        raise RuntimeError(f"BFS DAM: no asset titled ~{src['title']!r} matching {src.get('match')!r}")
    cands.sort(key=lambda t: t[0])
    dam_id, title = cands[-1] if src.get("pick", "newest") == "newest" else cands[0]
    url = f"{base.rstrip('/')}/{dam_id}/master"
    fname = src.get("filename") or f"{entry['id']}_{dam_id}.zip"
    log(f"    BFS DAM asset {dam_id}: {title[:80]}")
    return [(url, fname)]


def resolve_wfs(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    """OGC WFS GetFeature as GeoJSON, one file per feature type.

    Needed because some portals publish a *download* URL in their catalogue metadata that in fact
    returns the portal's JavaScript application shell (an HTML page) rather than the file — the
    served bytes look like a successful 200. WFS is the endpoint that actually returns data there.
    """
    from urllib.parse import urlencode

    src = entry["source"]
    base = src["base"].rstrip("/")
    version = src.get("version", "1.1.0")
    out_fmt = src.get("output_format", "GeoJSON")
    ext = src.get("extension", "geojson")

    typenames = src.get("typenames")
    if not typenames:
        r = fetcher.request("GET", base, params={"SERVICE": "WFS", "REQUEST": "GetCapabilities",
                                                 "VERSION": version})
        r.raise_for_status()
        typenames = re.findall(r"<(?:wfs:)?Name>([^<]+)</(?:wfs:)?Name>", r.text)
        if not typenames:
            raise RuntimeError(f"WFS {base}: GetCapabilities exposed no feature type")
        typenames = typenames[: int(src.get("max_typenames", 3))]

    out = []
    for tn in typenames:
        q = urlencode({"service": "WFS", "version": version, "request": "GetFeature",
                       "typename": tn, "outputFormat": out_fmt})
        out.append((f"{base}?{q}", f"{re.sub(r'[^A-Za-z0-9._-]', '_', tn)}.{ext}"))
    return out


def resolve_pxweb(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    src = entry["source"]
    base = src.get("base", "https://www.pxweb.bfs.admin.ch/DownloadFile.aspx")
    url = f"{base}?file={src['cube']}"
    return [(url, src.get("filename") or f"{src['cube']}.px")]


def resolve_ods(entry: Dict[str, Any], fetcher: Fetcher) -> List[Tuple[str, str]]:
    src = entry["source"]
    out = []
    for fmt in src.get("formats", ["csv"]):
        url = f"{src['base'].rstrip('/')}/api/explore/v2.1/catalog/datasets/{src['dataset']}/exports/{fmt}"
        out.append((url, f"{entry['id']}_{src['dataset']}.{fmt}"))
    return out


def fetch_sparql(entry: Dict[str, Any], fetcher: Fetcher, dest_dir: Path) -> List[Dict[str, Any]]:
    """Paged SPARQL. Supports several named queries per dataset.

    Public SPARQL endpoints (WDQS in particular) time out on wide queries: an OPTIONAL join or
    the label service over ~75k Swiss geo-entities returns 502/504 every time, while the same
    projections split into separate narrow queries return in seconds. Hence `queries:` (a list)
    rather than one `query:`.
    """
    src = entry["source"]
    endpoint = src["endpoint"]
    default_page = int(src.get("page_size", 10000))
    max_pages = int(src.get("max_pages", 20))
    timeout_s = int(src.get("timeout_s", 180))

    queries = src.get("queries")
    if not queries:
        queries = [{"name": src.get("filename", f"{entry['id']}.json").replace(".json", ""),
                    "query": src["query"]}]

    out: List[Dict[str, Any]] = []
    for spec in queries:
        name = spec["name"]
        page = int(spec.get("page_size", default_page))
        rows: List[Dict[str, Any]] = []
        offset = 0
        for _ in range(max_pages):
            q = f"{spec['query'].rstrip()}\nLIMIT {page} OFFSET {offset}"
            resp = fetcher.request(
                "GET", endpoint, timeout=timeout_s,
                params={"query": q, "format": "json"},
                headers={"Accept": "application/sparql-results+json"},
            )
            resp.raise_for_status()
            chunk = resp.json().get("results", {}).get("bindings", [])
            rows.extend(chunk)
            log(f"    SPARQL [{name}] offset={offset} -> {len(chunk)} rows (total {len(rows)})")
            if len(chunk) < page:
                break
            offset += page
        if not rows:
            raise RuntimeError(f"SPARQL query {name!r} returned 0 rows")
        out.append(fetcher.write_json_atomic(
            {"query_name": name, "n": len(rows), "query": spec["query"], "bindings": rows},
            dest_dir / f"{entry['id']}__{name}.json"))
    return out


def fetch_geoadmin_identify(entry: Dict[str, Any], fetcher: Fetcher, dest_dir: Path) -> List[Dict[str, Any]]:
    src = entry["source"]
    layer = src["layer"]
    bbox = ",".join(str(int(v)) for v in src["bbox"])
    page = int(src.get("page_size", 200))
    base = src.get("base", "https://api3.geo.admin.ch/rest/services/ech/MapServer/identify")
    rows: List[Dict[str, Any]] = []
    offset = 0
    for _ in range(int(src.get("max_pages", 60))):
        params = {
            "geometryType": "esriGeometryEnvelope", "geometry": bbox,
            "layers": f"all:{layer}", "tolerance": "0", "mapExtent": bbox,
            "imageDisplay": "1000,1000,96", "sr": "2056", "returnGeometry": "false",
            "limit": str(page), "offset": str(offset),
        }
        doc = fetcher.get_json(base, params=params)
        chunk = doc.get("results", [])
        rows.extend(chunk)
        log(f"    identify offset={offset} -> {len(chunk)} features (total {len(rows)})")
        if len(chunk) < page:
            break
        offset += page
    if not rows:
        raise RuntimeError(f"geo.admin identify on {layer} returned 0 features")
    return [fetcher.write_json_atomic({"layer": layer, "n": len(rows), "features": rows},
                                      dest_dir / (src.get("filename") or f"{entry['id']}.json"))]


RESOLVERS = {
    "http": resolve_http,
    "stac": resolve_stac,
    "ckan": resolve_ckan,
    "wfs": resolve_wfs,
    "bfs_dam": resolve_bfs_dam,
    "pxweb": resolve_pxweb,
    "ods": resolve_ods,
}
SELF_FETCHERS = {
    "sparql": fetch_sparql,
    "geoadmin_identify": fetch_geoadmin_identify,
}


# --------------------------------------------------------------------------------------
# acquisition
# --------------------------------------------------------------------------------------


def acquire_dataset(entry: Dict[str, Any], fetcher: Fetcher, dest_root: Path,
                    ledger: Ledger, dry_run: bool = False, force: bool = False) -> Dict[str, Any]:
    did = entry["id"]
    kind = (entry.get("source") or {}).get("kind", "none")
    dest_dir = dest_root / did

    base_record = {
        "id": did,
        "name": entry.get("name"),
        "tier": entry.get("tier"),
        "indicators": entry.get("indicators", []),
        "license": entry.get("license"),
        "labes_risk": entry.get("labes_risk"),
        "inventory_row": entry.get("inventory"),
        "size_class": entry.get("size_class"),
        "source_kind": kind,
        "note": entry.get("note"),
        "attempted_at": utcnow(),
    }

    if kind == "none":
        rec = dict(base_record)
        rec.update({
            "status": STATUS_DEFERRED,
            "access_group": entry.get("access_group"),
            "blocked_reason": entry.get("blocked_reason"),
            "next_action": entry.get("next_action"),
            "files": [],
        })
        ledger.put(did, rec)
        log(f"  {did}: DEFERRED ({entry.get('access_group')}) — {str(entry.get('blocked_reason'))[:90]}")
        return rec

    if not force and ledger.is_complete(did, dest_dir):
        rec = ledger.get(did)
        log(f"  {did}: already complete ({len(rec.get('files', []))} files, "
            f"{human(sum(f.get('bytes') or 0 for f in rec.get('files', [])))}) — skipping")
        rec["status"] = STATUS_OK
        return rec

    try:
        if kind in SELF_FETCHERS:
            if dry_run:
                rec = dict(base_record, status=STATUS_DRYRUN, files=[],
                           resolved=[f"<{kind} API paging>"])
                ledger.put(did, rec)
                log(f"  {did}: DRY-RUN ({kind} adapter)")
                return rec
            dest_dir.mkdir(parents=True, exist_ok=True)
            files = SELF_FETCHERS[kind](entry, fetcher, dest_dir)
        else:
            resolver = RESOLVERS.get(kind)
            if resolver is None:
                raise RuntimeError(f"unknown source kind {kind!r}")
            targets = resolver(entry, fetcher)
            if dry_run:
                rec = dict(base_record, status=STATUS_DRYRUN, files=[],
                           resolved=[u for u, _ in targets])
                ledger.put(did, rec)
                for u, n in targets:
                    log(f"  {did}: DRY-RUN -> {n}  {u[:110]}")
                return rec
            dest_dir.mkdir(parents=True, exist_ok=True)
            files = []
            for url, fname in targets:
                target = dest_dir / fname
                log(f"  {did}: GET {url[:110]}")
                files.append(fetcher.download(url, target))
                log(f"    -> {target.name}  {human(files[-1]['bytes'])}  sha256={files[-1]['sha256'][:12]}…")

        rec = dict(base_record)
        rec.update({"status": STATUS_OK, "files": files,
                    "total_bytes": sum(f["bytes"] for f in files),
                    "finished_at": utcnow()})
        ledger.put(did, rec)
        log(f"  {did}: OK — {len(files)} file(s), {human(rec['total_bytes'])}")
        return rec

    except Exception as exc:
        # fail-soft: one bad URL must not kill the run
        http_status = None
        m = re.search(r"HTTP (\d{3})", str(exc))
        if m:
            http_status = int(m.group(1))
        rec = dict(base_record)
        rec.update({
            "status": STATUS_FAILED,
            "error": f"{type(exc).__name__}: {exc}",
            "http_status": http_status,
            "traceback": traceback.format_exc(limit=4),
            "files": [],
            "finished_at": utcnow(),
        })
        ledger.put(did, rec)
        log(f"  {did}: FAILED — {type(exc).__name__}: {str(exc)[:160]}")
        return rec


# --------------------------------------------------------------------------------------
# tier-2 sizing (measure, never download)
# --------------------------------------------------------------------------------------


def measure_sizing(entry: Dict[str, Any], fetcher: Fetcher) -> Dict[str, Any]:
    spec = entry.get("sizing") or {}
    kind = spec.get("kind")
    out: Dict[str, Any] = {"id": entry["id"], "name": entry.get("name"), "kind": kind,
                           "measured_at": utcnow(), "size_class": entry.get("size_class"),
                           "license": entry.get("license"), "indicators": entry.get("indicators", []),
                           "note": entry.get("note")}
    try:
        if kind == "stac_sample":
            base = spec.get("base", "https://data.geo.admin.ch/api/stac/v1")
            coll = spec["collection"]
            pats = [re.compile(p) for p in spec.get("asset_patterns", [".*"])]
            n = int(spec.get("n_sample", 8))
            doc = fetcher.get_json(f"{base}/collections/{coll}/items", params={"limit": 100})
            feats = doc.get("features", [])
            hrefs: List[str] = []
            for f in feats:
                for key, asset in f.get("assets", {}).items():
                    href = asset.get("href")
                    if href and any(p.search(key) or p.search(href) for p in pats):
                        hrefs.append(href)
            if not hrefs:
                raise RuntimeError(f"no asset matched {spec.get('asset_patterns')}")
            step = max(1, len(hrefs) // n)
            sample = hrefs[::step][:n]
            sizes = []
            for href in sample:
                r = fetcher.request("HEAD", href, allow_redirects=True)
                cl = r.headers.get("content-length")
                if r.status_code == 200 and cl:
                    sizes.append(int(cl))
            if not sizes:
                raise RuntimeError("HEAD returned no content-length on any sampled asset")
            mean = sum(sizes) / len(sizes)
            tiles = int(spec.get("tile_count", 1))
            out.update({
                "sample_n": len(sizes),
                "sample_mean_bytes": mean,
                "sample_min_bytes": min(sizes),
                "sample_max_bytes": max(sizes),
                "unit_count": tiles,
                "unit_count_source": spec.get("tile_count_source"),
                "estimated_total_bytes": mean * tiles,
                "example_url": sample[0],
                "status": "MEASURED",
            })
        elif kind == "ckan_declared":
            doc = fetcher.get_json(f"{spec['base'].rstrip('/')}/api/3/action/package_show",
                                   params={"id": spec["package"]})
            pats = [re.compile(p) for p in spec.get("resource_patterns", [".*"])]
            picked = []
            for res in doc["result"].get("resources", []):
                # per-field, like resolve_ckan: an anchored pattern must be able to match the end
                # of the name or of the URL, not the end of a concatenation.
                fields = [res.get("url", ""), _lang_text(res.get("name")), res.get("format", "")]
                if any(p.search(f) for p in pats for f in fields):
                    picked.append({"name": _lang_text(res.get("name"))[:70],
                                   "format": res.get("format"),
                                   "bytes": int(res.get("size") or 0),
                                   "url": res.get("url")})
            if not picked:
                raise RuntimeError("no resource matched")
            picked.sort(key=lambda r: -r["bytes"])
            useful = [r["bytes"] for r in picked if r["bytes"] > 0]
            out.update({
                "resources": picked,
                "declared_license": doc["result"].get("license_title"),
                "estimated_total_bytes": picked[0]["bytes"],   # worst case: the largest distribution
                "recommended_bytes": min(useful) if useful else None,
                "status": "MEASURED",
            })
        elif kind == "http_head":
            sizes = []
            for url in spec["urls"]:
                r = fetcher.request("HEAD", url, allow_redirects=True)
                cl = r.headers.get("content-length")
                sizes.append({"url": url, "status": r.status_code,
                              "bytes": int(cl) if cl else None})
            out.update({"resources": sizes, "status": "MEASURED",
                        "estimated_total_bytes": sum(s["bytes"] or 0 for s in sizes)})
        else:
            raise RuntimeError(f"unknown sizing kind {kind!r}")
    except Exception as exc:
        out.update({"status": "SIZING_FAILED", "error": f"{type(exc).__name__}: {exc}"})
    return out


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------


def write_report(manifest: Dict[str, Any], ledger: Ledger, dest_root: Path, report_path: Path) -> Path:
    entries = {e["id"]: e for e in manifest["datasets"]}
    ds = ledger.data.get("datasets", {})
    sz = ledger.data.get("sizing", {})

    def rows_for(tier: int, statuses: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        out = []
        for eid, entry in entries.items():
            if entry.get("tier") != tier:
                continue
            rec = ds.get(eid, {"status": "NOT_RUN"})
            if statuses and rec.get("status") not in statuses:
                continue
            out.append({"entry": entry, "rec": rec})
        return sorted(out, key=lambda r: r["entry"]["id"])

    t1 = rows_for(1)
    ok = [r for r in t1 if r["rec"].get("status") == STATUS_OK]
    failed = [r for r in t1 if r["rec"].get("status") == STATUS_FAILED]
    other = [r for r in t1 if r["rec"].get("status") not in (STATUS_OK, STATUS_FAILED)]
    total_bytes = sum(sum(f.get("bytes") or 0 for f in r["rec"].get("files", [])) for r in ok)

    L: List[str] = []
    A = L.append
    A("# Proxy-data acquisition report")
    A("")
    A(f"Generated {utcnow()} by `scripts/archive_ingestion/acquire_proxies.py` from the registered")
    A(f"manifest `config/proxy_acquisition_manifest.yaml` (version {manifest.get('version')}, "
      f"compiled {manifest.get('generated')}).")
    A("")
    A(f"Destination volume: `{dest_root}` — ledger `{dest_root / LEDGER_NAME}`.")
    A("")
    A("Sources of record: `v2/swiss_spatial_data_inventory.md` (§2 rows, §3 coverage matrix, "
      "§5 acquisition groups) and `v2/indicator_derivation_plan.md` (§1 image routes, §2 proxy-only).")
    A("")
    A("## 1. Headline")
    A("")
    A(f"- **Tier 1 acquired: {len(ok)} / {len(t1)} datasets**, {human(total_bytes)} on disk.")
    A(f"- Tier 1 failed: {len(failed)}. Tier 1 other (not run / dry run): {len(other)}.")
    A(f"- Tier 2 (very large national rasters) recorded and sized, **not downloaded**: "
      f"{len(rows_for(2))}.")
    A(f"- Tier 3 (needs a request, or unobtainable): {len(rows_for(3))}.")
    A("")

    # ---- indicator coverage from what actually landed
    all_ids = [f"ID_{i:02d}" for i in range(1, 32)]
    served: Dict[str, List[str]] = {k: [] for k in all_ids}
    for r in ok:
        for ind in r["entry"].get("indicators", []):
            served.setdefault(ind, []).append(r["entry"]["id"])
    uncovered = [k for k in all_ids if not served.get(k)]
    A("### 1.1 Indicator coverage from the acquired tier-1 set")
    A("")
    A("Counts only datasets that are **on disk now**. An indicator with 0 here is not necessarily "
      "un-proxied — it may be image-route-primary (`v2/indicator_derivation_plan.md` §1), tier 2, "
      "or blocked (§4 below).")
    A("")
    A("| indicator | acquired proxies |")
    A("|---|---|")
    for k in all_ids:
        got = served.get(k) or []
        A(f"| {k} | {(', '.join('`'+g+'`' for g in got)) if got else '**—**'} |")
    A("")
    A(f"**{31 - len(uncovered)} of 31 indicators now have at least one acquired proxy on disk.** "
      f"Without one: {', '.join(uncovered) if uncovered else 'none'}.")
    A("")

    # ---- tier 1 outcome table
    A("## 2. Tier 1 — open download, fetched now")
    A("")
    A("| dataset | status | files | size | indicators served | LABES | licence |")
    A("|---|---|---|---|---|---|---|")
    for r in t1:
        e, rec = r["entry"], r["rec"]
        st = rec.get("status", "NOT_RUN")
        nf = len(rec.get("files", []))
        by = sum(f.get("bytes") or 0 for f in rec.get("files", []))
        inds = ", ".join(e.get("indicators", [])) or "—"
        lic = (e.get("license") or "").replace("|", "/")
        mark = {"OK": "**OK**", "FAILED": "**FAILED**"}.get(st, st)
        A(f"| `{e['id']}` — {e['name']} | {mark} | {nf} | {human(by) if by else '—'} | "
          f"{inds} | {e.get('labes_risk','?')} | {lic} |")
    A("")
    A(f"**Total tier-1 bytes on `{dest_root}`: {human(total_bytes)} ({total_bytes:,} bytes).**")
    A("")

    if failed:
        A("### 2.1 Failures — and what they say about the inventory")
        A("")
        for r in failed:
            e, rec = r["entry"], r["rec"]
            A(f"- **`{e['id']}`** (inventory row {e.get('inventory')}) — "
              f"{rec.get('error','(no error text)')[:400]}")
            if rec.get("http_status"):
                A(f"  - HTTP status: {rec['http_status']}")
        A("")

    # ---- per-dataset file detail
    A("### 2.2 Acquired files (bytes · sha256 · retrieved)")
    A("")
    for r in ok:
        e, rec = r["entry"], r["rec"]
        A(f"**`{e['id']}`** — {e['name']}  ")
        A(f"licence: {e.get('license')}  ")
        if e.get("note"):
            A(f"note: {e['note']}  ")
        A("")
        A("| file | bytes | sha256 | HTTP | retrieved |")
        A("|---|---|---|---|---|")
        for f in rec.get("files", []):
            A(f"| `{f['filename']}` | {f['bytes']:,} | `{(f.get('sha256') or '')[:16]}…` | "
              f"{f.get('http_status')} | {f.get('retrieved_at')} |")
        A("")

    # ---- tier 2 sizing
    A("## 3. Tier 2 — very large national rasters: measured, NOT downloaded")
    A("")
    A("Disk is the binding constraint, not effort. These are recorded with a measured or "
      "extrapolated size so the download decision is an informed one.")
    A("")
    A("| dataset | size class | measured / estimated | basis | indicators | decision aid |")
    A("|---|---|---|---|---|---|")
    for r in rows_for(2):
        e = r["entry"]
        s = sz.get(e["id"], {})
        if s.get("status") == "MEASURED":
            est = human(s.get("estimated_total_bytes"))
            if s.get("kind") == "stac_sample":
                basis = (f"{s.get('sample_n')} sampled tiles, mean {human(s.get('sample_mean_bytes'))} "
                         f"× {s.get('unit_count'):,} units ({s.get('unit_count_source')})")
            elif s.get("kind") == "ckan_declared":
                basis = "declared: " + "; ".join(
                    f"{x['format']} {human(x['bytes'])}" for x in s.get("resources", [])[:5])
                if s.get("recommended_bytes"):
                    basis += f" — **smallest usable distribution {human(s['recommended_bytes'])}**"
                if s.get("declared_license"):
                    basis += f" (licence field: {s['declared_license']})"
                est = f"{human(s.get('estimated_total_bytes'))} worst case"
            else:
                basis = "HEAD content-length"
        else:
            est = "not measured"
            basis = s.get("error", "—")
        A(f"| `{e['id']}` — {e['name']} | {e.get('size_class')} | **{est}** | {basis} | "
          f"{', '.join(e.get('indicators', [])) or '—'} | {(e.get('note') or '').replace('|','/')} |")
    A("")

    # ---- tier 3
    A("## 4. Still needs a formal request, or is unobtainable")
    A("")
    for r in rows_for(3):
        e, rec = r["entry"], r["rec"]
        A(f"### `{e['id']}` — {e['name']}")
        A("")
        A(f"- **Access group:** {e.get('access_group')} "
          f"({'B = registration/API key' if e.get('access_group')=='B' else 'see inventory §5'})")
        A(f"- **Indicators at stake:** {', '.join(e.get('indicators', [])) or '—'}")
        A(f"- **Why it is not here:** {e.get('blocked_reason')}")
        A(f"- **Next action:** {e.get('next_action')}")
        A("")

    # ---- inventory corrections
    corrections = manifest.get("inventory_corrections") or []
    if corrections:
        A("## 5. Corrections to `v2/swiss_spatial_data_inventory.md`")
        A("")
        A("Each item below was established **by fetching**, not by reading a page. `severity` "
          "`silent-corruption` means the wrong bytes arrive under HTTP 200 — that class must be "
          "fixed in the inventory, because a future run will otherwise repeat it and not notice.")
        A("")
        A("| # | severity | inventory rows | what is wrong |")
        A("|---|---|---|---|")
        for c in corrections:
            A(f"| `{c['id']}` | **{c.get('severity')}** | "
              f"{', '.join(str(r) for r in c.get('inventory_rows', []))} | "
              f"{' '.join(str(c.get('finding','')).split())[:230]}… |")
        A("")
        for c in corrections:
            A(f"### `{c['id']}` — {c.get('severity')}")
            A("")
            A(f"**Inventory rows affected:** {', '.join(str(r) for r in c.get('inventory_rows', []))}")
            A("")
            A(f"**Finding.** {' '.join(str(c.get('finding','')).split())}")
            A("")
            A(f"**Correction.** {' '.join(str(c.get('correction','')).split())}")
            A("")

    A("## 6. Reproduce / extend")
    A("")
    A("```bash")
    A("PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python")
    A("$PY scripts/archive_ingestion/acquire_proxies.py --tier 1          # resumable; skips what is done")
    A("$PY scripts/archive_ingestion/acquire_proxies.py --only <id>,<id>  # single datasets")
    A("$PY scripts/archive_ingestion/acquire_proxies.py --report-only     # rebuild this file")
    A("$PY scripts/archive_ingestion/acquire_proxies.py --selftest        # offline correctness check")
    A("```")
    A("")
    A("Tier 2 is never fetched by `--tier 1`. To take one deliberately: "
      "`--only <id> --allow-tier2`.")
    A("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".md.part")
    tmp.write_text("\n".join(L))
    os.replace(tmp, report_path)
    return report_path


# --------------------------------------------------------------------------------------
# selftest — fully offline, local HTTP fixture
# --------------------------------------------------------------------------------------


def _selftest() -> int:
    import http.server
    import socketserver

    failures: List[str] = []

    def check(cond: bool, label: str) -> None:
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
        if not cond:
            failures.append(label)

    payloads = {
        "/small.csv": b"RELI;E;N\n1;2;3\n" * 40,
        "/big.bin": bytes(range(256)) * 900,          # 230,400 B
        "/notes.txt": b"license note\n",
    }
    hits: Dict[str, int] = {}
    ranged: Dict[str, int] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # silence
            pass

        def handle(self):  # keep-alive teardown noise is not a test signal
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError):
                pass

        def do_HEAD(self):
            body = payloads.get(self.path)
            if body is None:
                self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            hits[self.path] = hits.get(self.path, 0) + 1
            body = payloads.get(self.path)
            if body is None:
                msg = b"not found"
                self.send_response(404)
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            rng = self.headers.get("Range")
            if rng:
                start = int(rng.split("=")[1].split("-")[0])
                chunk = body[start:]
                ranged[self.path] = ranged.get(self.path, 0) + 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(body)-1}/{len(body)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(body)

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    print(f"selftest: local fixture on {base}")

    tmp = Path(tempfile.mkdtemp(prefix="proxyacq_selftest_"))
    dest = tmp / "proxy_data"
    report = tmp / "report.md"

    manifest = {
        "version": 1, "generated": "selftest",
        "datasets": [
            {"id": "ok_small", "name": "small fixture", "tier": 1, "indicators": ["ID_22"],
             "size_class": "tiny", "license": "CC0 (fixture)", "labes_risk": "clean", "inventory": 1,
             "source": {"kind": "http", "urls": [{"url": f"{base}/small.csv", "filename": "small.csv"}]}},
            {"id": "ok_big", "name": "big fixture", "tier": 1, "indicators": ["ID_24"],
             "size_class": "small", "license": "ODbL (fixture)", "labes_risk": "clean", "inventory": 2,
             "source": {"kind": "http", "urls": [{"url": f"{base}/big.bin", "filename": "big.bin"}]}},
            {"id": "dead_url", "name": "dead fixture", "tier": 1, "indicators": ["ID_30"],
             "size_class": "tiny", "license": "n/a", "labes_risk": "clean", "inventory": 3,
             "source": {"kind": "http", "urls": [{"url": f"{base}/gone.zip", "filename": "gone.zip"}]}},
            {"id": "needs_request", "name": "deferred fixture", "tier": 3, "indicators": ["ID_23"],
             "size_class": "tiny", "license": "restricted", "labes_risk": "clean", "inventory": 4,
             "access_group": "C", "blocked_reason": "contract required",
             "next_action": "draft the DTA", "source": {"kind": "none"}},
        ],
    }

    fetcher = Fetcher(min_interval_s=0.0, timeout_s=20, retries=2)
    ledger = Ledger(dest / LEDGER_NAME)

    print("\n1) fresh run")
    for e in manifest["datasets"]:
        acquire_dataset(e, fetcher, dest, ledger)
    recs = ledger.data["datasets"]
    check(recs["ok_small"]["status"] == STATUS_OK, "ok_small OK")
    check(recs["ok_big"]["status"] == STATUS_OK, "ok_big OK")
    check(recs["dead_url"]["status"] == STATUS_FAILED, "dead_url FAILED (fail-soft, run continued)")
    check(recs["dead_url"].get("http_status") == 404, "dead_url recorded HTTP 404")
    check(recs["needs_request"]["status"] == STATUS_DEFERRED, "needs_request DEFERRED")

    got = (dest / "ok_big" / "big.bin").read_bytes()
    check(got == payloads["/big.bin"], "ok_big bytes identical to fixture")
    check(recs["ok_big"]["files"][0]["sha256"] == hashlib.sha256(payloads["/big.bin"]).hexdigest(),
          "ok_big sha256 recorded correctly")
    check(recs["ok_big"]["files"][0]["bytes"] == len(payloads["/big.bin"]), "ok_big byte count recorded")
    check(all(k in recs["ok_big"]["files"][0] for k in ("http_status", "retrieved_at", "content_type")),
          "ledger records http status + timestamp + content type")
    check(recs["ok_big"]["license"] == "ODbL (fixture)", "licence string carried into the ledger")
    check(not list(dest.rglob("*.part")), "atomicity: no .part files remain after success")

    print("\n2) resume-by-ledger (idempotence)")
    before = dict(hits)
    for e in manifest["datasets"]:
        acquire_dataset(e, fetcher, dest, ledger)
    check(hits.get("/small.csv") == before.get("/small.csv"), "completed dataset not re-fetched")
    check(hits.get("/big.bin") == before.get("/big.bin"), "completed big dataset not re-fetched")
    check(hits.get("/gone.zip", 0) == before.get("/gone.zip", 0) + 1, "failed dataset IS retried")

    print("\n3) atomic + range resume of an interrupted download")
    (dest / "ok_big" / "big.bin").unlink()
    ledger.data["datasets"].pop("ok_big")
    part = dest / "ok_big" / "big.bin.part"
    half = len(payloads["/big.bin"]) // 2
    part.write_bytes(payloads["/big.bin"][:half])
    ranged.clear()
    acquire_dataset(manifest["datasets"][1], fetcher, dest, ledger)
    check(ranged.get("/big.bin", 0) == 1, "resume issued exactly one HTTP Range request")
    check((dest / "ok_big" / "big.bin").read_bytes() == payloads["/big.bin"],
          "resumed file is byte-identical")
    check(ledger.data["datasets"]["ok_big"]["files"][0]["sha256"]
          == hashlib.sha256(payloads["/big.bin"]).hexdigest(),
          "resumed sha256 covers the whole file, not just the tail")
    check(not part.exists(), "atomicity: .part consumed by rename")

    print("\n4) ledger durability")
    reloaded = Ledger(dest / LEDGER_NAME)
    check(reloaded.data["datasets"]["ok_small"]["status"] == STATUS_OK, "ledger reloads from disk")
    check(json.loads((dest / LEDGER_NAME).read_text())["version"] == 1, "ledger is valid JSON on disk")

    print("\n5) report generation")
    write_report(manifest, ledger, dest, report)
    text = report.read_text()
    check(report.exists() and len(text) > 500, "report written")
    check("ok_small" in text and "**OK**" in text, "report lists an OK dataset")
    check("dead_url" in text and "**FAILED**" in text, "report lists the failure")
    check("needs_request" in text and "draft the DTA" in text, "report carries the tier-3 next action")
    check("ID_22" in text, "report maps datasets to indicators")
    check("CC0 (fixture)" in text, "report carries the licence string")

    print("\n6) dry run resolves without writing bytes")
    d2 = tmp / "dry"
    l2 = Ledger(d2 / LEDGER_NAME)
    acquire_dataset(manifest["datasets"][0], fetcher, d2, l2, dry_run=True)
    check(l2.data["datasets"]["ok_small"]["status"] == STATUS_DRYRUN, "dry run status")
    check(not (d2 / "ok_small" / "small.csv").exists(), "dry run wrote no payload")

    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 72)
    if failures:
        print(f"SELFTEST FAILED — {len(failures)} check(s):")
        for f in failures:
            print("   -", f)
        return 1
    print("SELFTEST PASSED — all checks green (offline, no network used)")
    return 0


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def load_manifest(path: Path) -> Dict[str, Any]:
    import yaml
    doc = yaml.safe_load(path.read_text())
    if not doc or "datasets" not in doc:
        raise SystemExit(f"manifest {path} has no `datasets:` block")
    seen = set()
    for e in doc["datasets"]:
        if e["id"] in seen:
            raise SystemExit(f"duplicate dataset id in manifest: {e['id']}")
        seen.add(e["id"])
    return doc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--tier", type=int, action="append", default=None,
                    help="tier(s) to ACQUIRE (repeatable). Default: 1")
    ap.add_argument("--only", type=str, default=None, help="comma-separated dataset ids")
    ap.add_argument("--dry-run", action="store_true", help="resolve URLs, download nothing")
    ap.add_argument("--force", action="store_true", help="re-fetch even if the ledger says complete")
    ap.add_argument("--allow-tier2", action="store_true",
                    help="permit tier-2 downloads (they are refused by default — disk is the constraint)")
    ap.add_argument("--no-sizing", action="store_true", help="skip the tier-2 sizing measurement")
    ap.add_argument("--report-only", action="store_true", help="regenerate the report from the ledger")
    ap.add_argument("--rate", type=float, default=None, help="min seconds between requests to one host")
    ap.add_argument("--selftest", action="store_true", help="offline correctness check, no network")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    manifest = load_manifest(args.manifest)
    defaults = manifest.get("defaults", {})
    dest_root: Path = args.dest
    ledger = Ledger(dest_root / LEDGER_NAME)

    if args.report_only:
        p = write_report(manifest, ledger, dest_root, args.report)
        log(f"report written: {p}")
        return 0

    dest_root.mkdir(parents=True, exist_ok=True)
    fetcher = Fetcher(
        user_agent=defaults.get("user_agent", DEFAULT_UA),
        min_interval_s=args.rate if args.rate is not None else defaults.get("min_interval_s", 1.0),
        timeout_s=defaults.get("timeout_s", 120),
        retries=defaults.get("retries", 3),
    )

    tiers = set(args.tier or [1])
    only = set(x.strip() for x in args.only.split(",")) if args.only else None

    selected: List[Dict[str, Any]] = []
    for e in manifest["datasets"]:
        if only is not None:
            if e["id"] in only:
                selected.append(e)
            continue
        if e.get("tier") in tiers:
            selected.append(e)

    if only:
        missing = only - {e["id"] for e in selected}
        if missing:
            log(f"WARNING: unknown dataset id(s) ignored: {sorted(missing)}")

    # tier-2 guard: never fetch a huge national raster by accident
    guarded = []
    for e in selected:
        if e.get("tier") == 2 and not args.allow_tier2:
            log(f"  {e['id']}: tier 2 — refusing to download without --allow-tier2 "
                f"(size class {e.get('size_class')})")
            continue
        guarded.append(e)
    selected = guarded

    log(f"manifest: {args.manifest}")
    log(f"destination: {dest_root}")
    log(f"selected {len(selected)} dataset(s) (tiers {sorted(tiers)}{', only=' + ','.join(sorted(only)) if only else ''})")
    log("")

    t0 = time.time()
    for e in selected:
        acquire_dataset(e, fetcher, dest_root, ledger, dry_run=args.dry_run, force=args.force)

    # tier-3 records always get written so the report can state what is still blocked
    for e in manifest["datasets"]:
        if e.get("tier") == 3 and e["id"] not in ledger.data["datasets"]:
            acquire_dataset(e, fetcher, dest_root, ledger)

    # tier-2 sizing (measure only)
    if not args.no_sizing and not args.dry_run:
        log("")
        log("sizing tier-2 entries (HEAD only, no payload)…")
        for e in manifest["datasets"]:
            if e.get("tier") == 2 and e.get("sizing"):
                s = measure_sizing(e, fetcher)
                ledger.put_sizing(e["id"], s)
                if s.get("status") == "MEASURED":
                    log(f"  {e['id']}: ~{human(s.get('estimated_total_bytes'))}")
                else:
                    log(f"  {e['id']}: sizing failed — {s.get('error','')[:120]}")

    p = write_report(manifest, ledger, dest_root, args.report)

    ok = [r for r in ledger.data["datasets"].values() if r.get("status") == STATUS_OK]
    fail = [r for r in ledger.data["datasets"].values() if r.get("status") == STATUS_FAILED]
    total = sum(sum(f.get("bytes") or 0 for f in r.get("files", [])) for r in ok)
    log("")
    log(f"done in {time.time()-t0:,.0f}s — OK {len(ok)} · FAILED {len(fail)} · {human(total)} on {dest_root}")
    log(f"report: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
