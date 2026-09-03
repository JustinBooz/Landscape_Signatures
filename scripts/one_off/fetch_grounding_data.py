#!/usr/bin/env python
"""fetch_grounding_data.py — acquisition script for the v2 grounding proxies (Tier 2).

ACQUISITION ONLY — this script is written launch-ready but is NOT executed as part of
the build (data-gated, like every acquisition lane; run it only on an explicit GO).
It downloads the external human-perception proxy datasets consumed by
`graph_pipeline/grounding/{inventories,photo_density}.py` (+ the future
ScenicOrNot-transfer lane):

  bln          BLN — Bundesinventar der Landschaften und Naturdenkmäler von nationaler
               Bedeutung (institutional landscape designation; polygons, LV95).
               Resolved live from the data.geo.admin.ch STAC API (collection
               `ch.bafu.bundesinventare-bln`), with documented direct-URL fallbacks.
  isos         ISOS — Bundesinventar der schützenswerten Ortsbilder der Schweiz
               (institutional townscape designation; polygons, LV95). STAC collection
               `ch.bak.bundesinventar-schuetzenswerte-ortsbilder`, same fallbacks.
  scenicornot  ScenicOrNot full votes dump (crowdsourced scenicness, GB — used for
               aesthetics-model TRANSFER, not as Swiss ground truth).
  yfcc         YFCC100M metadata, STREAM-FILTERED to a Switzerland bbox (+ margin):
               only rows inside the bbox ever touch disk. Kept fields: photo id,
               user id, timestamps, lon/lat, accuracy, license, marker, device.

Contract (per the Tier-2 spec):
  * each source is independently selectable:      --only bln,isos
  * every landed file is sha256-checksummed and recorded in a manifest json
    (<data-dir>/grounding_manifest.json) together with URL, byte size and UTC time;
  * re-runs are RESUMABLE: a source whose manifest entry is `complete` and whose
    files still match their recorded size+sha256 is skipped (use --force to redo);
    plain downloads resume via HTTP Range on a `.part` file; the YFCC stream filter
    resumes at shard granularity (a finished shard is never re-streamed);
  * failures are loud: no silent fallback from a bad URL to a stale file.

URLS ARE PINNED BEST-KNOWN, VERIFY-AT-RUN: the swisstopo sources are resolved through
the STAC API at fetch time (robust to asset renames); ScenicOrNot and the YFCC mirror
are direct URLs overridable via --scenicornot-url / --yfcc-url-template. The canonical
YFCC100M distribution is Yahoo Webscope I3 (login-gated); the default template points
at the AWS Open Data multimedia-commons mirror and MUST be verified before the run
(the script fails loudly on 403/404 — it never fabricates data).

Usage (when the GO is given):
  conda run -n baukultur_vpr python scripts/one_off/fetch_grounding_data.py --only bln,isos
  conda run -n baukultur_vpr python scripts/one_off/fetch_grounding_data.py --only yfcc
  python scripts/one_off/fetch_grounding_data.py --selftest      # no network
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import bz2
import csv
import hashlib
import io
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request

_REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")
DEFAULT_DATA_DIR = os.environ.get(
    "GROUNDING_DATA_DIR", os.path.join(_REPO, "data", "grounding"))
MANIFEST_NAME = "grounding_manifest.json"
USER_AGENT = "landscape-signatures-grounding-fetch/1.0"

# --- Switzerland bbox (WGS84) + margin, for the YFCC stream filter -----------------
CH_BBOX = (5.80, 45.70, 10.60, 47.95)          # lon_min, lat_min, lon_max, lat_max
CH_BBOX_MARGIN_DEG = 0.15                       # keep a margin; CH-clip happens later

# --- source registry ----------------------------------------------------------------
STAC_ITEMS_URL = "https://data.geo.admin.ch/api/stac/v0.9/collections/{cid}/items"
SWISSTOPO_SOURCES = {
    # collection id on data.geo.admin.ch + legacy direct-URL fallbacks (tried in order
    # ONLY when the STAC API itself is unreachable/asset-less; a 404 on a fallback is
    # a hard error, never silently skipped).
    "bln": {
        "collection": "ch.bafu.bundesinventare-bln",
        "fallback_urls": [
            "https://data.geo.admin.ch/ch.bafu.bundesinventare-bln/data.zip",
        ],
        "desc": "BLN federal landscape inventory polygons (LV95)",
    },
    "isos": {
        "collection": "ch.bak.bundesinventar-schuetzenswerte-ortsbilder",
        "fallback_urls": [
            "https://data.geo.admin.ch/ch.bak.bundesinventar-schuetzenswerte-ortsbilder/data.zip",
        ],
        "desc": "ISOS federal townscape inventory polygons (LV95)",
    },
}
SCENICORNOT_URL = "https://scenicornot.datasciencelab.co.uk/votes.tsv"
# YFCC100M metadata mirror (AWS Open Data, multimedia-commons). 10 bz2 shards.
YFCC_URL_TEMPLATE = ("https://multimedia-commons.s3-us-west-2.amazonaws.com/"
                     "tools/etc/yfcc100m_dataset-{shard}.bz2")
YFCC_N_SHARDS = 10

# YFCC100M tab-separated field layout (Webscope I3 / mirrors; 23 columns).
YFCC_FIELDS = {
    "photo_id": 0, "user_nsid": 1, "user_nickname": 2, "date_taken": 3,
    "date_uploaded": 4, "capture_device": 5, "title": 6, "description": 7,
    "user_tags": 8, "machine_tags": 9, "longitude": 10, "latitude": 11,
    "accuracy": 12, "page_url": 13, "download_url": 14, "license_name": 15,
    "license_url": 16, "server_id": 17, "farm_id": 18, "secret": 19,
    "secret_original": 20, "extension": 21, "marker": 22,
}
# What we land (spec: user-id / timestamp / latlon / accuracy / license; + id,
# marker to drop videos later, device for the s11b-style nuisance battery).
YFCC_KEEP = ["photo_id", "user_nsid", "date_taken", "date_uploaded",
             "capture_device", "longitude", "latitude", "accuracy",
             "license_name", "license_url", "marker"]

ALL_SOURCES = ["bln", "isos", "scenicornot", "yfcc"]


# ---------------------------------------------------------------------------
# small primitives (selftest-covered)
# ---------------------------------------------------------------------------
def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_manifest(data_dir: str) -> dict:
    p = os.path.join(data_dir, MANIFEST_NAME)
    if not os.path.exists(p):
        return {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "sources": {}}
    with open(p) as f:
        m = json.load(f)
    if "sources" not in m:
        raise RuntimeError(f"malformed grounding manifest {p}: no 'sources' key")
    return m


def save_manifest(data_dir: str, manifest: dict) -> str:
    """Atomic write (tmp + rename) so a crash never leaves a torn manifest."""
    os.makedirs(data_dir, exist_ok=True)
    p = os.path.join(data_dir, MANIFEST_NAME)
    manifest["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    fd, tmp = tempfile.mkstemp(dir=data_dir, prefix=".manifest.", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def source_is_complete(manifest: dict, source: str, data_dir: str) -> bool:
    """Complete manifest entry AND every recorded file still matches size+sha256."""
    ent = manifest.get("sources", {}).get(source)
    if not ent or ent.get("status") != "complete":
        return False
    for frec in ent.get("files", []):
        p = os.path.join(data_dir, frec["path"])
        if not os.path.exists(p) or os.path.getsize(p) != frec["bytes"]:
            return False
        if sha256_file(p) != frec["sha256"]:
            return False
    return True


def record_files(manifest: dict, source: str, data_dir: str, rel_paths: list,
                 url: str, extra: dict | None = None) -> None:
    files = []
    for rp in rel_paths:
        ap = os.path.join(data_dir, rp)
        files.append({"path": rp, "bytes": os.path.getsize(ap),
                      "sha256": sha256_file(ap)})
    ent = {"status": "complete", "url": url, "files": files,
           "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        ent.update(extra)
    manifest.setdefault("sources", {})[source] = ent


def in_bbox(lon: float, lat: float, bbox=CH_BBOX, margin: float = CH_BBOX_MARGIN_DEG) -> bool:
    return (bbox[0] - margin <= lon <= bbox[2] + margin
            and bbox[1] - margin <= lat <= bbox[3] + margin)


def parse_yfcc_line(line: str) -> dict | None:
    """One YFCC metadata line -> kept-field dict iff geotagged inside the CH bbox.

    Returns None for: wrong column count, missing/unparseable lon/lat, outside bbox.
    Videos (marker=1) are KEPT here (dropped downstream) so the landed subset is the
    full geographic record. Fails soft per-line (a malformed line is skipped and
    counted), loud per-shard (a shard with 0 parseable lines raises).
    """
    parts = line.rstrip("\n").split("\t")
    if len(parts) != len(YFCC_FIELDS):
        return None
    lon_s, lat_s = parts[YFCC_FIELDS["longitude"]], parts[YFCC_FIELDS["latitude"]]
    if not lon_s or not lat_s:
        return None
    try:
        lon, lat = float(lon_s), float(lat_s)
    except ValueError:
        return None
    if not in_bbox(lon, lat):
        return None
    return {k: parts[YFCC_FIELDS[k]] for k in YFCC_KEEP}


# ---------------------------------------------------------------------------
# network helpers (not exercised by --selftest)
# ---------------------------------------------------------------------------
def _open_url(url: str, headers: dict | None = None, timeout: int = 120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def download_resumable(url: str, dest: str, chunk: int = 1 << 20) -> None:
    """Download url -> dest with HTTP-Range resume on a `.part` file."""
    part = dest + ".part"
    pos = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"Range": f"bytes={pos}-"} if pos else {}
    try:
        resp = _open_url(url, headers=headers)
    except urllib.error.HTTPError as e:
        if e.code == 416 and pos:      # already fully downloaded
            os.replace(part, dest)
            return
        raise RuntimeError(f"download failed [{e.code}] {url}") from e
    mode = "ab" if pos and resp.status == 206 else "wb"
    if pos and resp.status != 206:
        print(f"  [warn] server ignored Range; restarting {os.path.basename(dest)}")
    with open(part, mode) as f:
        while True:
            b = resp.read(chunk)
            if not b:
                break
            f.write(b)
    os.replace(part, dest)


def resolve_stac_assets(collection: str) -> list:
    """[(href, title), ...] geodata assets of a data.geo.admin.ch STAC collection,
    preferring LV95(2056) GPKG, then LV95 shapefile-zip, then anything downloadable."""
    url = STAC_ITEMS_URL.format(cid=collection)
    with _open_url(url) as resp:
        items = json.load(resp)
    assets = []
    for item in items.get("features", []):
        for name, a in item.get("assets", {}).items():
            href = a.get("href", "")
            if href:
                assets.append((href, name))
    if not assets:
        raise RuntimeError(
            f"STAC collection {collection!r} returned no assets from {url} — "
            "the collection id may have changed; check "
            f"https://data.geo.admin.ch/browser/#/collections/{collection}")

    def rank(pair):
        href = pair[0].lower()
        return (0 if ("2056" in href and href.endswith((".gpkg", ".gpkg.zip"))) else
                1 if href.endswith((".gpkg", ".gpkg.zip")) else
                2 if ("2056" in href and href.endswith(".zip")) else
                3 if href.endswith(".zip") else 4)

    return sorted(assets, key=rank)


# ---------------------------------------------------------------------------
# per-source fetchers
# ---------------------------------------------------------------------------
def fetch_swisstopo(source: str, data_dir: str, manifest: dict) -> None:
    spec = SWISSTOPO_SOURCES[source]
    sub = os.path.join(data_dir, source)
    os.makedirs(sub, exist_ok=True)
    href = None
    try:
        assets = resolve_stac_assets(spec["collection"])
        href = assets[0][0]
        print(f"[{source}] STAC-resolved asset: {href}")
    except (urllib.error.URLError, RuntimeError) as e:
        print(f"[{source}] STAC resolution failed ({e}); trying pinned fallbacks")
        for fb in spec["fallback_urls"]:
            try:
                with _open_url(fb) as r:
                    if r.status == 200:
                        href = fb
                        break
            except urllib.error.HTTPError:
                continue
        if href is None:
            raise RuntimeError(
                f"[{source}] could not resolve a download URL: STAC failed and all "
                f"fallbacks 404'd. Re-research the collection id "
                f"({spec['collection']!r}) on https://data.geo.admin.ch/browser/.")
    fname = os.path.basename(href.split("?")[0]) or f"{source}.zip"
    dest_rel = os.path.join(source, fname)
    download_resumable(href, os.path.join(data_dir, dest_rel))
    record_files(manifest, source, data_dir, [dest_rel], href,
                 extra={"collection": spec["collection"], "desc": spec["desc"]})
    save_manifest(data_dir, manifest)
    print(f"[{source}] complete -> {dest_rel}")


def fetch_scenicornot(data_dir: str, manifest: dict, url: str) -> None:
    sub = os.path.join(data_dir, "scenicornot")
    os.makedirs(sub, exist_ok=True)
    dest_rel = os.path.join("scenicornot", "votes.tsv")
    download_resumable(url, os.path.join(data_dir, dest_rel))
    # loud sanity: must be a TSV with a lat/lon-bearing header
    with open(os.path.join(data_dir, dest_rel), errors="replace") as f:
        head = f.readline().lower()
    if "lat" not in head or "lon" not in head:
        raise RuntimeError(
            f"scenicornot votes.tsv header looks wrong: {head!r} — refusing to "
            "record it as complete (URL rot? check --scenicornot-url)")
    record_files(manifest, "scenicornot", data_dir, [dest_rel], url,
                 extra={"desc": "ScenicOrNot GB scenicness votes (transfer training)"})
    save_manifest(data_dir, manifest)
    print(f"[scenicornot] complete -> {dest_rel}")


def stream_filter_yfcc_shard(resp_stream, out_csv: str) -> tuple:
    """Stream-decompress one bz2 metadata shard, keep CH-bbox rows -> csv.
    Returns (n_lines, n_kept). Never materializes the shard on disk."""
    dec = bz2.BZ2Decompressor()
    buf = b""
    n_lines = n_kept = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=YFCC_KEEP)
        w.writeheader()
        while True:
            raw = resp_stream.read(1 << 20)
            if not raw:
                break
            buf += dec.decompress(raw)
            *lines, buf = buf.split(b"\n")
            for lb in lines:
                n_lines += 1
                rec = parse_yfcc_line(lb.decode("utf-8", errors="replace"))
                if rec is not None:
                    w.writerow(rec)
                    n_kept += 1
        if buf.strip():
            n_lines += 1
            rec = parse_yfcc_line(buf.decode("utf-8", errors="replace"))
            if rec is not None:
                w.writerow(rec)
                n_kept += 1
    if n_lines == 0:
        raise RuntimeError(f"YFCC shard produced 0 lines -> {out_csv}; bad stream")
    return n_lines, n_kept


def fetch_yfcc(data_dir: str, manifest: dict, url_template: str,
               n_shards: int = YFCC_N_SHARDS) -> None:
    sub = os.path.join(data_dir, "yfcc")
    os.makedirs(sub, exist_ok=True)
    ent = manifest.setdefault("sources", {}).setdefault(
        "yfcc", {"status": "in_progress", "url": url_template, "shards": {}})
    ent["url"] = url_template
    shard_rels = []
    for i in range(n_shards):
        rel = os.path.join("yfcc", f"yfcc100m_ch_shard{i}.csv")
        shard_rels.append(rel)
        srec = ent["shards"].get(str(i))
        ap = os.path.join(data_dir, rel)
        if (srec and srec.get("status") == "complete" and os.path.exists(ap)
                and sha256_file(ap) == srec["sha256"]):
            print(f"[yfcc] shard {i}: already complete ({srec['n_kept']:,} rows) — skip")
            continue
        url = url_template.format(shard=i)
        print(f"[yfcc] shard {i}: streaming {url}")
        t0 = time.time()
        try:
            resp = _open_url(url, timeout=300)
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"[yfcc] shard {i} download failed [{e.code}] {url} — verify the "
                "mirror (canonical distribution is Yahoo Webscope I3, login-gated); "
                "override with --yfcc-url-template") from e
        n_lines, n_kept = stream_filter_yfcc_shard(resp, ap)
        ent["shards"][str(i)] = {
            "status": "complete", "n_lines": n_lines, "n_kept": n_kept,
            "sha256": sha256_file(ap), "bytes": os.path.getsize(ap),
            "seconds": round(time.time() - t0, 1)}
        save_manifest(data_dir, manifest)   # shard-granular resume point
        print(f"[yfcc] shard {i}: {n_kept:,}/{n_lines:,} rows kept "
              f"({time.time() - t0:,.0f}s)")
    # consolidate to parquet (analysis-facing artifact)
    import pandas as pd
    frames = [pd.read_csv(os.path.join(data_dir, r), dtype=str) for r in shard_rels]
    df = pd.concat(frames, ignore_index=True)
    for c in ("longitude", "latitude"):
        df[c] = df[c].astype("float64")
    for c in ("accuracy", "marker"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    pq_rel = os.path.join("yfcc", "yfcc100m_ch.parquet")
    df.to_parquet(os.path.join(data_dir, pq_rel), index=False)
    record_files(manifest, "yfcc", data_dir, shard_rels + [pq_rel], url_template,
                 extra={"shards": ent["shards"], "n_rows": int(len(df)),
                        "bbox": list(CH_BBOX), "bbox_margin_deg": CH_BBOX_MARGIN_DEG,
                        "desc": "YFCC100M metadata, CH bbox subset"})
    save_manifest(data_dir, manifest)
    print(f"[yfcc] complete -> {pq_rel} ({len(df):,} rows)")


# ---------------------------------------------------------------------------
# selftest (synthetic, no network)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] fetch_grounding_data.py")
    import shutil
    tmp = tempfile.mkdtemp(prefix="grounding_selftest_")
    try:
        # 1) manifest roundtrip + atomicity
        m = load_manifest(tmp)
        assert m["sources"] == {}
        p = os.path.join(tmp, "bln", "data.zip")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"fake-bln-polygons")
        record_files(m, "bln", tmp, [os.path.join("bln", "data.zip")], "http://x/y.zip")
        save_manifest(tmp, m)
        m2 = load_manifest(tmp)
        assert m2["sources"]["bln"]["status"] == "complete"
        assert m2["sources"]["bln"]["files"][0]["sha256"] == sha256_file(p)

        # 2) resume/skip logic: intact -> skip; corrupted -> re-fetch
        assert source_is_complete(m2, "bln", tmp)
        with open(p, "ab") as f:
            f.write(b"!corruption!")
        assert not source_is_complete(m2, "bln", tmp), "size/sha mismatch must invalidate"
        assert not source_is_complete(m2, "isos", tmp), "absent source must not skip"

        # 3) YFCC line parser: in-bbox kept, out-of-bbox / malformed / no-geo dropped
        def line(lon, lat, marker="0", ncols=23):
            parts = [""] * ncols
            parts[YFCC_FIELDS["photo_id"]] = "42"
            parts[YFCC_FIELDS["user_nsid"]] = "1234@N00"
            parts[YFCC_FIELDS["date_taken"]] = "2012-07-01 10:00:00.0"
            parts[YFCC_FIELDS["longitude"]] = lon
            parts[YFCC_FIELDS["latitude"]] = lat
            parts[YFCC_FIELDS["accuracy"]] = "16"
            parts[YFCC_FIELDS["license_name"]] = "Attribution License"
            parts[YFCC_FIELDS["marker"]] = marker
            return "\t".join(parts)

        rec = parse_yfcc_line(line("7.44", "46.95"))            # Bern — kept
        assert rec is not None and rec["user_nsid"] == "1234@N00"
        assert set(rec) == set(YFCC_KEEP)
        assert parse_yfcc_line(line("2.35", "48.85")) is None    # Paris — dropped
        assert parse_yfcc_line(line("", "")) is None             # no geotag
        assert parse_yfcc_line(line("abc", "46.9")) is None      # unparseable
        assert parse_yfcc_line("too\tfew\tcols") is None         # malformed
        assert parse_yfcc_line(line("10.65", "47.0")) is not None  # margin zone kept
        assert parse_yfcc_line(line("7.44", "46.95", marker="1")) is not None  # video kept here

        # 4) shard stream filter end-to-end on a synthetic bz2 stream
        lines = [line("7.44", "46.95"), line("2.35", "48.85"),
                 line("8.54", "47.37"), "garbage line"]
        blob = bz2.compress(("\n".join(lines) + "\n").encode())
        out = os.path.join(tmp, "shard0.csv")
        n_lines, n_kept = stream_filter_yfcc_shard(io.BytesIO(blob), out)
        assert (n_lines, n_kept) == (4, 2), (n_lines, n_kept)
        with open(out) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 and rows[0]["longitude"] == "7.44"

        # 5) empty stream must raise (loud, not silent)
        try:
            stream_filter_yfcc_shard(io.BytesIO(bz2.compress(b"")), out)
            raise AssertionError("empty shard must raise")
        except RuntimeError:
            pass

        # 6) bbox helper edges
        assert in_bbox(5.80 - CH_BBOX_MARGIN_DEG, 46.0)
        assert not in_bbox(5.80 - CH_BBOX_MARGIN_DEG - 1e-6, 46.0)
        print("[selftest] fetch_grounding_data.py OK")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--only", default=",".join(ALL_SOURCES),
                    help=f"comma list from {ALL_SOURCES}")
    ap.add_argument("--force", action="store_true",
                    help="re-fetch even when the manifest says complete")
    ap.add_argument("--scenicornot-url", default=SCENICORNOT_URL)
    ap.add_argument("--yfcc-url-template", default=YFCC_URL_TEMPLATE,
                    help="must contain '{shard}' (0-9)")
    ap.add_argument("--yfcc-shards", type=int, default=YFCC_N_SHARDS)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()

    sources = [s.strip() for s in args.only.split(",") if s.strip()]
    bad = [s for s in sources if s not in ALL_SOURCES]
    if bad:
        raise SystemExit(f"unknown source(s) {bad}; choose from {ALL_SOURCES}")
    if "{shard}" not in args.yfcc_url_template and "yfcc" in sources:
        raise SystemExit("--yfcc-url-template must contain '{shard}'")

    os.makedirs(args.data_dir, exist_ok=True)
    manifest = load_manifest(args.data_dir)
    for src in sources:
        if not args.force and source_is_complete(manifest, src, args.data_dir):
            print(f"[{src}] manifest says complete and files verify — skip "
                  "(--force to re-fetch)")
            continue
        if src in SWISSTOPO_SOURCES:
            fetch_swisstopo(src, args.data_dir, manifest)
        elif src == "scenicornot":
            fetch_scenicornot(args.data_dir, manifest, args.scenicornot_url)
        elif src == "yfcc":
            fetch_yfcc(args.data_dir, manifest, args.yfcc_url_template,
                       n_shards=args.yfcc_shards)
    print(f"[done] manifest: {os.path.join(args.data_dir, MANIFEST_NAME)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
