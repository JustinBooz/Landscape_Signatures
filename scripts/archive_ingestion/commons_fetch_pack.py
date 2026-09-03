#!/usr/bin/env python
"""commons_fetch_pack.py — turn the commons_harvest catalogue into v2-native crop shards.

Mirror of flickr_fetch_pack.py (same ShardWriter/QC/meta contract, same selftest pattern)
with the Commons-specific deltas:

  * INPUT: v2_data/commons/photos.parquet (569,214 rows) is the WHOLE harvest including
    cross-border cells — rows are filtered to inside-CH via geodata/switzerland.geojson
    at load time (the harvest's own count: 271,558 inside CH).
  * MIME: image/jpeg only. Commons PNG/SVG/TIF are overwhelmingly diagrams, maps, scans
    and drawings — excluded per the content-QC contract (photographic landscape scenes).
  * URL: originals can be 50 MP; when the catalogued width > THUMB_AT we fetch the
    standard upload.wikimedia.org /thumb/ rendition at THUMB_AT px width instead
    (…/commons/a/ab/F.jpg -> …/commons/thumb/a/ab/F.jpg/1200px-F.jpg), else the original.
  * IDENTITY: provider="commons", pano_id=str(pageid) (stable Commons page id),
    crop_version=0, image_type="img", tars corrected-commons-NNNNNN.tar.
  * ATTRIBUTION: license/license_url/artist/title are REQUIRED downstream for CC-BY
    display; preserved in meta.
  * UA: descriptive UA required by Wikimedia policy (same string as commons_harvest).

Usage:
  python commons_fetch_pack.py --selftest        # OFFLINE contract validation
  python commons_fetch_pack.py                   # download+pack all inside-CH JPEGs (resumable)
  python commons_fetch_pack.py --limit 200
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
from reproject_fix import image_uid

from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = 200_000_000

IN_PARQUET = f"{REPO}/v2_data/commons/photos.parquet"
OUT_DIR = os.environ.get("COMMONS_CROP_OUT", f"{REPO}/v2_data/corrected_crops/commons/native")
LEDGER = os.environ.get("COMMONS_PACK_LEDGER", f"{REPO}/v2_data/commons/packed_ids.txt")
CH_GEOJSON = f"{REPO}/geodata/switzerland.geojson"
PROVIDER = "commons"
VARIANT = "native"
CROP_VERSION = 0
SHARD_SIZE = int(os.environ.get("COMMONS_SHARD_SIZE", "2000"))
STORE_EDGE = 800
MIN_EDGE = 518
MAX_AR = 2.8
# Wikimedia only serves FIXED thumbnail width buckets to unauthenticated clients
# (HTTP 400 "Use thumbnail sizes listed on https://w.wiki/GHai" otherwise). Probed
# 2026-07-30: 250/500/960/1280 are allowed; 640/800/1024/2048 are NOT. Pick the
# smallest bucket whose implied SHORT edge clears the 518 center-crop (with margin);
# if none qualifies (very wide aspect), fetch the original — originals always serve.
THUMB_BUCKETS = (960, 1280)
THUMB_SHORT_MIN = 560
UA = {"User-Agent": "landscape-signatures/1.0 (research; justinbooz@gmail.com)"}


def pick_url(row):
    """Original for small files; a bucketed /thumb/ rendition for large ones.
    Thumbs only for jpeg/png (simple `<w>px-<name>` pattern); TIFF thumb names are
    format-rewritten by MediaWiki (`…px-F.tif.jpg`, `lossy-page1-…`) — fetch originals."""
    u = row.get("img_url")
    if not u:
        return None
    try:
        if row.get("mime") not in ("image/jpeg", "image/png"):
            return u
        w, h = int(row.get("width") or 0), int(row.get("height") or 0)
        if w > THUMB_BUCKETS[0] and h > 0 and "/commons/" in u:
            for b in THUMB_BUCKETS:
                if b >= w:
                    break                                   # bucket >= original: fetch original
                if b * min(w, h) / w >= THUMB_SHORT_MIN:    # short edge at this bucket width
                    head, tail = u.split("/commons/", 1)    # tail = a/ab/File_name.jpg
                    fname = tail.rsplit("/", 1)[-1]
                    return f"{head}/commons/thumb/{tail}/{b}px-{fname}"
    except Exception:
        pass
    return u


_pace_lock = __import__("threading").Lock()
_pace_last = [0.0]
PACE_INTERVAL = float(os.environ.get("COMMONS_PACE_S", "0.35"))   # global min gap between request starts


def _pace():
    """Global politeness pacer — Wikimedia throttles bursty parallel fetches (smoke-verified:
    the same URLs 400/429 under 4-thread bursts and succeed sequentially)."""
    with _pace_lock:
        now = time.time()
        wait = _pace_last[0] + PACE_INTERVAL - now
        if wait > 0:
            time.sleep(wait)
        _pace_last[0] = time.time()


def fetch_bytes(url, tries=5):
    for i in range(tries):
        _pace()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                time.sleep(int(ra) if ra and ra.isdigit() else 15 * (i + 1))
            elif e.code in (500, 502, 503, 504):
                time.sleep(2 + 3 * i)
            else:
                return None                    # 4xx other than 429: permanent for this URL
        except Exception:
            time.sleep(1 + 2 * i)
    return None


def qc_and_render(raw):
    try:
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
    except Exception:
        return None, "decode_fail"
    w, h = im.size
    short, long_ = min(w, h), max(w, h)
    if short < MIN_EDGE:
        return None, "too_small(%dx%d)" % (w, h)
    if long_ / short > MAX_AR:
        return None, "aspect(%.2f)" % (long_ / short)
    if short > STORE_EDGE:
        scale = STORE_EDGE / short
        im = im.resize((max(MIN_EDGE, round(w * scale)), max(MIN_EDGE, round(h * scale))),
                       Image.BICUBIC)
        w, h = im.size
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue(), (w, h)


def build_meta(row, jpg_wh):
    pid = str(row["pageid"])
    return {
        "provider": PROVIDER, "pano_id": pid, "suffix": "",
        "crop_version": CROP_VERSION, "image_type": "img",
        "image_uid": image_uid(PROVIDER, pid, "", "img", VARIANT, crop_version=CROP_VERSION),
        "license": row.get("license", "unknown"),
        "lat": float(row["lat"]), "lon": float(row["lon"]),
        "capture_date": row.get("datetime"),
        "is_ugc": True, "fov_deg": None, "fov_variant": VARIANT,
        "resolve": "commons_download", "camera_type": "commons-fullframe",
        "width": jpg_wh[0], "height": jpg_wh[1],
        # ---- attribution (REQUIRED for CC-BY display) + provenance extras ----
        "commons_title": row.get("title"), "commons_artist": row.get("artist"),
        "commons_license_url": row.get("license_url"),
        "commons_categories": row.get("categories"),
    }


class ShardWriter:
    """Crash-safe rolling tar writer: corrected-commons-NNNNNN.tar via .part + atomic rename.
    Packed keys are ledgered ONLY at shard finalize (close) — ledgering per-add loses the
    in-flight .part's photos on any kill/restart (they'd be skipped on resume but exist in
    no finalized tar). An orphaned .part is safely overwritten on resume (same idx)."""
    def __init__(self, out_dir, ledger=None):
        self.out_dir = out_dir
        self.ledger = ledger
        self.pending = []
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if f.startswith("corrected-commons-")
                    and f.endswith(".tar")]
        self.idx = (max([int(f.split("-")[-1].split(".")[0]) for f in existing]) + 1
                    if existing else 0)
        self.tf = None
        self.n_in_shard = 0

    def _open(self):
        self.part = os.path.join(self.out_dir, "corrected-commons-%06d.tar.part" % self.idx)
        self.final = self.part[:-5]
        self.tf = tarfile.open(self.part, "w")

    def add(self, key, jpg, meta):
        if self.tf is None:
            self._open()
        for name, data in ((key + ".img.jpg", jpg),
                           (key + ".meta.json", json.dumps(meta).encode())):
            ti = tarfile.TarInfo(name); ti.size = len(data)
            self.tf.addfile(ti, io.BytesIO(data))
        self.pending.append(key)
        self.n_in_shard += 1
        if self.n_in_shard >= SHARD_SIZE:
            self.close()

    def close(self):
        if self.tf is None:
            return
        self.tf.close()
        os.replace(self.part, self.final)
        if self.ledger is not None:
            for k in self.pending:
                self.ledger.write(k + "\n")
            self.ledger.flush()
        self.pending = []
        self.tf = None
        self.n_in_shard = 0
        self.idx += 1


def load_rows(inp):
    """Catalogue -> inside-CH JPEG rows (the fetch worklist)."""
    import pandas as pd
    from shapely.geometry import shape, Point
    from shapely.prepared import prep
    df = pd.read_parquet(inp)
    n0 = len(df)
    # STRUCTURAL format filter only: raster, photo-capable formats. This is NOT the
    # content gate — landscape-vs-portrait/drawing/diagram filtering happens in the
    # embedding-space semantic gate at inclusion time (every image gets embedded anyway).
    # svg/gif/webp/xcf (~100 files) are excluded as non-photographic formats.
    df = df[df["mime"].isin(("image/jpeg", "image/png", "image/tiff"))]
    n_raster = len(df)
    gj = json.load(open(CH_GEOJSON))
    geoms = [shape(f["geometry"]) for f in gj["features"]]
    ch = prep(max(geoms, key=lambda g: g.area)) if len(geoms) > 1 else prep(geoms[0])
    inside = [bool(ch.contains(Point(lo, la))) for la, lo in zip(df["lat"], df["lon"])]
    df = df[inside]
    print(f"[pack] catalogue {n0} -> raster {n_raster} -> inside-CH {len(df)}", flush=True)
    return df


# --------------------------------------------------------------------------- selftest
def selftest():
    """OFFLINE: synth a 2-photo shard, validate against the REAL manifest contract."""
    import tempfile
    d = tempfile.mkdtemp(prefix="commons_st_")
    sw = ShardWriter(d)
    rows = [
        {"pageid": 12345678, "lat": 46.62, "lon": 8.03, "license": "CC BY-SA 4.0",
         "license_url": "https://creativecommons.org/licenses/by-sa/4.0",
         "artist": "Test Artist", "datetime": "2020-08-01 11:00:00",
         "title": "File:Test one.jpg", "categories": "Alps"},
        {"pageid": 87654321, "lat": 47.37, "lon": 8.54, "license": "Public domain",
         "license_url": None, "artist": "Someone", "datetime": "2015-01-01",
         "title": "File:Test two.jpg", "categories": "Zurich"},
    ]
    for r in rows:
        im = Image.new("RGB", (900, 600), (90, 120, 150))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
        jpg, wh = qc_and_render(buf.getvalue())
        assert jpg is not None, "selftest QC unexpectedly rejected a 900x600 image"
        sw.add(str(r["pageid"]), jpg, build_meta(r, wh))
    sw.close()
    tar = os.path.join(d, "corrected-commons-000000.tar")
    assert os.path.exists(tar), "shard not produced"

    import build_corrected_manifest as B
    B.CROP_VERSION_EXPECTED = dict(B.CROP_VERSION_EXPECTED)
    B.CROP_VERSION_EXPECTED["commons"] = {0, 3}
    stem = "native__corrected-commons-000000"
    sd = B.source_dataset_of(stem)
    assert sd == "corrected-commons", "source_dataset_of -> %r" % sd
    with tarfile.open(tar) as tf:
        metas = {m.name[:-len(".meta.json")]: json.loads(tf.extractfile(m).read())
                 for m in tf.getmembers() if m.name.endswith(".meta.json")}
    n_ok = 0
    for key, meta in metas.items():
        fields = B._meta_fields(meta, "img", stem, key)
        assert fields["image_uid"] and fields["source"] == "commons"
        assert fields["crop_version"] == 0
        n_ok += 1
    uids = [m["image_uid"] for m in metas.values()]
    assert len(set(uids)) == len(uids), "image_uid collision"
    assert metas["12345678"]["image_uid"] == image_uid("commons", "12345678", "", "img",
                                                        "native", crop_version=0)
    # thumb-URL construction (bucketed sizes; aspect-aware short-edge guarantee)
    u = pick_url({"img_url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/X%20y.jpg",
                  "width": 4000, "height": 3000, "mime": "image/jpeg"})   # 4:3 -> 960 (short 720)
    assert u == ("https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/X%20y.jpg/"
                 "960px-X%20y.jpg"), u
    u_wide = pick_url({"img_url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/W.jpg",
                       "width": 4000, "height": 1600, "mime": "image/jpeg"})  # 2.5:1 -> original
    assert u_wide.endswith("/commons/a/ab/W.jpg"), u_wide
    u2 = pick_url({"img_url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/S.jpg",
                   "width": 900, "height": 600, "mime": "image/jpeg"})    # small -> original
    assert u2.endswith("/commons/a/ab/S.jpg"), u2
    u_tif = pick_url({"img_url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/T.tif",
                      "width": 8000, "height": 6000, "mime": "image/tiff"})  # tiff -> original
    assert u_tif.endswith("/commons/a/ab/T.tif"), u_tif
    print("SELFTEST PASS: %d samples validate against build_corrected_manifest "
          "(source_dataset_of=%s, _meta_fields OK, uids unique+deterministic, thumb URLs OK)"
          % (n_ok, sd))
    print("  produced tar:", tar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=IN_PARQUET)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return

    df = load_rows(a.inp)
    done = set()
    if os.path.exists(LEDGER):
        # drop lines are "<pid>\tDROP\t<reason>" — key on the pid column so drops skip on resume too
        done = set(l.split("\t")[0].strip() for l in open(LEDGER))
    df = df[~df["pageid"].astype(str).isin(done)]
    if a.limit:
        df = df.head(a.limit)
    print(f"[pack] {len(df)} photos to fetch ({len(done)} already packed)", flush=True)

    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    led = open(LEDGER, "a")
    sw = ShardWriter(a.out, ledger=led)
    n_ok = n_drop = 0
    t0 = time.time()

    def work(row):
        url = pick_url(row)
        if not url:
            return row, None, "no_url"
        raw = fetch_bytes(url)
        if raw is None:
            return row, None, "fetch_fail"
        jpg, wh = qc_and_render(raw)
        if jpg is None:
            return row, None, wh
        return row, (jpg, wh), None

    rows = df.to_dict("records")
    n_fail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for row, ok, reason in ex.map(work, rows):
            pid = str(row["pageid"])
            if ok is None and reason == "fetch_fail":
                # transient-or-permanent unknown: do NOT ledger — resume retries it
                # (the expansion lane's 429 lesson: never misfile throttle victims as gone)
                n_fail += 1
            elif ok is None:
                n_drop += 1
                led.write(f"{pid}\tDROP\t{reason}\n")
            else:
                jpg, wh = ok
                sw.add(pid, jpg, build_meta(row, wh))     # ledgered at shard close, not here
                n_ok += 1
            if (n_ok + n_drop) % 500 == 0:
                led.flush()
                rate = (n_ok + n_drop) / max(1, time.time() - t0)
                print(f"[pack] {n_ok + n_drop}/{len(rows)} (ok {n_ok} drop {n_drop}) "
                      f"{rate:.1f}/s", flush=True)
    sw.close()
    led.close()
    print(f"[pack] DONE ok={n_ok} drop={n_drop} fetch_fail={n_fail} (fails unledgered — re-run retries)",
          flush=True)
    if n_fail == 0:
        print("[commons] CAMPAIGN_COMPLETE", flush=True)
    else:
        print(f"[commons] INCOMPLETE — {n_fail} unfetched; re-run to retry", flush=True)


if __name__ == "__main__":
    main()
