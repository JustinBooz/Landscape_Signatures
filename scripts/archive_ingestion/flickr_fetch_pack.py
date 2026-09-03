#!/usr/bin/env python
"""flickr_fetch_pack.py — turn the flickr_harvest catalogue into v2-native crop shards.

Reads v2_data/flickr/photos.parquet, downloads each photo's JPEG, QC-gates it, EXIF-
orients it, and packs it into webdataset tars that the EXISTING v2 extractor + manifest
builder consume with zero special-casing:

  v2_data/corrected_crops/flickr/native/corrected-flickr-NNNNNN.tar
      <photo_id>.img.jpg     EXIF-oriented full-frame JPEG (extractor center-crops to 518)
      <photo_id>.meta.json   v2 identity payload + tourist/local provenance extras

Integration seam (all verified by --selftest against the REAL build_corrected_manifest):
  * source is auto-detected as `corrected-flickr` from the tar name (source_dataset_of).
  * image_type is the single-frame literal "img"; image_uid comes from reproject_fix.image_uid
    (provider=flickr, suffix="", image_type=img, fov=native, crop_version=0) so it can NEVER
    collide with any reprojected/seq/expansion row.
  * crop_version=0 = "native full-frame, EXIF-oriented, no reprojection / no lens correction".
    The extractor's adaptive_transform resizes shortest-edge->518 then CENTER-CROPS (never
    squashes), so no aspect distortion is possible.

THE ONE required live edit at integration time (documented, NOT applied here because the
campaign is live): add  "flickr": {0, 3}  to build_corrected_manifest.CROP_VERSION_EXPECTED
and to the extractor's provider allow-list. --selftest simulates this in-memory and proves
a produced shard passes _meta_fields + source_dataset_of.

Extraction (post-campaign, when the 7B expansion/single-frame mode is ported — the same
port the finalizer already gates on; AIM/V-JEPA2 already have it):
  extract_7b_embeddings.py --v2 --expansion --shard-dir .../corrected_crops/flickr/native

QC: Flickr content_type=1 already restricts to photographs, so structural QC suffices —
reject shortest-edge < 518 (can't clean-crop), aspect ratio > MAX_AR (panorama/banner),
decode failures. A semantic outdoor-scene gate (embedding-space, via qc_archetype_images)
is the recommended belt-and-suspenders downstream pass and is documented, not required here.

Usage:
  python flickr_fetch_pack.py --selftest         # OFFLINE: synth shard -> validate contract
  python flickr_fetch_pack.py                     # download+pack all harvested photos (resumable)
  python flickr_fetch_pack.py --limit 200         # small real batch
"""
import argparse, io, json, os, sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
from reproject_fix import image_uid            # canonical uid — no drift (undistort_seq pattern)

from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = 200_000_000           # allow big originals; guard against decompression bombs

IN_PARQUET = f"{REPO}/v2_data/flickr/photos.parquet"
OUT_DIR = os.environ.get("FLICKR_CROP_OUT", f"{REPO}/v2_data/corrected_crops/flickr/native")
LEDGER = os.environ.get("FLICKR_PACK_LEDGER", f"{REPO}/v2_data/flickr/packed_ids.txt")
PROVIDER = "flickr"
VARIANT = "native"
CROP_VERSION = 0
SHARD_SIZE = int(os.environ.get("FLICKR_SHARD_SIZE", "2000"))   # photos per tar (env-overridable)
STORE_EDGE = 800                               # downscale so shortest edge ~= this (>=518, saves space)
MIN_EDGE = 518                                 # reject below: a clean 518 center-crop needs this
MAX_AR = 2.8                                   # reject aspect ratio beyond this (panoramas/banners)
UA = {"User-Agent": "landscape-signatures/1.0 (research; justinbooz@gmail.com)"}


def pick_url(row):
    for k in ("url_l", "url_c", "url_o"):      # large -> medium -> original
        u = row.get(k)
        # pandas NaN is TRUTHY (float) — a bare `if u:` returned NaN here and every
        # missing-url photo burned 3 retry-sleeps and died unledgered (2026-07-31 stall:
        # the catalogue tail has a contiguous 6.3%-NaN url_l region). String-guard.
        if isinstance(u, str) and u:
            return u
    # fall back to the constructed static URL — server/secret are present for 100% of rows
    sv, sc = row.get("server"), row.get("secret")
    if isinstance(sv, str) and sv and isinstance(sc, str) and sc:
        return "https://live.staticflickr.com/%s/%s_%s_b.jpg" % (sv, row["photo_id"], sc)
    return None


GONE = object()          # sentinel: URL is permanently dead (404/410) — ledger, never retry


def fetch_bytes(url, tries=3):
    import urllib.error
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return GONE
            time.sleep(1 + 2 * i)
        except Exception:
            time.sleep(1 + 2 * i)
    return None


def qc_and_render(raw):
    """bytes -> (jpeg_bytes, w, h) after EXIF-orient + downscale, or (None, reason)."""
    try:
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im)       # bake orientation (extractor's Image.open won't)
        im = im.convert("RGB")
    except Exception:
        return None, "decode_fail"
    w, h = im.size
    short, long_ = min(w, h), max(w, h)
    if short < MIN_EDGE:
        return None, "too_small(%dx%d)" % (w, h)
    if long_ / short > MAX_AR:
        return None, "aspect(%.2f)" % (long_ / short)
    if short > STORE_EDGE:                      # downscale, keep >= MIN_EDGE
        scale = STORE_EDGE / short
        im = im.resize((max(MIN_EDGE, round(w * scale)), max(MIN_EDGE, round(h * scale))),
                       Image.BICUBIC)
        w, h = im.size
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue(), (w, h)


def build_meta(row, jpg_wh):
    pid = str(row["photo_id"])
    return {
        "provider": PROVIDER, "pano_id": pid, "suffix": "",
        "crop_version": CROP_VERSION, "image_type": "img",
        "image_uid": image_uid(PROVIDER, pid, "", "img", VARIANT, crop_version=CROP_VERSION),
        "license": row.get("license", "unknown"),
        "lat": float(row["lat"]), "lon": float(row["lon"]),
        "capture_date": row.get("datetaken"),
        "is_ugc": True, "fov_deg": None, "fov_variant": VARIANT,
        "resolve": "flickr_download", "camera_type": "flickr-fullframe",
        "width": jpg_wh[0], "height": jpg_wh[1],
        # ---- tourist/local + provenance extras (manifest ignores unknown keys; preserved) ----
        "flickr_owner": row.get("owner"), "flickr_ownername": row.get("ownername"),
        "flickr_datetaken": row.get("datetaken"), "flickr_dateupload": row.get("dateupload"),
        "flickr_accuracy": row.get("accuracy"), "flickr_license_id": row.get("license_id"),
        "flickr_title": row.get("title"), "flickr_tags": row.get("tags"),
        "flickr_views": row.get("views"),
    }


class ShardWriter:
    """Crash-safe rolling tar writer: corrected-flickr-NNNNNN.tar via .part + atomic rename.
    Packed keys are ledgered ONLY at shard finalize (close) — per-add ledgering loses the
    in-flight .part's photos on any kill/restart (2026-07-30 fix; commons_fetch_pack same)."""
    def __init__(self, out_dir, ledger=None):
        self.out_dir = out_dir
        self.ledger = ledger
        self.pending = []
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if f.startswith("corrected-flickr-")
                    and f.endswith(".tar")]
        self.idx = (max([int(f.split("-")[-1].split(".")[0]) for f in existing]) + 1
                    if existing else 0)
        self.tf = None
        self.n_in_shard = 0

    def _open(self):
        self.part = os.path.join(self.out_dir, "corrected-flickr-%06d.tar.part" % self.idx)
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


# --------------------------------------------------------------------------- selftest
def selftest():
    """OFFLINE: synth a 2-photo shard, then validate it against the REAL manifest contract."""
    import tempfile, importlib
    d = tempfile.mkdtemp(prefix="flickr_st_")
    sw = ShardWriter(d)
    rows = [
        {"photo_id": "999000111", "lat": 46.62, "lon": 8.03, "license": "CC-BY-2.0",
         "datetaken": "2024-07-01 10:00:00", "owner": "1@N01", "ownername": "a",
         "accuracy": 16, "license_id": "4", "title": "t", "tags": "", "views": 5,
         "dateupload": "1719820800"},
        {"photo_id": "999000222", "lat": 47.37, "lon": 8.54, "license": "All-Rights-Reserved",
         "datetaken": "2023-05-01 12:00:00", "owner": "2@N02", "ownername": "b",
         "accuracy": 12, "license_id": "0", "title": "u", "tags": "", "views": 9,
         "dateupload": "1682937600"},
    ]
    for r in rows:
        im = Image.new("RGB", (900, 600), (100, 140, 100))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
        jpg, wh = qc_and_render(buf.getvalue())
        assert jpg is not None, "selftest QC unexpectedly rejected a 900x600 image"
        sw.add(str(r["photo_id"]), jpg, build_meta(r, wh))
    sw.close()
    tar = os.path.join(d, "corrected-flickr-000000.tar")
    assert os.path.exists(tar), "shard not produced"

    # validate against the REAL contract functions
    import build_corrected_manifest as B
    B.CROP_VERSION_EXPECTED = dict(B.CROP_VERSION_EXPECTED)
    B.CROP_VERSION_EXPECTED["flickr"] = {0, 3}          # the one documented integration edit
    stem = "native__corrected-flickr-000000"
    sd = B.source_dataset_of(stem)
    assert sd == "corrected-flickr", "source_dataset_of -> %r (expected corrected-flickr)" % sd
    n_ok = 0
    with tarfile.open(tar) as tf:
        metas = {m.name[:-len(".meta.json")]: json.loads(tf.extractfile(m).read())
                 for m in tf.getmembers() if m.name.endswith(".meta.json")}
    for key, meta in metas.items():
        fields = B._meta_fields(meta, "img", stem, key)   # RAISES if the contract is violated
        assert fields["image_uid"] and fields["source"] == "flickr"
        assert fields["crop_version"] == 0
        n_ok += 1
    # uid uniqueness + determinism
    uids = [m["image_uid"] for m in metas.values()]
    assert len(set(uids)) == len(uids), "image_uid collision"
    assert metas["999000111"]["image_uid"] == image_uid("flickr", "999000111", "", "img",
                                                         "native", crop_version=0)
    print("SELFTEST PASS: %d samples validate against build_corrected_manifest "
          "(source_dataset_of=%s, _meta_fields OK, uids unique+deterministic)" % (n_ok, sd))
    print("  produced tar:", tar)
    print("  integration edit required: CROP_VERSION_EXPECTED['flickr'] = {0, 3}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=IN_PARQUET)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return

    import pandas as pd
    if not os.path.exists(a.inp):
        sys.exit("no harvest parquet at %s — run flickr_harvest.py --finalize first" % a.inp)
    df = pd.read_parquet(a.inp)
    df = df[df["lat"].notna() & df["lon"].notna()]
    packed = set(open(LEDGER).read().split()) if os.path.exists(LEDGER) else set()
    todo = [r for r in df.to_dict("records") if str(r["photo_id"]) not in packed]
    if a.limit:
        todo = todo[:a.limit]
    print("[pack] %d photos to fetch (%d already packed)" % (len(todo), len(packed)), flush=True)

    led = open(LEDGER, "a")
    sw = ShardWriter(a.out, ledger=led)
    stats = {"ok": 0, "reject": 0, "download_fail": 0}
    rej = {}

    def work(r):
        u = pick_url(r)
        if not u:
            return r, None, "no_url"
        raw = fetch_bytes(u)
        if raw is None:
            return r, None, "download_fail"
        if raw is GONE:
            return r, None, "gone_404"
        jpg, res = qc_and_render(raw)
        return r, jpg, res

    with ThreadPoolExecutor(a.workers) as ex:
        for r, jpg, res in ex.map(work, todo):
            pid = str(r["photo_id"])
            if jpg is None:
                if res == "download_fail":
                    stats["download_fail"] += 1     # transient-unknown: unledgered, retried next run
                else:
                    stats["reject"] += 1            # QC reject or 404-gone: permanent, ledgered
                    rej[res.split("(")[0]] = rej.get(res.split("(")[0], 0) + 1
                    led.write(pid + "\n")
                continue
            sw.add(pid, jpg, build_meta(r, res))     # ledgered at shard close, not here
            stats["ok"] += 1
            if stats["ok"] % 1000 == 0:
                print("[pack] ok=%d reject=%d dl_fail=%d rej_by=%s" % (
                    stats["ok"], stats["reject"], stats["download_fail"], rej), flush=True)
    sw.close()
    print("[pack] DONE ok=%d reject=%d(%s) download_fail=%d -> %s"
          % (stats["ok"], stats["reject"], rej, stats["download_fail"], a.out), flush=True)


if __name__ == "__main__":
    main()
