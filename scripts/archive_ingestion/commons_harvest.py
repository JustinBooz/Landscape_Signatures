#!/usr/bin/env python
"""commons_harvest.py — maximal-recall Wikimedia Commons metadata harvest for CH (the §7 "scene
lane, near-clone of flickr_harvest.py"). Network-only, CPU-light, durable, resumable. Additive to
the v2 campaign; touches nothing live.

Two stages, both crash-safe + resumable:
  1. GEOSEARCH tiling — recursive bbox-quadtree over the CH bbox (list=geosearch, namespace 6),
     splitting any cell that hits the 500-result API cap until under it (the same wall the Flickr
     tiler and commons_geo_count.py defeat; a simple radius/grid harvest silently truncates dense
     cells). Emits unique (pageid, lat, lon, title) to geo.jsonl.
  2. IMAGEINFO enrichment — batched action=query prop=imageinfo|categories (url|mime|size|
     extmetadata) for every unique pageid not yet enriched → url, mime, width/height, license,
     artist, DateTimeOriginal, categories. Structural filter: keep mime image/* only (drops the
     PDFs/DjVu/video). The MANDATORY outdoor-photo SEMANTIC gate (Commons carries SVG maps, scans,
     artwork) is a DOWNSTREAM pass on categories+embedding, not here.

Output (mirrors v2_data/flickr/): v2_data/commons/{geo.jsonl, photos.jsonl} → photos.parquet at
--finalize. At the deferred pack step this becomes provider="commons", crop_version=0, single-frame
`img` — the identical v2 crop-lane contract as Flickr (build_corrected_manifest auto-detects
`corrected-commons` tars).

Usage:
  python commons_harvest.py --selftest              # one small bbox, offline-ish (1-2 live calls)
  python commons_harvest.py --harvest               # full CH (resumable)
  python commons_harvest.py --finalize              # geo/photos jsonl -> deduped parquet
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
# Commons REQUIRES a descriptive User-Agent (policy); requests without one get 403'd.
UA = "landscape-signatures/1.0 (https://github.com/; justinbooz@gmail.com) research metadata harvest"
OUT_DIR = os.environ.get("COMMONS_OUT", "/home/jubooz/landscape_signatures/v2_data/commons")

# CH bbox, geosearch gsbbox convention: (top, left, bottom, right) = (latmax, lonmin, latmin, lonmax)
CH_BBOX = (47.85, 5.90, 45.75, 10.55)
GS_CAP = 500          # API hard cap on gslimit
CELL_CAP = 450        # subdivide above this (margin under GS_CAP so we never silently truncate)
MIN_BBOX_DEG = 0.01   # ~1 km floor; below this, accept + log residual rather than recurse forever
BATCH = 50            # imageinfo pageids per call
SLEEP = 0.3           # polite inter-request pause
MAXLAG = 5            # honor Commons replication lag (policy)


def api_get(params, tries=4):
    params = dict(params); params.update(format="json", maxlag=MAXLAG)
    url = API + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.load(r)
            if "error" in d and d["error"].get("code") == "maxlag":
                time.sleep(2 + 2 * i); continue      # server asked us to back off
            return d
        except Exception:
            time.sleep(0.5 + i)                       # sanitized: never echo the URL (no secrets, but consistent)
    return None


def geosearch(bbox):
    """One geosearch page for a bbox. Returns list of {pageid,title,lat,lon} (<= GS_CAP)."""
    d = api_get({"action": "query", "list": "geosearch",
                 "gsbbox": "%f|%f|%f|%f" % bbox, "gslimit": GS_CAP,
                 "gsnamespace": 6, "gsprimary": "primary"})
    if not d:
        return None
    return d.get("query", {}).get("geosearch", [])


def split4(b):
    t, l, bo, r = b
    ml, mo = (t + bo) / 2.0, (l + r) / 2.0
    return [(t, l, ml, mo), (t, mo, ml, r), (ml, l, bo, mo), (ml, mo, bo, r)]


def ch_grid(step=0.15):
    """Seed the tiling with API-valid cells. geosearch's gsbbox has a MAX SIZE, so the whole-CH
    bbox is rejected (returns no `query` key → looks empty). commons_geo_count.py uses this same
    ~0.15° (~12-16 km) grid; each cell then recurses on the 500-cap via split4. Grid spans the CH
    bounding box (border spillover kept; filtered to CH at the deferred pack step)."""
    top, left, bot, right = CH_BBOX
    cells, la = [], bot
    while la < top:
        lo = left
        while lo < right:
            cells.append((min(la + step, top), lo, la, min(lo + step, right)))  # (top,left,bot,right)
            lo += step
        la += step
    return cells


def strip_html(s):
    import re
    return re.sub(r"<[^>]+>", "", s or "").strip()


class GeoTiler:
    def __init__(self, out_dir, log):
        self.log = log
        self.seen = set()
        self.path = os.path.join(out_dir, "geo.jsonl")
        if os.path.exists(self.path):
            for ln in open(self.path):
                try:
                    self.seen.add(str(json.loads(ln)["pageid"]))
                except Exception:
                    pass
            if self.seen:
                self.log("resume: %d pageids already tiled" % len(self.seen))
        self.f = open(self.path, "a")
        self.residual = 0

    def _emit(self, hits):
        for h in hits:
            pid = str(h.get("pageid"))
            if not pid or pid in self.seen:
                continue
            self.seen.add(pid)
            self.f.write(json.dumps({"pageid": pid, "title": h.get("title"),
                                     "lat": h.get("lat"), "lon": h.get("lon")}) + "\n")
        self.f.flush()

    def tile(self, bbox):
        hits = geosearch(bbox)
        if hits is None:
            self.log("!! geosearch failed at bbox=%s — skipping (rerun to fill)" % (bbox,))
            return
        time.sleep(SLEEP)
        if len(hits) < CELL_CAP:
            self._emit(hits)
            return
        # at/over the cap — must subdivide or we truncate this cell
        if (bbox[0] - bbox[2]) > MIN_BBOX_DEG:
            for sub in split4(bbox):
                self.tile(sub)
        else:
            self.residual += 1
            self.log("!! residual cap at floor bbox=%s (%d>=%d) — keeping first page LOUD"
                     % (bbox, len(hits), CELL_CAP))
            self._emit(hits)


def enrich(out_dir, log, limit=None):
    """IMAGEINFO pass: read geo.jsonl unique pageids, batch-fetch metadata, append to photos.jsonl
    (skips pageids already enriched). Structural filter: image/* only. `limit` caps the number of
    NEW pageids enriched this call (selftest use)."""
    geo_path = os.path.join(out_dir, "geo.jsonl")
    if not os.path.exists(geo_path):
        sys.exit("no geo.jsonl — run the geosearch tiling first (--harvest)")
    geo = {}
    for ln in open(geo_path):
        try:
            r = json.loads(ln); geo[str(r["pageid"])] = r
        except Exception:
            pass
    ph_path = os.path.join(out_dir, "photos.jsonl")
    done = set()
    if os.path.exists(ph_path):
        for ln in open(ph_path):
            try:
                done.add(str(json.loads(ln)["pageid"]))
            except Exception:
                pass
    todo = [p for p in geo if p not in done]
    if limit is not None:
        todo = todo[:limit]
    log("enrich: %d pageids total, %d already enriched, %d to do" % (len(geo), len(done), len(todo)))
    f = open(ph_path, "a")
    n_img = n_non = 0
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        d = api_get({"action": "query", "pageids": "|".join(chunk),
                     "prop": "imageinfo|categories", "cllimit": "max",
                     "iiprop": "url|mime|size|extmetadata"})
        time.sleep(SLEEP)
        if not d:
            log("!! imageinfo batch failed (%d ids) — rerun to fill" % len(chunk)); continue
        pages = d.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            pid = str(pid)
            g = geo.get(pid, {})
            ii = (page.get("imageinfo") or [{}])[0]
            mime = ii.get("mime", "")
            if not mime.startswith("image/"):
                n_non += 1
                continue                              # drop PDFs/DjVu/video (structural)
            em = ii.get("extmetadata", {}) or {}
            def emv(k):
                return (em.get(k) or {}).get("value")
            cats = "|".join(c.get("title", "").replace("Category:", "")
                            for c in (page.get("categories") or []))
            row = {"pageid": pid, "title": page.get("title") or g.get("title"),
                   "lat": g.get("lat"), "lon": g.get("lon"),
                   "img_url": ii.get("url"), "mime": mime,
                   "width": ii.get("width"), "height": ii.get("height"),
                   "license": emv("LicenseShortName"), "license_url": emv("LicenseUrl"),
                   "artist": strip_html(emv("Artist")), "datetime": emv("DateTimeOriginal"),
                   "categories": cats, "source": "commons"}
            f.write(json.dumps(row) + "\n"); n_img += 1
        f.flush()
        if (i // BATCH) % 20 == 0:
            log("  enriched %d/%d (kept %d img, dropped %d non-image)"
                % (min(i + BATCH, len(todo)), len(todo), n_img, n_non))
    log("enrich DONE: %d image rows, %d non-image dropped" % (n_img, n_non))


def finalize(out_dir, log):
    import pandas as pd
    path = os.path.join(out_dir, "photos.jsonl")
    if not os.path.exists(path):
        sys.exit("no photos.jsonl to finalize — run --harvest first")
    rows, seen = [], set()
    for ln in open(path):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        pid = str(r.get("pageid"))
        if pid in seen:
            continue
        seen.add(pid); rows.append(r)
    df = pd.DataFrame(rows)
    outp = os.path.join(out_dir, "photos.parquet")
    df.to_parquet(outp, index=False)
    log("finalized %d unique Commons files -> %s" % (len(df), outp))
    if len(df):
        log("with geo+url: %d | licenses:\n%s"
            % (int((df["lat"].notna() & df["img_url"].notna()).sum()),
               df["license"].value_counts(dropna=False).head(12).to_string()))
        # rough outdoor-gate preview: how many are obviously non-outdoor by category keyword
        nonout = df["categories"].fillna("").str.contains(
            "SVG|map|Maps|diagram|scan|document|coat of arms|logo|artwork|painting|drawing",
            case=False, regex=True).sum()
        log("category-flagged likely-non-outdoor (preview only; real gate is embedding-space): %d"
            % int(nonout))


def _selftest():
    # one small dense bbox around Zurich HB; asserts the pipeline returns image rows with fields.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        log = print
        t = GeoTiler(td, log)
        # a FLOOR-sized cell (== MIN_BBOX_DEG tall) so tile() never recurses — one geosearch call;
        # central Zurich guarantees it's non-empty. Enrichment is capped to one batch for speed.
        t.tile((47.377, 8.535, 47.367, 8.545))
        assert os.path.exists(os.path.join(td, "geo.jsonl")), "geo.jsonl not written"
        ng = sum(1 for _ in open(os.path.join(td, "geo.jsonl")))
        assert ng > 0, "geosearch returned nothing for central Zurich — API/UA problem?"
        enrich(td, log, limit=BATCH)
        rows = [json.loads(l) for l in open(os.path.join(td, "photos.jsonl"))]
        assert rows, "no enriched rows"
        r0 = rows[0]
        for k in ("pageid", "lat", "lon", "img_url", "mime", "license", "source"):
            assert k in r0, "missing field %s" % k
        assert all(x["mime"].startswith("image/") for x in rows), "non-image leaked past the filter"
        finalize(td, log)
        print("[selftest] PASS — tiled %d, enriched %d image rows, schema+filter OK" % (ng, len(rows)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--harvest", action="store_true", help="geosearch tiling + imageinfo enrich (resumable)")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    os.makedirs(a.out, exist_ok=True)
    log = lambda *m: print("[%s]" % time.strftime("%F %T"), *m, flush=True)
    if a.harvest:
        grid = ch_grid()
        log("commons geosearch tiling over %d CH grid cells (bbox %s)" % (len(grid), CH_BBOX))
        tiler = GeoTiler(a.out, log)
        for i, cell in enumerate(grid):
            tiler.tile(cell)
            if (i + 1) % 20 == 0:
                log("  grid %d/%d cells · %d unique pageids so far" % (i + 1, len(grid), len(tiler.seen)))
        log("tiling DONE: %d unique pageids (residual-capped cells: %d)"
            % (len(tiler.seen), tiler.residual))
        enrich(a.out, log)
    if a.finalize or a.harvest:
        finalize(a.out, log)
    if not (a.harvest or a.finalize):
        ap.error("nothing to do — pass --harvest, --finalize, or --selftest")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
