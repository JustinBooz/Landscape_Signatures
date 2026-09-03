#!/usr/bin/env python
"""flickr_harvest.py — maximal-recall metadata harvest of geotagged Flickr photos in
Switzerland, structured for (a) ingestion into the v2 crop pipeline as the `flickr`
source lane and (b) a downstream tourists-vs-locals analysis.

WHY METADATA FIRST. This lane is deliberately split into harvest (this file, cheap,
network-only, no disk pressure) and fetch+pack (flickr_fetch_pack.py, heavy: pixels +
disk + GPU extraction). You harvest the full metadata catalogue first, see exactly what
is there per license / per QC-eligibility, and only then decide what pixels to pull.

THE 4000-CAP PROBLEM (the core of "as many valid images as possible"). Flickr's
photos.search returns at most ~4000 results per distinct query, no matter how you page.
So a single bbox over Switzerland silently truncates to 4000. To get EVERYTHING we
recursively subdivide until every leaf query reports total <= CELL_CAP (<4000), then page
that leaf fully. Subdivision is bbox-quadtree first; when a leaf is already at the minimum
bbox size and STILL over the cap (dense urban cores), we switch to UPLOAD-DATE-WINDOW
bisection on that same cell — which always terminates the count under 4000. Nothing is
ever silently dropped: a leaf that cannot be resolved even at the floor is logged LOUDLY
with its residual count (never a silent cap).

TOURIST/LOCAL METADATA (Fischer / Crandall method). The classification keys on
photographer identity + time, not pixels: a user whose photos in an area span a long
period = local; a short single visit = tourist. So every row keeps `owner` (stable user
NSID), `ownername`, `datetaken`, `dateupload`, plus geo. That is sufficient for the
within-CH span-based split; the fuller "home city" inference (per-user global timeline)
is an optional second-pass enrichment documented in the ingestion doc, not run here.

SECRET HANDLING. The Flickr api_key is read from Flickr_secret.md and NEVER printed;
network errors are sanitized because a urllib exception echoes the full URL (which carries
the key). Do not add logging that prints a request URL.

Output (under v2_data/flickr/ by default):
  photos.jsonl        append-only, one JSON object per photo (crash-safe durable record)
  cells_done.txt      resumable ledger of completed top-level grid cells
  harvest.log         progress
Run `--finalize` to fold photos.jsonl → photos.parquet (deduped by photo id).

Usage:
  python flickr_harvest.py --selftest              # tiny 1-cell dry run, no ledger writes
  python flickr_harvest.py                          # full CH harvest (resumable)
  python flickr_harvest.py --licenses cc            # restrict to redistributable CC set
  python flickr_harvest.py --finalize               # jsonl -> deduped parquet
"""
import argparse, json, os, re, sys, time, urllib.parse, urllib.request

REPO = "/home/jubooz/landscape_signatures"
SECRET = f"{REPO}/Flickr_secret.md"
OUT_DIR = os.environ.get("FLICKR_OUT", f"{REPO}/v2_data/flickr")

# Switzerland bbox (lon/lat), a hair wider than the national border; the pipeline's own
# CH-occlusion + EPSG:2056 bounds do the exact clip downstream, so a loose bbox here only
# costs a few border queries and guarantees no interior loss.
CH_BBOX = (5.90, 45.75, 10.55, 47.85)      # minlon, minlat, maxlon, maxlat

CELL_CAP = 3500            # resolve a leaf only when total <= this (< Flickr's ~4000 wall)
MIN_BBOX_DEG = 0.02        # ~2 km: floor for bbox subdivision; below this, split by time
PER_PAGE = 500             # requested; Flickr serves FEWER (~250) per page when extras are large
MAX_PAGES = 20             # page ceiling per leaf — covers a CELL_CAP leaf even at ~250/page
RETRIEVABLE_WALL = 4000    # Flickr's hard per-query result ceiling, regardless of paging
GRID_DEG = 0.20            # top-level resumable grid cell size
EPOCH_MIN = 1              # 1970 — global lower bound for date-window bisection
# extras: everything the tourist/local split + the crop lane need, in one call
EXTRAS = "geo,license,date_taken,date_upload,owner_name,url_l,url_c,url_o,o_dims,tags,views,media"

# Flickr license id -> label (flickr.photos.licenses.getInfo)
LICENSE_LABEL = {
    "0": "All-Rights-Reserved", "1": "CC-BY-NC-SA-2.0", "2": "CC-BY-NC-2.0",
    "3": "CC-BY-NC-ND-2.0", "4": "CC-BY-2.0", "5": "CC-BY-SA-2.0", "6": "CC-BY-ND-2.0",
    "7": "No-known-copyright", "8": "US-Government-Work", "9": "CC0-1.0",
    "10": "Public-Domain-Mark", "11": "Public-Domain-Mark", "12": "Public-Domain-Mark",
}
LICENSE_SETS = {
    "all": None,                                   # every license (max recall) — DEFAULT
    "cc": "4,5,7,8,9,10",                          # redistributable open set
    "cc_plus_nc": "1,2,3,4,5,6,7,8,9,10",          # any Creative-Commons-ish
}


def load_api_key():
    txt = open(SECRET).read()
    m = re.search(r'(?i)\b(?:api[_ ]?key|key)\b\s*[:=]\s*([0-9a-f]{32})', txt) \
        or re.search(r'\b([0-9a-f]{32})\b', txt)
    if not m:
        sys.exit("no 32-hex Flickr api_key found in Flickr_secret.md")
    return m.group(1)


class Throttle:
    """Token-bucket ~<=1 req/s (Flickr's ceiling is 3600/hr/key). Configurable via env."""
    def __init__(self, rps=None):
        self.min_interval = 1.0 / float(rps or os.environ.get("FLICKR_RPS", "0.95"))
        self.t = 0.0
    def wait(self):
        now = time.monotonic()
        dt = self.t + self.min_interval - now
        if dt > 0:
            time.sleep(dt)
        self.t = time.monotonic()


class Flickr:
    def __init__(self, api_key):
        self.key = api_key
        self.th = Throttle()
        self.calls = 0

    def search(self, bbox, page=1, licenses=None, tmin=None, tmax=None):
        """One photos.search page. Returns (photos_list, total, pages). Never prints the key."""
        p = dict(method="flickr.photos.search", api_key=self.key,
                 bbox="%f,%f,%f,%f" % bbox, has_geo=1, media="photos", content_type=1,
                 extras=EXTRAS, per_page=PER_PAGE, page=page,
                 min_upload_date=(tmin if tmin is not None else EPOCH_MIN),
                 format="json", nojsoncallback=1)
        if tmax is not None:
            p["max_upload_date"] = tmax
        if licenses:
            p["license"] = licenses
        url = "https://api.flickr.com/services/rest/?" + urllib.parse.urlencode(p)
        self.th.wait()
        last = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=40) as r:
                    d = json.load(r)
                self.calls += 1
                if d.get("stat") != "ok":
                    # Flickr app error (rate limit 105, etc.) — back off and retry
                    last = "flickr code=%s" % d.get("code")
                    time.sleep(2 + 3 * attempt)
                    continue
                ph = d["photos"]
                return ph.get("photo", []), int(ph.get("total", 0)), int(ph.get("pages", 0))
            except Exception:
                last = "http/transport error"        # sanitized: never surface url (has key)
                time.sleep(2 + 3 * attempt)
        raise RuntimeError("flickr.search failed after retries (%s)" % last)


def split_bbox(b):
    lo1, la1, lo2, la2 = b
    mlo, mla = (lo1 + lo2) / 2, (la1 + la2) / 2
    return [(lo1, la1, mlo, mla), (mlo, la1, lo2, mla),
            (lo1, mla, mlo, la2), (mlo, mla, lo2, la2)]


def row_from_photo(ph):
    """Normalize a Flickr search photo dict → the durable row we keep."""
    def g(k):
        v = ph.get(k)
        return v if v not in ("", None) else None
    lic = str(ph.get("license", ""))
    return {
        "photo_id": str(ph.get("id")),
        "owner": g("owner"),                 # stable user NSID — the tourist/local key
        "ownername": g("ownername"),
        "lat": float(ph["latitude"]) if g("latitude") else None,
        "lon": float(ph["longitude"]) if g("longitude") else None,
        "accuracy": int(ph["accuracy"]) if g("accuracy") else None,   # 1..16 (16=street)
        "datetaken": g("datetaken"),
        "dateupload": g("dateupload"),
        "license_id": lic,
        "license": LICENSE_LABEL.get(lic, "unknown"),
        "title": g("title"),
        "tags": g("tags"),
        "views": int(ph["views"]) if g("views") else None,
        "url_l": g("url_l"), "url_c": g("url_c"), "url_o": g("url_o"),
        "width_o": g("width_o"), "height_o": g("height_o"),
        "secret": g("secret"), "server": g("server"),
    }


class Harvester:
    def __init__(self, api, out_dir, licenses, log):
        self.api = api
        self.licenses = licenses
        self.log = log
        self.seen = set()
        self.jsonl_path = os.path.join(out_dir, "photos.jsonl")
        self.jsonl = open(self.jsonl_path, "a")
        self.n_written = 0
        self.residual_truncations = 0
        # preload seen ids for resume (dedup across restarts)
        if os.path.exists(self.jsonl_path):
            for line in open(self.jsonl_path):
                try:
                    self.seen.add(json.loads(line)["photo_id"])
                except Exception:
                    pass
        if self.seen:
            self.log("resume: %d photo ids already on disk" % len(self.seen))

    def _emit_page_photos(self, photos):
        for ph in photos:
            r = row_from_photo(ph)
            pid = r["photo_id"]
            if not pid or pid in self.seen:
                continue
            self.seen.add(pid)
            self.jsonl.write(json.dumps(r) + "\n")
            self.n_written += 1
        self.jsonl.flush()

    def _collect_leaf(self, bbox, total, pages, tmin, tmax, start_page=1):
        """Page through a resolved leaf query (from start_page), stopping on an empty page."""
        if total > RETRIEVABLE_WALL:
            # only reachable in the floor+1-day accept branch — LOUD, never silent:
            self.residual_truncations += 1
            self.log("!! residual cap: bbox=%s window=(%s,%s) total=%d > %d retrievable — "
                     "keeping first ~%d" % (bbox, tmin, tmax, total, RETRIEVABLE_WALL,
                                            RETRIEVABLE_WALL))
        npages = min(pages, MAX_PAGES)
        for pg in range(start_page, npages + 1):
            ph, _, _ = self.api.search(bbox, page=pg, licenses=self.licenses,
                                       tmin=tmin, tmax=tmax)
            if not ph:
                break
            self._emit_page_photos(ph)

    def harvest(self, bbox, tmin=EPOCH_MIN, tmax=None):
        """Recursive: bbox-quadtree to the floor, then upload-date bisection for dense cells."""
        ph, total, pages = self.api.search(bbox, page=1, licenses=self.licenses,
                                           tmin=tmin, tmax=tmax)
        if total == 0:
            return
        if total <= CELL_CAP:
            self._emit_page_photos(ph)               # page-1 photos already in hand
            if pages > 1:
                self._collect_leaf(bbox, total, pages, tmin, tmax, start_page=2)
            return
        # over the cap — subdivide
        width = bbox[2] - bbox[0]
        if width > MIN_BBOX_DEG:
            for sub in split_bbox(bbox):
                self.harvest(sub, tmin, tmax)
        else:
            # bbox at floor and still dense: split the upload-date window
            hi = tmax if tmax is not None else int(time.time())
            lo = tmin
            if hi - lo <= 86400:                     # 1-day window still over cap: accept + log
                self._emit_page_photos(ph)
                self._collect_leaf(bbox, total, pages, tmin, tmax, start_page=2)
                return
            mid = (lo + hi) // 2
            self.harvest(bbox, lo, mid)
            self.harvest(bbox, mid + 1, hi)


def grid_cells(bbox, step):
    lo1, la1, lo2, la2 = bbox
    cells, la = [], la1
    while la < la2:
        lo = lo1
        while lo < lo2:
            cells.append((lo, la, min(lo + step, lo2), min(la + step, la2)))
            lo += step
        la += step
    return cells


def finalize(out_dir, log):
    import pandas as pd
    path = os.path.join(out_dir, "photos.jsonl")
    if not os.path.exists(path):
        sys.exit("no photos.jsonl to finalize")
    rows, seen = [], set()
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r["photo_id"] in seen:
            continue
        seen.add(r["photo_id"])
        rows.append(r)
    df = pd.DataFrame(rows)
    out = os.path.join(out_dir, "photos.parquet")
    df.to_parquet(out, index=False)
    log("finalized %d unique photos -> %s" % (len(df), out))
    # quick license + tourist/local-readiness summary
    if len(df):
        by_lic = df["license"].value_counts()
        log("by license:\n" + by_lic.to_string())
        n_owner = df["owner"].nunique()
        log("distinct photographers (owner NSIDs): %d" % n_owner)
        log("rows with datetaken+owner (tourist/local-ready): %d"
            % int((df["owner"].notna() & df["datetaken"].notna()).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--licenses", choices=list(LICENSE_SETS), default="all",
                    help="all=every license (max recall, default); cc=redistributable")
    ap.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat override")
    ap.add_argument("--selftest", action="store_true",
                    help="one tiny bbox, print rows, no ledger/jsonl writes")
    ap.add_argument("--finalize", action="store_true", help="fold jsonl -> deduped parquet")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "harvest.log"), "a") if not a.selftest else None

    def log(m):
        line = "[%s] %s" % (time.strftime("%F %T"), m)
        print(line, flush=True)
        if logf:
            logf.write(line + "\n"); logf.flush()

    if a.finalize:
        finalize(a.out, log)
        return

    api = Flickr(load_api_key())
    licenses = LICENSE_SETS[a.licenses]

    if a.selftest:
        # a small, dense-ish alpine village bbox (Grindelwald ~0.05 deg)
        bb = (8.02, 46.60, 8.07, 46.65)
        ph, total, pages = api.search(bb, page=1, licenses=licenses)
        print("SELFTEST bbox=%s  total=%d  pages=%d  page1=%d photos  api_calls=%d"
              % (bb, total, pages, len(ph), api.calls))
        for r in [row_from_photo(x) for x in ph[:5]]:
            print("  id=%(photo_id)s owner=%(owner)s taken=%(datetaken)s "
                  "acc=%(accuracy)s lic=%(license)s (%(lat)s,%(lon)s)" % r)
        print("OK — fields present:", sorted(row_from_photo(ph[0]).keys()) if ph else "(no photos in cell)")
        return

    bbox = tuple(float(x) for x in a.bbox.split(",")) if a.bbox else CH_BBOX
    done_path = os.path.join(a.out, "cells_done.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    h = Harvester(api, a.out, licenses, log)
    cells = grid_cells(bbox, GRID_DEG)
    log("harvest start: %d grid cells, licenses=%s, %d already done"
        % (len(cells), a.licenses, len(done)))
    for i, cell in enumerate(cells):
        sig = "%.3f_%.3f_%.3f_%.3f" % cell
        if sig in done:
            continue
        before = h.n_written
        h.harvest(cell)
        with open(done_path, "a") as f:
            f.write(sig + "\n")
        log("cell %d/%d %s: +%d photos (total kept=%d, api_calls=%d)"
            % (i + 1, len(cells), sig, h.n_written - before, len(h.seen), api.calls))
    log("HARVEST COMPLETE: %d unique photos, %d api calls, %d residual-cap cells"
        % (len(h.seen), api.calls, h.residual_truncations))
    log("next: python flickr_harvest.py --finalize   (jsonl -> photos.parquet)")


if __name__ == "__main__":
    main()
