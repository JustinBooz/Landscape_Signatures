#!/usr/bin/env python
"""gbif_flora_harvest.py — harvest geotagged Swiss plant observations from GBIF as a
LABEL/TEACHER source for the flora subspace. These are NOT scene rows and never enter the
crop manifest; they supply species-at-location supervision (FloristicHead / v_flora).

Filters (defaults): country=CH, mediaType=StillImage, basisOfRecord=HUMAN_OBSERVATION
(field photos, not the ~818k specimen scans), kingdom=Plantae. Captures the label payload:
species/genus/family + taxonKey, lat/lon + coordinateUncertainty, eventDate/year, license,
datasetKey, and the media image URL (so pixels can be pulled later if wanted — but as
LABELS even CC-BY-NC is usable; only public *display* needs CC-BY/CC0).

THE OFFSET WALL. GBIF's occurrence/search caps offset at 100k, so a single query cannot
page past 100k results. We partition by (year, month) — every Swiss-plant monthly slice is
well under 100k — and offset-paginate each slice fully. Resumable by partition. No GBIF
account needed. For the full multi-million-row Download API path (async DwC-A, needs a free
GBIF account), see the ingestion doc — this search-API lane is credential-free and
sufficient for the CH plant slice.

Usage:
  python gbif_flora_harvest.py --selftest        # one month, print a few rows
  python gbif_flora_harvest.py                     # full CH Plantae harvest -> parquet
  python gbif_flora_harvest.py --kingdom all       # every taxon (not just plants)
"""
import argparse, json, os, sys, time, urllib.parse, urllib.request

REPO = "/home/jubooz/landscape_signatures"
OUT_DIR = os.environ.get("GBIF_OUT", f"{REPO}/v2_data/gbif")
API = "https://api.gbif.org/v1/occurrence/search"
UA = {"User-Agent": "landscape-signatures/1.0 (research; justinbooz@gmail.com)"}
KINGDOM_KEY = {"plantae": 6, "animalia": 1, "fungi": 5}     # GBIF kingdom taxonKeys
PAGE = 300                                                  # GBIF max limit
OFFSET_WALL = 100000


def api_get(params, tries=6):
    url = API + "?" + urllib.parse.urlencode(params)
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
                return json.load(r)
        except Exception as e:
            last = str(e)[:50]
            time.sleep(2 + 3 * i)
    raise RuntimeError("gbif api failed: %s" % last)


def base_params(kingdom):
    p = dict(country="CH", mediaType="StillImage", basisOfRecord="HUMAN_OBSERVATION",
             limit=0)
    if kingdom != "all":
        p["kingdomKey"] = KINGDOM_KEY[kingdom]
    return p


def row_from_occ(o):
    media = o.get("media") or []
    img = next((m for m in media if (m.get("type") == "StillImage" and m.get("identifier"))),
               media[0] if media else {})
    return {
        "gbif_id": o.get("key"),
        "scientific_name": o.get("scientificName"),
        "species": o.get("species"), "genus": o.get("genus"), "family": o.get("family"),
        "kingdom": o.get("kingdom"),
        "taxon_key": o.get("taxonKey"), "accepted_taxon_key": o.get("acceptedTaxonKey"),
        "lat": o.get("decimalLatitude"), "lon": o.get("decimalLongitude"),
        "coord_uncertainty_m": o.get("coordinateUncertaintyInMeters"),
        "event_date": o.get("eventDate"), "year": o.get("year"), "month": o.get("month"),
        "license": o.get("license"), "dataset_key": o.get("datasetKey"),
        "recorded_by": o.get("recordedBy"),
        "media_url": img.get("identifier"), "media_format": img.get("format"),
    }


def harvest_slice(kingdom, year, month, sink, seen, log):
    p = base_params(kingdom); p.update(year=year, month=month, limit=1)
    d = api_get(p)
    total = d.get("count", 0)
    if total == 0:
        return 0
    if total > OFFSET_WALL:                    # should never happen for CH monthly plant slices
        log("!! slice %d-%02d total=%d > offset wall %d — LOUD: sub-partition needed (not silent)"
            % (year, month, total, OFFSET_WALL))
        total = OFFSET_WALL
    got = 0
    p["limit"] = PAGE
    for off in range(0, min(total, OFFSET_WALL), PAGE):
        p["offset"] = off
        d = api_get(p)
        res = d.get("results", [])
        if not res:
            break
        for o in res:
            r = row_from_occ(o)
            gid = r["gbif_id"]
            if gid is None or gid in seen:
                continue
            seen.add(gid)
            sink.write(json.dumps(r) + "\n")
            got += 1
        if d.get("endOfRecords"):
            break
    sink.flush()
    return got


def finalize(out_dir, log):
    import pandas as pd
    path = os.path.join(out_dir, "flora.jsonl")
    if not os.path.exists(path):
        sys.exit("no flora.jsonl to finalize")
    seen, rows = set(), []
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r["gbif_id"] in seen:
            continue
        seen.add(r["gbif_id"]); rows.append(r)
    df = pd.DataFrame(rows)
    out = os.path.join(out_dir, "flora.parquet")
    df.to_parquet(out, index=False)
    log("finalized %d unique observations -> %s" % (len(df), out))
    if len(df):
        log("with media_url: %d | distinct species: %d | license mix:\n%s"
            % (int(df["media_url"].notna().sum()), df["species"].nunique(),
               df["license"].value_counts().to_string()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--kingdom", choices=list(KINGDOM_KEY) + ["all"], default="plantae")
    ap.add_argument("--year-min", type=int, default=2005)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "gbif_harvest.log"), "a") if not a.selftest else None

    def log(m):
        line = "[%s] %s" % (time.strftime("%F %T"), m)
        print(line, flush=True)
        if logf:
            logf.write(line + "\n"); logf.flush()

    if a.finalize:
        finalize(a.out, log); return

    if a.selftest:
        p = base_params(a.kingdom); p.update(year=2023, month=7, limit=3)
        d = api_get(p)
        print("SELFTEST CH %s 2023-07: count=%d" % (a.kingdom, d.get("count")))
        for o in d.get("results", [])[:3]:
            r = row_from_occ(o)
            print("  %s | %s | (%s,%s) | %s | media=%s"
                  % (r["gbif_id"], r["species"], r["lat"], r["lon"], r["license"],
                     bool(r["media_url"])))
        print("OK fields:", sorted(row_from_occ(d["results"][0])) if d.get("results") else "(none)")
        return

    year_max = time.localtime().tm_year
    done_path = os.path.join(a.out, "slices_done.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    seen = set()
    jsonl_path = os.path.join(a.out, "flora.jsonl")
    if os.path.exists(jsonl_path):
        for line in open(jsonl_path):
            try:
                seen.add(json.loads(line)["gbif_id"])
            except Exception:
                pass
    sink = open(jsonl_path, "a")
    log("gbif harvest: kingdom=%s years %d-%d, %d slices done, %d obs on disk"
        % (a.kingdom, a.year_min, year_max, len(done), len(seen)))
    total = 0
    for year in range(a.year_min, year_max + 1):
        for month in range(1, 13):
            sig = "%d-%02d" % (year, month)
            if sig in done:
                continue
            got = harvest_slice(a.kingdom, year, month, sink, seen, log)
            with open(done_path, "a") as f:
                f.write(sig + "\n")
            total += got
            if got:
                log("slice %s: +%d (total kept=%d)" % (sig, got, len(seen)))
    log("HARVEST COMPLETE: %d unique observations kept" % len(seen))
    log("next: python gbif_flora_harvest.py --finalize")


if __name__ == "__main__":
    main()
