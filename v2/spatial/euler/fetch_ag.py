"""Aargau AGIS LiDAR 2024 (best-density source, 85 pts/m²) — Euler CPU job (user ruling 2026-09-04).

Route: `https://api.geo.ag.ch/v1/data/downloads/AGIS.kai_lidarpoint24/download/LAS/gemeinde_<Name>`
— one on-demand zip per municipality (GET only; the server builds the archive first, minutes; no
HTTP Range: a download must complete in one stream; Aarau = 24.6 GB). Municipalities = the 196 with
corpus frames (`out/ag_municipalities_frames.csv`, names from the geodata sidecar). Per municipality:
download → unzip → every LAS converted to LAZ (lazrs) under
<root>/cantonal/ag_lidar2024/<tx>-<ty>/ (per-tile dirs with provenance.json = source_id + year, the
loader's authority; the municipality record lives under _municipalities/<Name>/), per-file provenance (header bounds, point count / format,
class histogram from a 1 M-point sample, sha1), a tile index (1-km LV95 tiles → files) so the
loader can gather a 3×3 neighbourhood, the class legend, and the zip deleted. Idempotent per
municipality. Licence: AGIS open data (registry: open) — attribution to confirm.

Usage: python fetch_ag.py --municipality Wiliberg [--root out] | --index i --nindex n
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import time
import urllib.parse
import zipfile

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_ID = "ag_lidar2024"
URL = "https://api.geo.ag.ch/v1/data/downloads/AGIS.kai_lidarpoint24/download/LAS/gemeinde_{name}"
# Registry: classes 1,2,3,6,7,9,17,64. 1–18 verbatim ASPRS LAS 1.4; 64 = AGIS-specific (unpublished).
CLASS_LEGEND = {1: "Unclassified", 2: "Ground", 3: "Low Vegetation", 6: "Building", 7: "Low Point (noise)",
                9: "Water", 17: "Bridge Deck", 64: "AGIS-specific class — legend not published; requested"}
LEGEND_SOURCE = "ASPRS LAS 1.4 R15 standard table for 0–18; AGIS product metadata lists codes only (2026-09-04)"


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def name_variants(name):
    """AGIS spells municipalities ASCII-transliterated (Böttstein -> Boettstein; verified 2026-09-05) and, judging
    by the 404s, without the canton suffix; spaces/hyphens are tried as-is, then underscored, then removed."""
    base = name.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("Ä", "Ae").replace("Ö", "Oe").replace("Ü", "Ue").replace("é", "e").replace("è", "e")
    nosfx = re.sub(r"\s*\((AG|SO|LU|ZH|BE)\)\s*$", "", base)
    cands = [base, nosfx, nosfx.replace(" ", "_"), nosfx.replace(" ", ""), nosfx.replace("-", "_")]
    out = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


# Euler's compute nodes reach the API only through the ETH proxy, which drops every stream at ~1200 s
# (measured 2026-09-05: all 57 successes <= 9.5 GB / <= 1227 s; the 42 larger municipalities always broke at
# 7.5-9.8 GB). With a proxy in the environment the cap defaults to 9.2 GB; off-cluster (no proxy) there is none.
MAX_BYTES = int(os.environ.get("AG_MAX_BYTES", "9200000000" if os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") else "0"))
# 2026-09-05 22:45 correction: the cap is the canton's PER-CLIENT TRANSFER QUOTA, not the proxy — a local
# stream with no proxy was cut cleanly at 9.50 GB / ~1200 s ("short read"), six concurrent Euler tasks broke at
# ~1 GB each (sharing one IP), and a 4.7 MB/s stream ran 42 min past 11.8 GB untouched. Archives above
# THROTTLE_ABOVE are therefore streamed at <= MAX_RATE (default 4 MB/s ~ half the quota per window).
THROTTLE_ABOVE = int(os.environ.get("AG_THROTTLE_ABOVE", "8000000000"))
# 2026-09-06 02:30 REVERSAL: throttling is what CAUSES the 1 GiB cuts — every throttled stream on BOTH addresses
# (local Schupfart x5, Euler Bergdietikon after the sync) died at 1.008-1.011 GiB, and the six-way Euler runs that
# shared one pipe at ~1.3 MB/s each did the same; unthrottled streams run to ~9.5 GB / ~20 min. Reading slower than
# the server produces fills a ~1 GiB proxy buffer and the upstream is dropped. Default = NO throttle (0).
MAX_RATE = float(os.environ.get("AG_MAX_RATE", "0"))                # bytes / s; 0 = unthrottled
RETRY_SLEEP_LARGE = int(os.environ.get("AG_RETRY_SLEEP_LARGE", "900"))   # s x attempt, archives > THROTTLE_ABOVE


def download(name, dest, tries=5):
    """One request per attempt: the server BUILDS the archive before answering (minutes for large
    municipalities), so a separate probe would double that wait — a 404 simply moves to the next
    name variant, a 429 backs off, anything else is the real stream."""
    variants = name_variants(name); vi = 0; url = URL.format(name=urllib.parse.quote(variants[0])); err = ""
    total = 0
    for t in range(tries):
        try:
            t_req = time.time()
            with requests.get(url, stream=True, timeout=(60, 1800)) as r:
                print(f"[ag]   {name}: attempt {t + 1} HTTP {r.status_code} after {time.time() - t_req:.0f} s "
                      f"(len={r.headers.get('Content-Length')}, retry-after={r.headers.get('Retry-After')})", flush=True)
                if r.status_code == 404 and vi + 1 < len(variants):
                    vi += 1; url = URL.format(name=urllib.parse.quote(variants[vi])); continue
                if r.status_code == 429:                      # rate limit: honour Retry-After, else back off hard
                    ra = r.headers.get("Retry-After"); wait = int(ra) if (ra and ra.isdigit()) else 600 * (t + 1)
                    print(f"[ag]   {name}: 429 — sleeping {wait} s", flush=True); time.sleep(wait); continue
                if r.status_code != 200:
                    return dict(status=f"http_{r.status_code}", url=url)
                total = int(r.headers.get("Content-Length", 0)); got = 0
                if MAX_BYTES and total > MAX_BYTES:            # proxied streams die at ~1200 s (Euler, 2026-09-05): defer, don't burn the slot
                    return dict(status="deferred", url=url, bytes_expected=total, cap=MAX_BYTES,
                                reason="exceeds the proxied-stream cap (~1200 s x ~7.7 MB/s); fetched off-cluster")
                throttle = MAX_RATE > 0 and total > THROTTLE_ABOVE
                if throttle:
                    print(f"[ag]   {name}: {total/1e9:.1f} GB > {THROTTLE_ABOVE/1e9:.0f} GB -> throttled to {MAX_RATE/1e6:.1f} MB/s", flush=True)
                t_start = time.time()
                with open(dest + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk); got += len(chunk)
                        if throttle:
                            ahead = got / MAX_RATE - (time.time() - t_start)   # seconds ahead of the rate budget
                            if ahead > 0:
                                time.sleep(min(ahead, 5.0))
                if total and got != total:
                    raise IOError(f"short read {got}/{total}")
                os.replace(dest + ".part", dest)
                return dict(status="downloaded", url=url, bytes=got)
        except Exception as e:                            # IncompleteRead / short read: retry from zero after a cool-down
            err = str(e)[:120]
            print(f"[ag]   {name}: attempt {t + 1} broke after {time.time() - t_req:.0f} s: {err}", flush=True)
            # 2026-09-06 00:10: rapid retries after a cut shrink the client's allowance (Schupfart: five cuts at exactly
            # 1 GiB at ~1.3 MB/s while Euler's address still streamed 9.5 GB at 6-8 MB/s) — large archives wait
            # RETRY_SLEEP_LARGE x attempt before the next try, small ones 60 s x attempt
            large = total > THROTTLE_ABOVE
            time.sleep((RETRY_SLEEP_LARGE if large else 60) * (t + 1))
    return dict(status="failed", url=url, error=err, tries=tries)


def convert(las_path, out_dir):
    import laspy
    with laspy.open(las_path) as f:
        h = f.header
        cls = np.zeros(0, dtype=np.uint8)
        for pts in f.chunk_iterator(1_000_000):  # zero-point file guard (see fetch_ne.class_hist)
            cls = np.asarray(pts.classification); break
    las = None if las_path.lower().endswith(".laz") else laspy.read(las_path)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(las_path))[0] + ".laz")
    if las_path.lower().endswith(".laz"):
        shutil.move(las_path, out)                        # already compressed: keep bytes as delivered
    else:
        las.write(out)
    hist = np.bincount(cls.astype(np.int64), minlength=128)[:128]
    area = float((h.maxs[0] - h.mins[0]) * (h.maxs[1] - h.mins[1]))   # covered footprint from the header bounds
    return dict(file=os.path.basename(out), n_points=int(h.point_count), point_format=int(h.point_format.id),
                area_m2=round(area, 1), density_measured_pts_m2=(round(h.point_count / area, 2) if area > 0 else None),
                version=f"{h.version.major}.{h.version.minor}", mins=[float(v) for v in h.mins], maxs=[float(v) for v in h.maxs],
                class_hist_sample={int(i): int(c) for i, c in enumerate(hist) if c}, sha1=sha1(out), bytes=os.path.getsize(out))


def fetch_municipality(name, root):
    out = os.path.join(root, "cantonal", SRC_ID, "_municipalities", re.sub(r"[^A-Za-z0-9_.-]", "_", name))
    prov = os.path.join(out, "provenance.json")
    if os.path.exists(prov):
        return "skip"
    if os.path.exists(prov + ".deferred") and not os.environ.get("AG_RETRY_DEFERRED"):
        return "deferred"                                    # too large for this path; fetched off-cluster (see MAX_BYTES)
    if os.path.exists(prov + ".failed"):
        os.rename(prov + ".failed", prov + ".failed.prev")   # retry a failed municipality on re-run
    os.makedirs(out, exist_ok=True)
    zpath = os.path.join(out, "_download.zip"); t0 = time.time()
    if os.path.exists(zpath) and zipfile.is_zipfile(zpath):
        r = dict(status="downloaded", url=URL.format(name=urllib.parse.quote(name)), bytes=os.path.getsize(zpath), reused=True)
    else:
        r = download(name, zpath)
    if r["status"] != "downloaded":
        tag = ".deferred" if r["status"] == "deferred" else ".failed"
        json.dump(dict(source_id=SRC_ID, municipality=name, download=r, built=time.strftime("%FT%T")), open(prov + tag, "w"), indent=1)
        return r["status"]
    files = []; members_all = []
    with zipfile.ZipFile(zpath) as z:
        members_all = z.namelist()
        members = [m for m in members_all if m.lower().endswith((".las", ".laz"))]
        nested = [m for m in members_all if m.lower().endswith(".zip")]
        for m in nested:                                  # one level of nested archives
            npth = z.extract(m, os.path.join(out, "_las"))
            with zipfile.ZipFile(npth) as z2:
                for m2 in [x for x in z2.namelist() if x.lower().endswith((".las", ".laz"))]:
                    lp = z2.extract(m2, os.path.join(out, "_las"))
                    files.append(convert(lp, out))
                    if os.path.exists(lp): os.unlink(lp)
            os.unlink(npth)
        for m in members:
            lp = z.extract(m, os.path.join(out, "_las"))
            files.append(convert(lp, out))
            if os.path.exists(lp): os.unlink(lp)
    shutil.rmtree(os.path.join(out, "_las"), ignore_errors=True)
    if not files:                                         # keep the archive for inspection, record its listing
        json.dump(dict(source_id=SRC_ID, municipality=name, download=r, members=members_all[:200],
                       error="no .las/.laz members found", built=time.strftime("%FT%T")), open(prov + ".failed", "w"), indent=1)
        return "no_members"
    os.unlink(zpath)
    # Per-tile layout (loader contract, spatial session 2026-09-04): AGIS files are km tiles named <E>_<N>.laz;
    # each goes to <root>/cantonal/ag_lidar2024/<tx>-<ty>/ with its own provenance.json carrying source_id + year
    # (the authority for non-swisstopo files). A file whose bounds straddle tiles is placed by its NAME tile.
    tiles = {}; tile_root = os.path.join(root, "cantonal", SRC_ID)
    for f in files:
        m = re.match(r"(\d{7})_(\d{7})\.laz$", f["file"])
        tx, ty = (int(m.group(1)) // 1000, int(m.group(2)) // 1000) if m else (int(f["mins"][0] // 1000), int(f["mins"][1] // 1000))
        key = f"{tx}-{ty}"; tdir = os.path.join(tile_root, key); os.makedirs(tdir, exist_ok=True)
        shutil.move(os.path.join(out, f["file"]), os.path.join(tdir, f["file"]))
        tprov = os.path.join(tdir, "provenance.json")
        tp = json.load(open(tprov)) if os.path.exists(tprov) else dict(source_id=SRC_ID, provider="AGIS Aargau", year=2024, tile=key, crs="EPSG:2056",
                                                                       class_legend={str(k): v for k, v in CLASS_LEGEND.items()}, legend_source=LEGEND_SOURCE,
                                                                       thinning="none", noise_classes_removed=False, files=[])
        tp["files"] = [x for x in tp["files"] if x["file"] != f["file"]] + [dict(f, municipality=name)]
        tp["years"] = {x["file"]: 2024 for x in tp["files"]}; tp["built"] = time.strftime("%FT%T")
        json.dump(tp, open(tprov, "w"), indent=1)
        tiles.setdefault(key, []).append(f["file"])
    json.dump(dict(source_id=SRC_ID, provider="AGIS Aargau", year=2024, municipality=name, crs="EPSG:2056",
                   licence="AGIS open data (registry: open; attribution to confirm)", download=r, n_files=len(files),
                   n_points=int(sum(f["n_points"] for f in files)),
                   density_measured_pts_m2=(round(sum(f["n_points"] for f in files) / sum(f["area_m2"] for f in files), 2) if files else None),
                   density_source="LAS header point count / header-bounds footprint per file (partial edge tiles use their real footprint)",
                   class_legend={str(k): v for k, v in CLASS_LEGEND.items()},
                   legend_source=LEGEND_SOURCE, thinning="none", noise_classes_removed=False, files=files, tiles=tiles,
                   seconds=round(time.time() - t0), built=time.strftime("%FT%T")), open(prov, "w"), indent=1)
    return "ok"


def main(a):
    if a.municipality:
        names = [a.municipality]
    elif a.list:                                          # explicit name list (the off-cluster large set)
        names = [l.strip() for l in open(a.list) if l.strip()]
        if a.reverse:
            names = names[::-1]
        names = names[a.index::a.nindex]
    else:
        df = pd.read_csv(os.path.join(HERE, "out", "ag_municipalities_frames.csv"))
        names = list(df.iloc[:, 0].astype(str))[a.index::a.nindex]
    os.makedirs(os.path.join(a.root, "cantonal"), exist_ok=True)
    for n in names:
        t0 = time.time(); st = fetch_municipality(n, a.root)
        print(f"[ag] {n}: {st} ({round(time.time() - t0)} s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--municipality", default=None); ap.add_argument("--index", type=int, default=0); ap.add_argument("--nindex", type=int, default=1)
    ap.add_argument("--root", default=os.path.join(HERE, "out"))
    ap.add_argument("--list", default=None, help="file with one municipality per line (overrides the frames CSV)")
    ap.add_argument("--reverse", action="store_true", help="walk --list from the end (largest first when sorted ascending)")
    main(ap.parse_args())
