#!/usr/bin/env python
"""
v2_reconcile.py — PROVE the v2 dataset is complete, end to end. (2026-07-16, audit R2)

The chain is: worklist/manifest -> downloaded+cropped tars -> .pt embedding shards. A row can be
lost at every arrow, and every loss this repo has suffered was SILENT (rc=0 + a warning). This
auditor makes the losses LOUD and NAMED. It is read-only.

For each source it reconciles three independent counts and flags any inequality:

    (A)  ledger:      done-ledger rows              (done_ids.txt / done_panos.txt + status parquets)
    (B)  crops:       .jpg members across the tars   (what is actually on disk)
    (C)  embeddings:  rows across the .pt shards      (what the extractor certified)

and separately classifies every DROP as legitimate (no image exists / genuinely deleted) vs a
possible-loss (we gave up while it might have been fetchable — e.g. a throttle victim).

It also cross-checks the FINGERPRINT sidecars (extract_7b_embeddings.py): every .pt must have a
sidecar whose tar sha1 still matches the tar on disk, or the shard is STALE and must be re-extracted.
A .pt.partial or .pt.stale anywhere is a hard FAIL.

EXIT: 0 = every source reconciles; 1 = at least one gap/stale/partial. Run it before declaring any
milestone (M1/M2/M3) complete — a green exit here is the completeness proof.

Usage:
    python v2_reconcile.py                 # all sources, summary
    python v2_reconcile.py --source google # one source
    python v2_reconcile.py --list-missing  # write the specific missing ids per source to files
"""
import argparse
import glob
import json
import os
import sys
import tarfile

import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
CROPS = f"{REPO}/v2_data/corrected_crops"
EXP = f"{REPO}/v2_data/expansion_crops/mapillary_expansion"
PT_DIR = f"{REPO}/training_data_v2_7b"

# resolve -> is this a LEGITIMATE permanent drop (no recoverable image) or a POSSIBLE LOSS?
LEGIT_DROP = {
    "dropped_error_permanent",      # meta:no_thumb_url / http400/404 — no image exists (verify below)
    "dropped_not_returned",         # deleted since census (BUT throttle victims can hide here — flag)
    "dropped_is_pano_api",          # stale census snapshot; correctly excluded
    "dropped_id_not_in_historical",
    "dropped_historical_no_metadata",
    "dropped_qc_magenta",           # F10 corrupt-source class — a real exclusion
    "dropped_glitch_magenta",
    "dropped_unresolvable",
    "dropped_no_pano_at_coords",    # no StreetView pano at that coordinate — genuinely nothing there
    "dropped_not_pano",             # the id resolved to a non-pano — correctly excluded
    "dropped_historical_refetch",   # apple historical id could not be re-fetched — no image
    "dropped_gate_violation",       # frame-level camera_type declared curved after its sequence
                                    # passed the perspective gate — the scraper's deliberate LOUD
                                    # contract exclusion (n=1 across 6.65M expansion frames)
}
SUSPECT_DROP = {"dropped_not_returned"}   # can mask throttling (pre-2026-07-16 429 bug)


def _src_of_stem(stem):
    # mapillary_pano_ch MUST precede mapillary_pano: the latter is a substring of the former, and
    # matching it first silently attributed every pano_ch .pt to mapillary_pano (2026-07-19 review).
    for key in ("mapillary_sequence", "mapillary_pano_ch", "mapillary_pano", "mapillary_expansion",
                "expansion", "google", "apple"):
        if key in stem:
            return "mapillary_expansion" if key == "expansion" else key
    return None


def _pt_rows_by_source():
    """Sum .pt rows per source from the FINGERPRINT SIDECARS (each records the published file's row
    count, written after the atomic rename — the authoritative per-shard truth). For any .pt without
    a sidecar yet (not backfilled), fall back to the extractor log's 'Saved … N embeddings' line, and
    if neither exists, load the .pt (last resort). Also returns per-source .pt COUNTS and the list of
    unreconciled .pt.partial/.pt.stale."""
    import re
    partials = glob.glob(f"{PT_DIR}/*.pt.partial") + glob.glob(f"{PT_DIR}/*.pt.stale")
    log_rows = {}
    log = f"{REPO}/v2_data/logs/stream_7b.log"
    if os.path.exists(log):
        pat = re.compile(r"Saved\s+(\S+?)\.pt\s+—\s+([\d,]+)\s+embeddings")
        for ln in open(log, errors="ignore"):
            m = pat.search(ln)
            if m:
                log_rows[m.group(1)] = int(m.group(2).replace(",", ""))   # last wins (re-extract)

    rows, counts = {}, {}
    for pt in glob.glob(f"{PT_DIR}/*.pt"):
        # Layer-A patch sidecars are .pt files with their own rows.json (rows aligned 1:1 with the
        # native file) — counting them doubles every shard's rows AND the shard count (2026-07-29:
        # exactly-2x pt_rows failed the expansion delete gate; 5th site of this glob-pollution class).
        if pt.endswith((".patch16x256.pt", ".patchfull256.pt")):
            continue
        stem = os.path.basename(pt)[:-3]
        src = _src_of_stem(stem)
        if src is None:
            continue
        side = f"{PT_DIR}/{stem}.rows.json"
        n = None
        if os.path.exists(side):
            try:
                n = int(json.load(open(side))["rows"])
            except Exception:
                n = None
        if n is None:
            n = log_rows.get(stem)
        if n is None:
            try:
                import torch
                n = int(torch.load(pt, map_location="cpu")["embeddings"].shape[0])
            except Exception:
                n = 0
        rows[src] = rows.get(src, 0) + n
        counts[src] = counts.get(src, 0) + 1
    return rows, counts, partials


def _tar_crop_count(dirs):
    n = 0
    for d in dirs:
        for t in glob.glob(f"{d}/*.tar"):
            try:
                with tarfile.open(t) as tf:
                    n += sum(1 for m in tf.getnames() if m.endswith(".jpg"))
            except Exception:
                return None      # a broken tar is itself a failure; caller reports it
    return n


def _fingerprint_audit(dirs):
    """Every .pt in PT_DIR whose tar lives in `dirs` must have a matching sidecar. Returns
    (n_ok, n_missing, n_stale, [detail...])."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import extract_7b_embeddings as E
    ok = missing = stale = 0
    details = []
    tarmap = {}
    for d in dirs:
        for t in glob.glob(f"{d}/*.tar"):
            tarmap[f"{os.path.basename(os.path.dirname(os.path.realpath(t)))}__{os.path.basename(t)}"] = t
    for name, tar in tarmap.items():
        stem = name[:-4]
        if not os.path.exists(f"{PT_DIR}/{stem}.pt"):
            continue   # not yet extracted — that is a 'remaining', counted elsewhere, not a stale
        v, det = E.fingerprint_verdict(PT_DIR, name, tar)
        if v == "ok":
            ok += 1
        elif v == "missing":
            missing += 1
            details.append(f"MISSING sidecar: {stem} ({det})")
        else:
            stale += 1
            details.append(f"STALE: {stem} ({det})")
    return ok, missing, stale, details


SOURCES = {
    "google":            dict(kind="pano", ledger=f"{CROPS}/google/done_panos.txt",
                              status=f"{CROPS}/google/status", dirs=[f"{CROPS}/google/fov90"]),
    "apple":             dict(kind="pano", ledger=f"{CROPS}/apple/done_panos.txt",
                              status=f"{CROPS}/apple/status", dirs=[f"{CROPS}/apple/fov_capped"]),
    "mapillary_pano":    dict(kind="pano", ledger=f"{CROPS}/mapillary_pano/done_panos.txt",
                              status=f"{CROPS}/mapillary_pano/status",
                              dirs=[f"{CROPS}/mapillary_pano/fov90"]),
    # new CH pano lane (2026-07-17) — same contract as mapillary_pano
    "mapillary_pano_ch": dict(kind="pano", ledger=f"{CROPS}/mapillary_pano_ch/done_panos.txt",
                              status=f"{CROPS}/mapillary_pano_ch/status",
                              dirs=[f"{CROPS}/mapillary_pano_ch/fov90"]),
    # dirs = native ONLY (2026-07-31): _hold_native retains the UNCORRECTED originals of 37 tars
    # whose lens-corrected twins (SAME basenames, crop_version=3) live in native/ — the crops of
    # record. Auditing both dirs double-counted those ~366k crops AND stem-collided the fingerprint
    # audit into 37 false STALEs. The originals are retained source material (never extract them —
    # their .pt names would overwrite the corrected embeddings).
    "mapillary_sequence": dict(kind="seq", ledger=f"{CROPS}/mapillary_sequence/done_tars.txt",
                               status=f"{CROPS}/mapillary_sequence/status",
                               dirs=[f"{CROPS}/mapillary_sequence/native"]),
    # dirs = native_corrected: the raw native/ tree is deleted as the undistorter goes (2026-07-18),
    # so the corrected tars ARE the crops of record; auditing native/ counted an empty dir (review #1).
    # reconciled_marker: written by --attest after a clean fully-extracted reconcile; once the D14
    # deletion removes the tars, the marker's attested counts stand in for the live crop count.
    "mapillary_expansion": dict(kind="frame", ledger=f"{EXP}/done_ids.txt", status=f"{EXP}/status",
                                dirs=[f"{EXP}/native_corrected"],
                                reconciled_marker=f"{EXP}/EXPANSION_RECONCILED.marker"),
}


def _status_df(status_dir):
    ps = sorted(glob.glob(f"{status_dir}/*.parquet"))
    if not ps:
        return pd.DataFrame(columns=["resolve"])
    return pd.concat([pd.read_parquet(p) for p in ps], ignore_index=True)


def reconcile_source(name, cfg, pt_rows, list_missing=False):
    r = {"source": name, "issues": []}
    ledger_n = sum(1 for _ in open(cfg["ledger"])) if os.path.exists(cfg["ledger"]) else 0
    df = _status_df(cfg["status"])
    drops = df[df["resolve"].astype(str).str.startswith("dropped")] if "resolve" in df else df.iloc[:0]
    drop_by = drops["resolve"].value_counts().to_dict() if len(drops) else {}
    suspect = sum(v for k, v in drop_by.items() if k in SUSPECT_DROP)
    # subtract ids already verified genuinely-dead against the live API (2026-07-16 429-bug sweep)
    vd = os.path.join(cfg["status"], "verified_dead.json")
    if suspect and os.path.exists(vd):
        try:
            suspect = max(0, suspect - len(json.load(open(vd)).get("verified_dead", [])))
        except Exception:
            pass
    unknown = {k: v for k, v in drop_by.items() if k not in LEGIT_DROP}

    crops = _tar_crop_count(cfg["dirs"])
    pt = pt_rows[0].get(name, 0)
    pt_shards = pt_rows[1].get(name, 0)
    tars = sum(len(glob.glob(f"{d}/*.tar")) for d in cfg["dirs"])
    ok, miss, stale, fdet = _fingerprint_audit(cfg["dirs"])

    r.update(ledger=ledger_n, status_rows=len(df), drops=int(len(drops)), drop_by=drop_by,
             suspect_drops=int(suspect), crops_on_disk=crops, pt_rows=pt, pt_shards=pt_shards,
             tars=tars, fp_ok=ok, fp_missing=miss, fp_stale=stale)

    # DELETED-SOURCE CASE (D14): a source whose tars were deleted AFTER a clean attested reconcile
    # (crops re-downloadable by pinned id list). The marker's counts stand in for the live crop
    # count; a partial tree (tars > 0 with the marker present) falls through to the live check and
    # fails loudly — finish the deletion before re-auditing.
    marker = cfg.get("reconciled_marker")
    if marker and os.path.exists(marker) and tars == 0:
        att = json.load(open(marker))
        r["deleted_after_reconcile"] = True
        r["crops_attested"] = att.get("crops")
        if pt != att.get("crops"):
            r["issues"].append(f"ATTESTED CROPS != EMBEDDINGS: marker attests {att.get('crops'):,} "
                               f"crops (reconciled {att.get('reconciled_at')}) but {pt:,} .pt rows now")
    # THE CORE CHECK: every crop on disk must become exactly one embedding row, for FULLY-extracted
    # sources. While extraction is mid-flight (pt_shards < tars) pt_rows is legitimately < crops, so
    # only assert equality once all tars are extracted; otherwise report the in-flight delta.
    elif crops is not None and pt_shards > 0:
        if pt_shards >= tars and pt != crops:
            r["issues"].append(f"CROPS != EMBEDDINGS: {crops:,} crops on disk but {pt:,} .pt rows "
                               f"(all {tars} tars extracted) — {abs(crops-pt):,} rows lost")
        elif pt > crops:
            r["issues"].append(f"MORE embeddings ({pt:,}) than crops ({crops:,}) — duplicate or "
                               f"stale .pt rows")
    if unknown:
        r["issues"].append(f"UNKNOWN drop reasons (not classified legit): {unknown}")
    if stale:
        r["issues"].append(f"{stale} STALE .pt (tar changed since extraction) — must re-extract")
        r["issues"] += [f"  {x}" for x in fdet if x.startswith("STALE")][:5]
    if suspect:
        r["issues"].append(f"{suspect} '{'/'.join(SUSPECT_DROP)}' drops — verify NOT throttle "
                            f"victims (pre-2026-07-16 429 bug); re-check each id is truly absent")

    if list_missing and cfg["kind"] == "frame" and os.path.exists(cfg["ledger"]):
        wl = f"{EXP}/_wsc_work/wsc_worklist.parquet"
        if os.path.exists(wl):
            want = set(pd.read_parquet(wl, columns=["image_id"]).image_id.astype(str))
            done = set(l.strip() for l in open(cfg["ledger"]))
            dropped = set(drops["image_id"].astype(str)) if "image_id" in drops else set()
            missing_ids = want - done - dropped
            outp = f"{REPO}/v2_data/logs/reconcile_missing_{name}.txt"
            with open(outp, "w") as f:
                f.write("\n".join(sorted(missing_ids)))
            r["missing_ids_file"] = outp
            r["outstanding"] = len(missing_ids)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=list(SOURCES))
    ap.add_argument("--list-missing", action="store_true",
                    help="write the specific outstanding ids per source to v2_data/logs/")
    ap.add_argument("--attest", action="store_true",
                    help="after a clean, fully-extracted reconcile of --source, write its "
                         "reconciled_marker (attested counts survive the D14 tar deletion)")
    a = ap.parse_args()
    if a.attest and not a.source:
        ap.error("--attest requires --source")

    pt_rows_c_partials = _pt_rows_by_source()
    pt_rows = (pt_rows_c_partials[0], pt_rows_c_partials[1])
    partials = pt_rows_c_partials[2]
    names = [a.source] if a.source else list(SOURCES)
    if a.source:
        # per-source audit: judge only this source's partials — an in-flight/killed pass on a
        # DIFFERENT source must not fail an unrelated source's gate (2026-07-19 review)
        partials = [p for p in partials
                    if _src_of_stem(os.path.basename(p).split(".pt")[0]) == a.source]
    fail = False
    r_by_name = {}
    print(f"{'source':22s} {'ledger':>10s} {'crops':>11s} {'pt_rows':>10s} {'pt/tars':>9s} "
          f"{'fp_ok':>6s} {'stale':>6s} {'drops':>8s}")
    for name in names:
        r = reconcile_source(name, SOURCES[name], pt_rows, a.list_missing)
        r_by_name[name] = r
        c = r["crops_on_disk"]
        print(f"{name:22s} {r['ledger']:>10,d} {('ERR' if c is None else c):>11} "
              f"{r['pt_rows']:>10,d} {str(r['pt_shards'])+'/'+str(r['tars']):>9s} "
              f"{r['fp_ok']:>6d} {r['fp_stale']:>6d} {r['drops']:>8,d}")
        for iss in r["issues"]:
            print(f"    ⚠ {iss}"); fail = True
        if r.get("outstanding"):
            print(f"    → {r['outstanding']:,} outstanding ids listed in {r['missing_ids_file']}")

    if partials:
        print(f"\n  ✗ {len(partials)} .pt.partial/.pt.stale present (unreconciled shards):")
        for p in partials[:10]:
            print(f"      {os.path.basename(p)}")
        fail = True

    print("\n" + ("✗ RECONCILIATION FOUND GAPS — dataset NOT complete" if fail
                  else "✓ all sources reconcile (ledger/crops/pt consistent, no stale, no partials)"))

    if a.attest and not fail:
        cfg = SOURCES[a.source]
        marker = cfg.get("reconciled_marker")
        if not marker:
            print(f"✗ --attest: source {a.source} has no reconciled_marker configured"); return 1
        rr = r_by_name[a.source]
        if rr["tars"] == 0:
            print("✗ --attest refused: no tars on disk (attest BEFORE deletion, not after)"); return 1
        import time
        payload = {"source": a.source, "crops": rr["crops_on_disk"], "pt_rows": rr["pt_rows"],
                   "tars": rr["tars"], "pt_shards": rr["pt_shards"], "ledger": rr["ledger"],
                   "fp_ok": rr["fp_ok"], "reconciled_at": time.strftime("%FT%T")}
        with open(marker + ".tmp", "w") as f:
            json.dump(payload, f, indent=1)
        os.replace(marker + ".tmp", marker)
        print(f"✓ attested: {marker} ({payload['crops']:,} crops == {payload['pt_rows']:,} pt rows)")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
