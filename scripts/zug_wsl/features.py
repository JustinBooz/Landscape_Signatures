#!/usr/bin/env python3
"""Rolling frozen-feature production over every eligible downloaded Zug capture.

Both frozen encoders run through the unchanged adapters: the national CPU
encoder (2,112 coordinates, `scripts/landscape_index/unseen.py`) and the released
native DINOv3-7B GPU worker (4,096 coordinates). The registry is append-only,
every view is encoded once, development-cohort views are reused byte-for-byte,
and every receipt binds code, snapshot bytes, runtime and the GPU card.

Label-blind: no WSL file or membership column is read anywhere in this module.
The collector remains the sole writer of acquisition.sqlite; this module reads
the atomic parquet exports and the database in read-only mode.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

import new_images as N
from new_images import ROOT, WORK, MODEL, PRODUCER, sha, digest, write, optional_text
import new_images_native7b as NB

BULK = Path("/media/jubooz/Data_2/zug_wsl_20261102")
STORE = WORK / "features"
PROVIDERS = ("mapillary", "apple", "google", "flickr")
EXPECTED_PARTS = {"apple": {"face0", "face1", "face2", "face3"}, "flickr": {"original"}}
VIEW_COLUMNS = ["view_key", "capture_key", "provider", "provider_id", "view", "input_path", "input_sha256",
                "e", "n", "captured_at", "sequence_id", "is_pano", "source_family", "ground_level_unverified",
                "framing", "fov_deg", "reused_from", "national_dir", "native_dir", "snapshot_id", "added_utc"]
REFUSAL_COLUMNS = ["capture_key", "provider", "provider_id", "reason", "snapshot_id", "added_utc"]


def now():
    return datetime.now(timezone.utc).isoformat()


def shard_of(view_key, shards):
    return int(hashlib.sha256(str(view_key).encode()).hexdigest()[:8], 16) % int(shards)


def read_snapshot(work):
    """Bind the exact atomic export bytes; the collector may keep writing."""
    candidate_bytes = (work / "candidates.parquet").read_bytes()
    asset_bytes = (work / "assets.parquet").read_bytes()
    candidates = pd.read_parquet(io.BytesIO(candidate_bytes))
    assets = pd.read_parquet(io.BytesIO(asset_bytes))
    for frame in (candidates, assets):
        frame["provider"] = frame.provider.astype(str)
        frame["provider_id"] = frame.provider_id.astype(str)
    shas = dict(candidates_sha256=hashlib.sha256(candidate_bytes).hexdigest(),
                assets_sha256=hashlib.sha256(asset_bytes).hexdigest())
    shas["snapshot_id"] = digest(shas)[:16]
    return candidates, assets, shas


def expected_parts(row):
    if row.provider in EXPECTED_PARTS:
        return EXPECTED_PARTS[row.provider]
    if row.provider == "mapillary":
        return {"native_2048"} if not bool(row.is_pano) else None   # panorama: exactly one part of any name
    if row.provider == "google":
        return None
    raise ValueError(row.provider)


def eligible(candidates, assets, held_lookup):
    """Downloaded, unheld, supported-provider captures whose assets are complete and absent nationally.

    Returns (eligible frame, refusals frame). Held or undownloaded rows are not
    refusals; they are simply not candidates for features.
    """
    good = candidates[(candidates.status == "downloaded") & (candidates.held == 0)
                      & candidates.provider.isin(PROVIDERS)].copy()
    parts = assets.groupby(["provider", "provider_id"]).part.agg(lambda s: set(map(str, s)))
    keep, refusals = [], []
    for row in good.itertuples():
        key = (row.provider, row.provider_id)
        have = parts.get(key, set())
        need = expected_parts(row)
        complete = (have == need) if need is not None else (len(have) == 1)
        if not complete:
            refusals.append(dict(capture_key=f"{row.provider}:{row.provider_id}", provider=row.provider,
                                 provider_id=row.provider_id, reason="incomplete_asset_parts"))
            continue
        if held_lookup(row.provider, row.provider_id):
            refusals.append(dict(capture_key=f"{row.provider}:{row.provider_id}", provider=row.provider,
                                 provider_id=row.provider_id, reason="national_identity_catalogue"))
            continue
        keep.append(row.Index)
    return good.loc[keep].copy(), pd.DataFrame(refusals, columns=["capture_key", "provider", "provider_id", "reason"])


def held_lookup_factory(work, candidates):
    """Exact national identity catalogue check, including Apple base ids (as in new_images.prepare)."""
    import pyarrow.parquet as pq
    held_path = work / "held_national_provider_ids.parquet"
    receipt = json.loads(held_path.with_suffix(".json").read_text())
    if sha(held_path) != receipt["sha256"]:
        raise ValueError("National identity catalogue changed")
    ids = candidates.provider_id.astype(str).tolist()
    ids += candidates.loc[candidates.provider == "apple", "provider_id"].str.split("_").str[0].tolist()
    held = pq.read_table(held_path, filters=[("provider_id", "in", sorted(set(ids)))]).to_pandas()
    keys = set(zip(held.provider.astype(str), held.provider_id.astype(str)))

    def lookup(provider, provider_id):
        provider_id = str(provider_id)
        if (provider, provider_id) in keys:
            return True
        return provider == "apple" and (provider, provider_id.split("_")[0]) in keys
    return lookup, receipt["sha256"]


def fetch_metadata(database, captures, batch=400, attempts=6, wait=10.0):
    """Source-native metadata for the selected captures, read in batches from the live ledger.

    The collector commits continuously; a read-only reader can meet a locked database. Use a long
    busy timeout and bounded retries instead of failing the whole registry extension.
    """
    out = {}
    keys = [(str(p), str(i)) for p, i in zip(captures.provider, captures.provider_id)]
    for start in range(0, len(keys), batch):
        chunk = keys[start:start + batch]
        for attempt in range(attempts):
            try:
                db = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=60)
                try:
                    placeholders = ",".join("(?,?)" for _ in chunk)
                    rows = db.execute(f"select provider, provider_id, metadata from candidates where (provider, provider_id) in (values {placeholders})",
                                      [v for pair in chunk for v in pair]).fetchall()
                finally:
                    db.close()
                for provider, provider_id, metadata in rows:
                    out[f"{provider}:{provider_id}"] = json.loads(metadata) if metadata else {}
                break
            except sqlite3.OperationalError as ex:
                if "locked" not in str(ex) or attempt == attempts - 1:
                    raise
                time.sleep(wait)
    return out


def flickr_view(row, assets):
    """One view of the original photograph; bytes unchanged; ground-level suitability not verified."""
    a = assets.get("original")
    if a is None:
        raise ValueError("Flickr original asset absent")
    from PIL import Image
    with Image.open(a["path"]) as im:
        im.verify()
    return [dict(view="native", input_path=a["path"], input_sha256=a["sha256"],
                 framing="original photograph; encoder's bound centre-crop operator", fov_deg=None,
                 source_assets=[a])]


def make_views(row, assets, metadata, crops_dir, module):
    if row.provider == "flickr":
        return flickr_view(row, assets)
    if row.provider == "mapillary":
        exact = metadata.get("exact_image_metadata", {})
        if exact.get("camera_type") == "spherical" and not bool(row.is_pano):
            raise ValueError("Exact spherical camera conflicts with native-image candidate flag")
    return N.prepared_views(row, assets, metadata, crops_dir, module)


def registry(store):
    path = store / "views.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=VIEW_COLUMNS)


def refusals(store):
    path = store / "refusals.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=REFUSAL_COLUMNS)


def append_rows(path, old, new, columns):
    """Append-only write: previous rows keep their order and bytes."""
    new = pd.DataFrame(new, columns=columns)
    for column in columns:
        if column not in new.columns:
            new[column] = None
    if path.exists():
        disk = pd.read_parquet(path)
        if len(disk) != len(old) or not disk[columns].astype(str).reset_index(drop=True).equals(old[columns].astype(str).reset_index(drop=True)):
            raise ValueError("Append-only registry: existing rows on disk differ from the rows being extended")
    combined = pd.concat([old[columns], new[columns]], ignore_index=True) if len(old) else new[columns]
    tmp = path.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp, index=False)
    check = pd.read_parquet(tmp)
    if len(old) and not check.iloc[:len(old)][columns].astype(str).equals(old[columns].astype(str).reset_index(drop=True)):
        tmp.unlink()
        raise ValueError("Append-only registry would have changed existing rows")
    tmp.replace(path)
    return combined


def development_cohorts(work):
    for path in sorted((work / "new_images").glob("development*/PREPARED.json")):
        doc = json.loads(path.read_text())
        if doc.get("complete"):
            yield path.parent, doc


def view_record(row, view, snapshot_id, reused_from=None, national_dir=None, native_dir=None):
    view_key = view.get("view_key") or digest([row.provider, str(row.provider_id), view["view"]])
    return dict(view_key=view_key, capture_key=f"{row.provider}:{row.provider_id}", provider=row.provider,
                provider_id=str(row.provider_id), view=view["view"], input_path=str(view["input_path"]),
                input_sha256=view["input_sha256"], e=float(row.e), n=float(row.n),
                captured_at=optional_text(getattr(row, "captured_at", None)),
                sequence_id=optional_text(getattr(row, "sequence_id", None)), is_pano=int(bool(getattr(row, "is_pano", 0))),
                source_family="flickr_ugc" if row.provider == "flickr" else row.provider,
                ground_level_unverified=bool(row.provider == "flickr"), framing=view.get("framing"),
                fov_deg=view.get("fov_deg"), reused_from=reused_from,
                national_dir=str(national_dir or STORE / "national" / view_key),
                native_dir=str(native_dir or STORE / "native7b" / view_key),
                snapshot_id=snapshot_id, added_utc=now())


def prepare(args):
    store = args.store
    store.mkdir(parents=True, exist_ok=True)
    with (store / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidates, assets, shas = read_snapshot(args.work)
        old = registry(store)
        old_refusals = refusals(store)
        known = set(old.capture_key) if len(old) else set()
        refused_before = set(old_refusals.capture_key) if len(old_refusals) and not args.retry_refused else set()
        rows, new_refusals = [], []
        # 1. Development cohorts: reuse their views, crops and receipts byte-for-byte.
        reused = 0
        for cohort, doc in development_cohorts(args.work):
            for view in doc["views"]:
                key = view["capture_key"]
                if key in known:
                    continue
                provider, provider_id = key.split(":", 1)
                row = pd.Series(dict(provider=provider, provider_id=provider_id, e=view["e"], n=view["n"],
                                     captured_at=view.get("captured_at"), sequence_id=view.get("sequence_id"),
                                     is_pano=int(view["view"] != "native")))
                rows.append(view_record(row, view, shas["snapshot_id"], reused_from=cohort.name,
                                        national_dir=cohort / "national" / view["view_key"],
                                        native_dir=cohort / "native7b" / view["view_key"]))
                reused += 1
            known.update(v["capture_key"] for v in doc["views"])
        # 2. New eligible captures from the snapshot.
        lookup, held_sha = held_lookup_factory(args.work, candidates)
        good, refused = eligible(candidates, assets, lookup)
        good = good[~good.apply(lambda r: f"{r.provider}:{r.provider_id}" in known
                                or f"{r.provider}:{r.provider_id}" in refused_before, axis=1)] if len(good) else good
        for r in refused.itertuples():
            if r.capture_key not in known and r.capture_key not in refused_before:
                new_refusals.append(dict(capture_key=r.capture_key, provider=r.provider, provider_id=r.provider_id,
                                         reason=r.reason, snapshot_id=shas["snapshot_id"], added_utc=now()))
        if args.limit:
            good = good.head(args.limit)
        metadata_by_key = fetch_metadata(args.work / "acquisition.sqlite", good) if len(good) else {}
        module = N.producer() if len(good) and (good.is_pano.astype(int) > 0).any() else None
        prepared = 0
        for row in good.itertuples():
            key = f"{row.provider}:{row.provider_id}"
            try:
                source_assets = assets[(assets.provider == row.provider) & (assets.provider_id == row.provider_id)]
                checked = N.checked_assets(source_assets, args.bulk)
                metadata = metadata_by_key.get(key, {})
                folder = store / "crops" / digest([row.provider, str(row.provider_id)])[:24]
                views = make_views(row, checked, metadata, folder, module)
                rows.extend(view_record(row, v, shas["snapshot_id"]) for v in views)
                prepared += 1
            except (ValueError, OSError) as ex:
                new_refusals.append(dict(capture_key=key, provider=row.provider, provider_id=str(row.provider_id),
                                         reason=str(ex)[:300], snapshot_id=shas["snapshot_id"], added_utc=now()))
            if (prepared + len(new_refusals)) % 200 == 0:
                print(json.dumps(dict(prepared=prepared, refused=len(new_refusals))), flush=True)
        if rows:
            append_rows(store / "views.parquet", old, rows, VIEW_COLUMNS)
        if new_refusals:
            append_rows(store / "refusals.parquet", old_refusals, new_refusals, REFUSAL_COLUMNS)
        receipt = dict(complete=True, restricted=True, schema="zug-features-prepare-v1", created_utc=now(),
                       snapshot=shas, national_identity_catalogue_sha256=held_sha,
                       code_sha256=dict(features=sha(__file__), new_images=sha(N.__file__), projection=sha(PRODUCER)),
                       runtime={p: importlib.metadata.version(p) for p in ("Pillow", "numpy", "equilib", "pillow-heif")},
                       counts=dict(candidates=int(len(candidates)), downloaded_unheld=int(((candidates.status == "downloaded") & (candidates.held == 0)).sum()),
                                   eligible_new=int(len(good)), prepared_captures=prepared, reused_development_views=reused,
                                   new_views=len(rows) - reused, refused_new=len(new_refusals),
                                   registry_views=int(len(old) + len(rows)), registry_captures=int(len(set(old.capture_key) | {r["capture_key"] for r in rows}) if len(old) else len({r["capture_key"] for r in rows}))),
                       refusal_reasons=pd.Series([r["reason"] for r in new_refusals]).value_counts().to_dict() if new_refusals else {},
                       limitations=["Eligibility is identity-based; cross-provider near duplicates and campaigns are characterized separately.",
                                    "Flickr views are original photographs with unverified ground-level suitability.",
                                    "Projection calls reuse the corpus implementation; cross-runtime pixel parity is not assumed."])
        write(store / f"prepare_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", receipt)
        return receipt


def primary_jpeg_frame(blob):
    """Byte-for-byte primary JPEG frame of a multi-frame MPO; verified against PIL's frame-0 decode."""
    from PIL import Image
    import io
    with Image.open(io.BytesIO(blob)) as im:
        if im.format != "MPO":
            raise ValueError("Not an MPO container")
        offsets = getattr(im, "_MpoImageFile__mpoffsets", None)
        im.seek(0)
        reference = np.asarray(im.convert("RGB"))
    end = None
    if offsets and len(offsets) > 1 and 0 < offsets[1] <= len(blob):
        end = int(offsets[1])
    if end is None:
        # Walk JPEG segments to the EOI of the first frame (handles EXIF thumbnails and progressive scans).
        i = 2
        while i < len(blob) - 1:
            if blob[i] != 0xFF:
                raise ValueError("Malformed JPEG segment stream")
            marker = blob[i + 1]
            if marker in (0xD8,) or 0xD0 <= marker <= 0xD7 or marker == 0x01:
                i += 2
                continue
            if marker == 0xD9:
                end = i + 2
                break
            length = int.from_bytes(blob[i + 2:i + 4], "big")
            i += 2 + length
            if marker == 0xDA:          # scan data until the next real marker
                while i < len(blob) - 1:
                    if blob[i] == 0xFF and blob[i + 1] not in (0x00,) and not (0xD0 <= blob[i + 1] <= 0xD7):
                        break
                    i += 1
        if end is None:
            raise ValueError("First JPEG frame end not found")
    frame = blob[:end]
    # Drop the APP2 "MPF" index segment(s) from the header: PIL promotes any JPEG carrying one to MPO.
    # APP segments do not affect decoding; the entropy-coded pixels are untouched.
    out = bytearray(frame[:2])
    i = 2
    while i < len(frame) - 1 and frame[i] == 0xFF:
        marker = frame[i + 1]
        if marker == 0xDA:
            break
        if 0xD0 <= marker <= 0xD8 or marker == 0x01:
            out += frame[i:i + 2]
            i += 2
            continue
        length = int.from_bytes(frame[i + 2:i + 4], "big")
        segment = frame[i:i + 2 + length]
        if not (marker == 0xE2 and segment[4:8] == b"MPF\x00"):
            out += segment
        i += 2 + length
    out += frame[i:]
    frame = bytes(out)
    with Image.open(io.BytesIO(frame)) as check:
        if check.format != "JPEG" or getattr(check, "n_frames", 1) != 1:
            raise ValueError(f"Extracted frame is not a single JPEG ({check.format}, {getattr(check, 'n_frames', 1)} frames)")
        if not np.array_equal(np.asarray(check.convert("RGB")), reference):
            raise ValueError("Extracted frame pixels differ from the MPO primary frame")
    return frame


def reduced_jpeg(blob, limit=40_000_000):
    """Integer box reduction of an original above the encoder's pixel bound; shortest side stays >= 518."""
    from PIL import Image
    import io, math
    with Image.open(io.BytesIO(blob)) as im:
        w, h = im.size
        factor = max(2, math.ceil(math.sqrt(w * h / limit)))
        if min(w, h) // factor < 518:
            raise ValueError("Reduction would drop the shortest side below 518 px")
        reduced = im.convert("RGB").reduce(factor)
        out = io.BytesIO()
        reduced.save(out, format="JPEG", quality=95)
    return out.getvalue(), factor, (w, h)


def derive(args):
    """Explicit format normalization for views the national encoder refused; originals untouched.

    MPO (multi-frame) originals: the primary JPEG frame is extracted byte-for-byte.
    Originals above the 40-megapixel bound: integer box reduction, JPEG quality 95.
    Each derived input is a new registry view (`derived_*`) whose framing text records
    the derivation and the original's sha256; the refused row is superseded in the ledger.
    """
    store = args.store
    views = registry(store)
    derived_captures = set(views[views.view.astype(str).str.startswith("derived_")].capture_key) if len(views) else set()
    rows, skipped = [], []
    for row in views.itertuples():
        log = Path(row.national_dir) / "failure.log"
        if not log.exists() or row.capture_key in derived_captures or str(row.view).startswith("derived_"):
            continue
        reason = log.read_text()
        blob = Path(row.input_path).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row.input_sha256:
            raise ValueError(f"Original bytes changed: {row.capture_key}")
        try:
            if "single JPEG" in reason:
                data = primary_jpeg_frame(blob)
                name = "derived_primary_frame"
                framing = f"first (primary) JPEG frame extracted byte-for-byte from a multi-frame MPO original (sha256 {row.input_sha256}); no re-encoding; encoder's bound centre-crop operator"
            elif "megapixel" in reason:
                data, factor, size = reduced_jpeg(blob)
                name = f"derived_reduced_x{factor}"
                framing = f"integer box reduction x{factor} of a {size[0]}x{size[1]} original above the encoder's 40-megapixel bound (sha256 {row.input_sha256}); JPEG quality 95; not pixel-identical to the encoder's single-resize path"
            else:
                skipped.append(dict(capture_key=row.capture_key, reason=reason.strip()[:200]))
                continue
        except ValueError as ex:
            skipped.append(dict(capture_key=row.capture_key, reason=f"derivation failed: {ex}"))
            continue
        folder = store / "derived" / digest([row.provider, str(row.provider_id)])[:24]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.jpg"
        if path.exists() and path.read_bytes() != data:
            raise ValueError("Existing derived input differs")
        if not path.exists():
            path.write_bytes(data)
        view = dict(view=name, input_path=str(path), input_sha256=sha(path), framing=framing, fov_deg=None)
        source = pd.Series(dict(provider=row.provider, provider_id=row.provider_id, e=row.e, n=row.n, captured_at=row.captured_at,
                                sequence_id=row.sequence_id, is_pano=row.is_pano))
        record = view_record(source, view, f"derived:{row.snapshot_id}")
        record["source_family"] = row.source_family
        record["ground_level_unverified"] = bool(row.ground_level_unverified)
        rows.append(record)
        derived_captures.add(row.capture_key)
    if rows:
        append_rows(store / "views.parquet", views, rows, VIEW_COLUMNS)
    receipt = dict(complete=True, derived=len(rows), skipped=skipped, created_utc=now(), code_sha256=sha(__file__),
                   derived_views=[dict(capture_key=r["capture_key"], view=r["view"], input_sha256=r["input_sha256"]) for r in rows])
    write(store / f"derive_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", receipt)
    return receipt


def national_receipt_valid(row):
    folder = Path(row.national_dir)
    done = folder / "result.json"
    if not done.exists():
        return None
    try:
        doc = json.loads(done.read_text())
    except (OSError, ValueError):
        return None
    if doc.get("input_sha256") != row.input_sha256 or doc.get("model") != MODEL:
        return None
    return doc


def national(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "scripts/landscape_index"))
    import unseen
    if unseen.MODEL != MODEL:
        raise ValueError("Frozen national model changed")
    views = registry(args.store)
    shard, shards = map(int, args.shard.split("/"))
    (args.store / "national").mkdir(parents=True, exist_ok=True)
    todo = views[[shard_of(k, shards) == shard for k in views.view_key]]
    done = skipped = failed = 0
    started_all = time.monotonic()
    for row in todo.itertuples():
        if national_receipt_valid(row) is not None:
            skipped += 1
            continue
        if sha(row.input_path) != row.input_sha256:
            raise ValueError(f"Prepared image changed: {row.view_key}")
        started = time.monotonic()
        try:
            result = unseen.encode(row.input_path, Path(row.national_dir))
        except Exception as ex:   # record, continue; the receipt is absent so the view stays pending
            failed += 1
            (Path(row.national_dir)).mkdir(parents=True, exist_ok=True)
            (Path(row.national_dir) / "failure.log").write_text(f"{now()} {type(ex).__name__}: {ex}\n")
            print(json.dumps(dict(view=row.view_key, status="failed", error=str(ex)[:200])), flush=True)
            continue
        if result["input_sha256"] != row.input_sha256:
            raise ValueError("National encoder scored different bytes")
        done += 1
        print(json.dumps(dict(view=row.view_key, status=result["status"], n_usable=int(result["n_usable"]),
                              seconds=round(time.monotonic() - started, 2), done=done, skipped=skipped)), flush=True)
        if args.limit and done >= args.limit:
            break
    receipt = dict(shard=args.shard, assigned=int(len(todo)), encoded=done, skipped_valid=skipped, failed=failed,
                   seconds=time.monotonic() - started_all, model=MODEL, compatibility=unseen.COMPATIBILITY["status"],
                   code_sha256=sha(__file__), created_utc=now())
    write(args.store / "national" / f"shard_{shard}of{shards}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", receipt)
    return receipt


def native_binding(args):
    sys.path.insert(0, str(NB.SOURCE))
    import gpu_admission
    return dict(adapter_sha256=sha(__file__), role="rolling_feature_store",
                source_sha256={name: sha(NB.SOURCE / name) for name in ("native7b_worker.py", "native7b_query.py", "gpu_admission.py")},
                weights_identity=NB.weight_identity(), card=args.card, card_uuid=gpu_admission.CARDS[args.card]["uuid"],
                threads=args.threads, python=sys.executable, contract=NB.CONTRACT,
                runtime={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "Pillow", "numpy")})


def native_receipt_valid(row, binding):
    receipt = Path(row.native_dir) / "native7b.json"
    if not receipt.exists():
        return None
    try:
        doc = json.loads(receipt.read_text())
        NB.validate(doc, dict(input_sha256=row.input_sha256), binding)
    except (OSError, ValueError):
        return None
    return doc


def native(args):
    binding = native_binding(args)
    folder = args.store / "native7b"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_file = folder / "BINDING.json"
        if contract_file.exists():
            old = json.loads(contract_file.read_text())
            if {k: v for k, v in old.items() if k != "adapter_sha256"} != {k: v for k, v in binding.items() if k != "adapter_sha256"}:
                raise ValueError("Native batch binding changed (worker, weights, card or runtime); use a new store generation")
        else:
            write(contract_file, binding)
        views = registry(args.store)
        done = skipped = failed = 0
        started_all = time.monotonic()
        for row in views.itertuples():
            if any_native_receipt(row, binding) is not None:
                skipped += 1
                continue
            if sha(row.input_path) != row.input_sha256:
                raise ValueError(f"Prepared image bytes changed: {row.view_key}")
            job = Path(row.native_dir)
            job.mkdir(parents=True, exist_ok=True)
            target = job / "input.image"
            if target.exists() and sha(target) != row.input_sha256:
                raise ValueError("Native worker input differs from the registry")
            if not target.exists():
                target.write_bytes(Path(row.input_path).read_bytes())
            started = time.monotonic()
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                       MKL_NUM_THREADS=str(args.threads))
            with (job / "execution.log").open("a") as log:
                result = subprocess.run([sys.executable, str(NB.WORKER), "--dir", str(job), "--device", "cuda",
                                         "--card", args.card, "--threads", str(args.threads)], env=env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=900)
            if result.returncode or native_receipt_valid(row, binding) is None:
                failed += 1
                print(json.dumps(dict(view=row.view_key, status="failed", rc=result.returncode)), flush=True)
                if failed >= args.max_failures:
                    raise RuntimeError("Native worker failed repeatedly; inspect execution logs before continuing")
                continue
            done += 1
            print(json.dumps(dict(view=row.view_key, status="complete", seconds=round(time.monotonic() - started, 2),
                                  done=done, skipped=skipped)), flush=True)
            if args.limit and done >= args.limit:
                break
        if NB.weight_identity() != binding["weights_identity"]:
            raise ValueError("Native weights changed during the batch")
        receipt = dict(assigned=int(len(views)), encoded=done, skipped_valid=skipped, failed=failed,
                       seconds=time.monotonic() - started_all, binding=binding, created_utc=now())
        write(folder / f"batch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", receipt)
        return receipt


BATCH_SCHEMA = "zug-native7b-batched-v1"


def batched_receipt_valid(row, binding):
    """Receipt of the load-once batch path: same query code, weights, contract and card as the worker."""
    receipt = Path(row.native_dir) / "native7b.json"
    if not receipt.exists():
        return None
    try:
        doc = json.loads(receipt.read_text())
    except (OSError, ValueError):
        return None
    if (doc.get("schema") != BATCH_SCHEMA or doc.get("contract") != NB.CONTRACT or doc.get("dim") != 4096
            or doc.get("input_sha256") != row.input_sha256
            or doc.get("query_code_sha256") != binding["source_sha256"]["native7b_query.py"]
            or doc.get("weights_identity") != binding["weights_identity"]
            or (doc.get("admission") or {}).get("uuid") != binding["card_uuid"] or doc.get("device") != "cuda"):
        return None
    vector = np.asarray(doc.get("vector"), np.float32)
    if vector.shape != (4096,) or not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > 1e-4:
        return None
    if hashlib.sha256(vector.tobytes()).hexdigest() != doc.get("vector_sha256"):
        return None
    return doc


def any_native_receipt(row, binding):
    return native_receipt_valid(row, binding) or batched_receipt_valid(row, binding)


def native_batch(args):
    """Load the released 7B query model once under the card lock, encode every pending view.

    Same `native7b_query.load`/`encode` functions, weights, contract and admission
    as the released per-call worker; only the process lifetime differs. Receipts
    carry the batch schema so the ledger records which path produced each vector.
    Certify against the per-call worker before relying on it (mode certify-native).
    """
    binding = native_binding(args)
    folder = args.store / "native7b"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_file = folder / "BINDING.json"
        if contract_file.exists():
            old = json.loads(contract_file.read_text())
            if {k: v for k, v in old.items() if k != "adapter_sha256"} != {k: v for k, v in binding.items() if k != "adapter_sha256"}:
                raise ValueError("Native batch binding changed (worker, weights, card or runtime); use a new store generation")
        else:
            write(contract_file, binding)
        views = registry(args.store) if args.views is None else pd.read_parquet(args.views)
        pending = [row for row in views.itertuples() if any_native_receipt(row, binding) is None]
        receipt = dict(assigned=int(len(views)), pending=len(pending), encoded=0, failed=0, skipped_valid=int(len(views) - len(pending)),
                       schema=BATCH_SCHEMA, binding=binding, created_utc=now())
        if not pending:
            write(folder / f"batch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", receipt)
            return receipt
        os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(args.threads)
        sys.path.insert(0, str(NB.SOURCE))
        import gpu_admission as G
        import native7b_query as N7
        if sha(N7.__file__) != binding["source_sha256"]["native7b_query.py"]:
            raise ValueError("Loaded query module differs from the bound source")
        admission_lock, admission = G.admit(f"zug rolling feature store native7B batch ({len(pending)} views)", card=args.card)
        try:
            device_name = G.verify_torch_device(args.card)
            import torch
            model, load = N7.load(threads=args.threads, device="cuda")
            started_all = time.monotonic()
            done = failed = 0
            for row in pending:
                if sha(row.input_path) != row.input_sha256:
                    raise ValueError(f"Prepared image bytes changed: {row.view_key}")
                job = Path(row.native_dir)
                job.mkdir(parents=True, exist_ok=True)
                blob = Path(row.input_path).read_bytes()
                started = time.monotonic()
                try:
                    torch.cuda.reset_peak_memory_stats()
                    v, info = N7.encode(model, blob)
                except Exception as ex:
                    failed += 1
                    (job / "failure.log").write_text(f"{now()} {type(ex).__name__}: {ex}\n")
                    print(json.dumps(dict(view=row.view_key, status="failed", error=str(ex)[:200])), flush=True)
                    if failed >= args.max_failures:
                        raise RuntimeError("Native batch failed repeatedly; inspect failure logs before continuing")
                    continue
                if info["input_sha256"] != row.input_sha256:
                    raise ValueError("Native query scored different bytes")
                v = v.astype(np.float32)
                doc = dict(schema=BATCH_SCHEMA, contract=N7.CONTRACT, dim=4096, vector=v.tolist(),
                           vector_sha256=hashlib.sha256(v.tobytes()).hexdigest(), input_sha256=info["input_sha256"],
                           load=load, forward_s=info["forward_s"], preprocess_s=info["preprocess_s"],
                           total_s=time.monotonic() - started, peak_rss_gib=N7.peak_rss_gib(), weights=str(N7.WEIGHTS),
                           adapter_sha256=binding["adapter_sha256"], query_code_sha256=binding["source_sha256"]["native7b_query.py"],
                           per_call_worker_sha256=binding["source_sha256"]["native7b_worker.py"], device="cuda",
                           gpu=dict(device_name=device_name, peak_vram_gib=torch.cuda.max_memory_allocated() / 2 ** 30),
                           admission=dict(at=admission["at"], uuid=admission["uuid"]), weights_identity=binding["weights_identity"],
                           view_key=row.view_key)
                tmp = job / "native7b.json.tmp"
                tmp.write_text(json.dumps(doc))
                os.replace(tmp, job / "native7b.json")
                done += 1
                if done % 50 == 0 or done == len(pending):
                    print(json.dumps(dict(done=done, failed=failed, seconds_per_view=round((time.monotonic() - started_all) / done, 3))), flush=True)
                if args.limit and done >= args.limit:
                    break
            receipt.update(encoded=done, failed=failed, seconds=time.monotonic() - started_all,
                           seconds_per_view=(time.monotonic() - started_all) / max(done, 1), load=load, device_name=device_name)
        finally:
            try:
                fcntl.flock(admission_lock, fcntl.LOCK_UN)
                admission_lock.close()
            except OSError:
                pass
        if NB.weight_identity() != binding["weights_identity"]:
            raise ValueError("Native weights changed during the batch")
        write(folder / f"batch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", receipt)
        return receipt


def certify_native(args):
    """Encode the development002 views through the batch path; vectors must equal the per-call worker's."""
    binding = native_binding(args)
    cohort = args.work / "new_images" / "development002"
    prepared = json.loads((cohort / "PREPARED.json").read_text())
    reference = pd.read_parquet(cohort / "native7b_views.parquet")
    scores = np.load(cohort / "native7b_scores.npy")
    folder = args.store / "certification" / "native7b"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for view in prepared["views"][: args.limit or None]:
        rows.append(dict(view_key=view["view_key"], capture_key=view["capture_key"], input_path=view["input_path"],
                         input_sha256=view["input_sha256"], native_dir=str(folder / "jobs" / view["view_key"])))
    frame = pd.DataFrame(rows)
    frame.to_parquet(folder / "views.parquet", index=False)
    receipt = native_batch(SimpleNamespace(store=folder, views=folder / "views.parquet", card=args.card, threads=args.threads,
                                           limit=0, max_failures=args.max_failures))
    index = reference.set_index("view_key").index.get_indexer(frame.view_key)
    if np.any(index < 0):
        raise ValueError("Development view missing from the per-call reference")
    batched = np.stack([np.asarray(json.loads((Path(r.native_dir) / "native7b.json").read_text())["vector"], np.float32) for r in frame.itertuples()])
    diff = np.abs(batched - scores[index])
    result = dict(complete=True, views=int(len(frame)), identical=bool(np.array_equal(batched, scores[index])),
                  max_abs_difference=float(diff.max()), mean_abs_difference=float(diff.mean()),
                  min_cosine=float((batched * scores[index]).sum(1).min()),
                  batch=receipt, per_call_reference=dict(cohort=str(cohort), views_sha256=sha(cohort / "native7b_views.parquet"),
                                                         scores_sha256=sha(cohort / "native7b_scores.npy")),
                  per_call_seconds_per_view=float(reference.forward_s.mean()) if "forward_s" in reference else None,
                  code_sha256=sha(__file__), created_utc=now())
    write(folder / "CERTIFICATION.json", result)
    return result


def ledger(args):
    """Aligned feature tables for every registry view with both receipts; counts for the rest."""
    store = args.store
    views = registry(store)
    binding = native_binding(args) if args.card else None
    nat_rows, nat_scores, raw_scores, status = [], [], [], []
    derived_captures = set(views[views.view.astype(str).str.startswith("derived_")].capture_key) if len(views) else set()
    for row in views.itertuples():
        doc = national_receipt_valid(row)
        if doc is None and row.capture_key in derived_captures and not str(row.view).startswith("derived_") \
                and (Path(row.national_dir) / "failure.log").exists():
            status.append("superseded_by_derived")
            continue
        native_doc = any_native_receipt(row, binding) if binding else None
        if binding is None:
            native_doc = None
            receipt = Path(row.native_dir) / "native7b.json"
            if receipt.exists():
                native_doc = json.loads(receipt.read_text())
                if native_doc.get("input_sha256") != row.input_sha256:
                    native_doc = None
        if doc is None and native_doc is None:
            status.append("pending_both")
            continue
        if doc is None:
            status.append("pending_national")
            continue
        if native_doc is None:
            status.append("pending_native")
            continue
        score = np.asarray(doc.get("scores", [np.nan] * 2112), np.float64)
        if score.shape != (2112,):
            raise ValueError("Unexpected national feature dimensions")
        vector = np.asarray(native_doc["vector"], np.float32)
        if vector.shape != (4096,) or not np.isfinite(vector).all():
            raise ValueError("Unexpected native feature dimensions")
        nat_rows.append(dict(view_key=row.view_key, capture_key=row.capture_key, provider=row.provider,
                             provider_id=row.provider_id, view=row.view, e=row.e, n=row.n, captured_at=row.captured_at,
                             sequence_id=row.sequence_id, is_pano=row.is_pano, source_family=row.source_family,
                             ground_level_unverified=row.ground_level_unverified, reused_from=row.reused_from,
                             input_sha256=row.input_sha256, national_status=doc["status"], n_usable=int(doc["n_usable"]),
                             national_result_sha256=sha(Path(row.national_dir) / "result.json"),
                             native_receipt_sha256=sha(Path(row.native_dir) / "native7b.json"),
                             native_path=("batched" if native_doc.get("schema") == BATCH_SCHEMA else "per_call_worker"),
                             national_supported=bool(doc["status"] == "complete" and np.isfinite(score).all())))
        nat_scores.append(score)
        raw_scores.append(vector)
        status.append("complete")
    counts = pd.Series(status).value_counts().to_dict() if status else {}
    complete = pd.DataFrame(nat_rows)
    if len(complete):
        complete.to_parquet(store / "views_complete.parquet", index=False)
        np.save(store / "national_scores.npy", np.stack(nat_scores), allow_pickle=False)
        np.save(store / "native7b_scores.npy", np.stack(raw_scores), allow_pickle=False)
    failed = {}
    for row in views.itertuples():
        log = Path(row.national_dir) / "failure.log"
        if log.exists() and national_receipt_valid(row) is None:
            failed[row.view_key] = dict(capture_key=row.capture_key, view=row.view, reason=log.read_text().strip()[-160:],
                                        superseded=bool(row.capture_key in derived_captures and not str(row.view).startswith("derived_")))
    pending = sum(v for k, v in counts.items() if k not in ("complete", "superseded_by_derived"))
    if args.strict and pending:
        raise ValueError(f"{pending} registry views still lack an encoder receipt")
    latest_prepare = sorted(store.glob("prepare_*.json"))
    snapshot = json.loads(latest_prepare[-1].read_text())["snapshot"] if latest_prepare else None
    receipt = dict(complete=bool(pending == 0 and len(complete)), restricted=True, schema="zug-features-ledger-v1",
                   created_utc=now(), snapshot=snapshot, registry_views=int(len(views)),
                   registry_captures=int(views.capture_key.nunique()) if len(views) else 0,
                   complete_views=int(len(complete)), complete_captures=int(complete.capture_key.nunique()) if len(complete) else 0,
                   national_supported_views=int(complete.national_supported.sum()) if len(complete) else 0,
                   pending=counts, national_failures=failed, by_provider=complete.groupby("provider").capture_key.nunique().to_dict() if len(complete) else {},
                   reused_development_views=int(complete.reused_from.notna().sum()) if len(complete) else 0,
                   model=MODEL, native_contract=NB.CONTRACT, binding=binding, code_sha256=sha(__file__),
                   outputs={name: sha(store / name) for name in ("views_complete.parquet", "national_scores.npy", "native7b_scores.npy")} if len(complete) else {},
                   limitations=["Rolling store: later ledgers extend earlier ones; bind a tranche by its ledger sha before scoring.",
                                "National CPU numerical drift is measured on one earlier original and is not an error bound.",
                                "Feature existence establishes neither landscape content nor independence of captures."])
    name = f"FEATURES_{snapshot['snapshot_id'] if snapshot else 'nosnapshot'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    write(store / name, receipt)
    write(store / "FEATURES_LATEST.json", dict(receipt, receipt_name=name))
    return receipt


def certify(args):
    """Determinism across concurrent CPU shards and timing on both devices for n views."""
    views = registry(args.store).head(args.limit)
    if views.empty:
        raise ValueError("Nothing to certify; run prepare first")
    folder = args.store / "certification"
    folder.mkdir(parents=True, exist_ok=True)
    subset = views.copy()
    runs = {}
    for name in ("run_a", "run_b"):
        subset["national_dir"] = [str(folder / name / k) for k in subset.view_key]
        subset.to_parquet(folder / f"{name}_views.parquet", index=False)
    procs = []
    for name in ("run_a", "run_b"):
        store = folder / f"{name}_store"
        store.mkdir(exist_ok=True)
        (store / "views.parquet").write_bytes((folder / f"{name}_views.parquet").read_bytes())
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
        log = (folder / f"{name}.log").open("w")
        timer = ["/usr/bin/time", "-v"] if Path("/usr/bin/time").exists() else []
        procs.append((name, store, subprocess.Popen(timer + [sys.executable, __file__, "national-cpu", "--store", str(store),
                                                             "--shard", "0/1"], env=env, stdout=log, stderr=subprocess.STDOUT), time.monotonic(), log))
    for name, store, proc, started, log in procs:
        proc.wait()
        log.close()
        text = (folder / f"{name}.log").read_text()
        rss_kib = [int(line.split()[-1]) for line in text.splitlines() if "Maximum resident set size" in line]
        runs[name] = dict(rc=proc.returncode, seconds=time.monotonic() - started,
                          max_rss_gib=(rss_kib[-1] / 2**20) if rss_kib else None)
    vectors = {}
    for name in ("run_a", "run_b"):
        rows = pd.read_parquet(folder / f"{name}_views.parquet")
        vectors[name] = np.stack([np.asarray(json.loads((Path(r.national_dir) / "result.json").read_text()).get("scores", [np.nan] * 2112), np.float64)
                                  for r in rows.itertuples()])
    identical = bool(np.array_equal(vectors["run_a"], vectors["run_b"], equal_nan=True))
    result = dict(complete=True, views=int(len(subset)), concurrent_runs=runs, identical_across_concurrent_processes=identical,
                  max_abs_difference=float(np.nanmax(np.abs(vectors["run_a"] - vectors["run_b"]))) if len(subset) else None,
                  national_seconds_per_view_concurrent2={k: v["seconds"] / len(subset) for k, v in runs.items()},
                  code_sha256=sha(__file__), created_utc=now())
    write(folder / "CERTIFICATION.json", result)
    if not identical:
        raise ValueError("Concurrent CPU shards produced different vectors; do not shard")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "derive", "national-cpu", "native7b", "native7b-batch", "ledger", "certify", "certify-native"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--bulk", type=Path, default=BULK)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--views", type=Path, default=None, help="native7b-batch: explicit view table instead of the registry")
    parser.add_argument("--shard", default="0/1", help="k/K: this process encodes views with sha(view_key) mod K == k")
    parser.add_argument("--card", choices=("5090", "4090", None), default="5090")
    parser.add_argument("--threads", type=int, choices=(2, 4), default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-failures", type=int, default=25)
    parser.add_argument("--retry-refused", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    fn = dict(prepare=prepare, derive=derive, **{"national-cpu": national, "native7b-batch": native_batch, "certify-native": certify_native},
              native7b=native, ledger=ledger, certify=certify)[args.mode]
    out = fn(args)
    print(json.dumps({k: v for k, v in out.items() if k not in ("binding",)}, indent=2, default=str))
