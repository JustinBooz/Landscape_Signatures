#!/usr/bin/env python3
"""Recover exact local photographs for a frozen human-study nomination list.

The consumer never nominates or substitutes a site. Photographs, archived
same-view checks, missing evidence and identity failures remain in the review
record. No network, sparse feature decoding, model inference or fitting occurs.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import time

from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/human_study_20261001/reselection_20261013"
RELEASE = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
MANIFEST = ROOT / "graph_pipeline/outputs_v2_vitl/manifest.parquet"
SCHEMA = "human-study-reselection-photo-review-v1"
ROLES = {"joint", "a_only", "b_only"}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as handle:
        json.dump(clean(value), handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    temp.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def error_record(stage, error):
    return {"stage": stage, "error_type": type(error).__name__,
            "message": str(error)[:2000]}


@contextmanager
def locked(out):
    with (out / ".photo-review.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def validate_input(data):
    if data.get("schema") != "human-study-bank-nominations-v1" or not data.get("complete"):
        raise ValueError("The bank nomination receipt must be complete")
    rows = data.get("photograph_nominees")
    if not isinstance(rows, list) or not rows:
        raise ValueError("No frozen photograph nominees supplied")
    seen = set()
    for row in rows:
        cid = row.get("capture_id")
        if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
            raise ValueError("Invalid capture identity")
        pid = row.get("pattern_id")
        if not isinstance(pid, str) or not pid.startswith("P") or not pid[1:].isdigit():
            raise ValueError("Invalid pattern identity")
        if row.get("role") not in ROLES:
            raise ValueError("Unknown nomination role")
        key = (pid, row["role"], cid)
        if key in seen:
            raise ValueError("Duplicate pattern-role-capture nomination")
        seen.add(key)
        conditions = row.get("conditions")
        if not isinstance(conditions, list) or len(conditions) != 2:
            raise ValueError("Two frozen conditions are required")
        for condition in conditions:
            axis, pole, threshold = (condition.get(k) for k in ("axis", "pole", "threshold"))
            if (isinstance(axis, bool) or not isinstance(axis, int) or not 0 <= axis < 2112
                    or pole not in {"high", "low"} or isinstance(threshold, bool)
                    or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)):
                raise ValueError("Invalid frozen axis condition")
        if conditions[0]["axis"] == conditions[1]["axis"]:
            raise ValueError("Two distinct axes are required")
    return rows


def metadata(ids):
    """Identity-filtered reads; neither a national decode nor a model pass."""
    import pyarrow.parquet as pq

    views = pq.read_table(RELEASE / "views.parquet",
        columns=["capture_id", "global_index", "view_in_capture", "n_usable", "usable_bits"],
        filters=[("capture_id", "in", ids)], use_threads=False).to_pandas()
    if views.global_index.duplicated().any():
        raise ValueError("Duplicate released view identity")
    names = ["global_index", "image_uid", "source", "capture_date", "pano_id",
             "mapillary_image_id", "lat", "lon", "fov"]
    manifest = pq.read_table(MANIFEST, columns=names,
        filters=[("global_index", "in", views.global_index.tolist())],
        use_threads=False).to_pandas()
    if manifest.global_index.duplicated().any():
        raise ValueError("Duplicate canonical manifest identity")
    joined = views.merge(manifest, on="global_index", how="left", validate="one_to_one")
    result = {}
    for cid, group in joined.groupby("capture_id", sort=True):
        result[int(cid)] = clean(group.sort_values("global_index").to_dict("records"))
    return result


def recover(ids, photo_root, cached_only):
    from national_review_photos import load_photos

    photos, errors = {}, {}
    for start in range(0, len(ids), 6):
        batch = ids[start:start + 6]
        try:
            result = load_photos(batch, photo_root, cached_only=cached_only)
            if len(result) != len(batch) or {p["capture_id"] for p in result} != set(batch):
                raise ValueError("Photo adapter changed requested capture identities")
            photos.update({p["capture_id"]: p for p in result})
        except Exception:
            # Isolate archive failures while preserving unaffected nominees.
            for cid in batch:
                try:
                    result = load_photos([cid], photo_root, cached_only=cached_only)
                    if len(result) != 1 or result[0].get("capture_id") != cid:
                        raise ValueError("Photo adapter changed requested capture identity")
                    photos[cid] = result[0]
                except Exception as error:
                    errors[cid] = error_record("photograph_recovery", error)
                    photos[cid] = {"capture_id": cid, "status": "error", "views": [],
                        "missing_views": [], "reason": "Exact recovery failed; no replacement selected."}
        print(json.dumps({"stage": "photographs", "captures_processed": min(start + 6, len(ids)),
                          "captures_total": len(ids), "recovery_errors": len(errors)}), flush=True)
    return photos, errors


def validate_photo(photo, rows, photo_root, nominee):
    if not rows or len(rows) > 4 or any(r.get("image_uid") is None for r in rows):
        raise ValueError("Exact metadata for one to four supported views is required")
    by_gid = {r["global_index"]: r for r in rows}
    if len(by_gid) != len(rows):
        raise ValueError("Duplicate per-capture view identity")
    for axis in ("e", "n"):
        if axis in photo and abs(photo[axis] - nominee[axis]) > .02:
            raise ValueError("Nominee coordinate differs from canonical capture")
    if "source" in photo and photo["source"] != nominee["source"]:
        raise ValueError("Nominee source differs from canonical capture")
    available = set()
    for view in photo.get("views", []):
        gid = view["global_index"]
        if gid not in by_gid or gid in available:
            raise ValueError("Photo does not have a unique released view identity")
        row = by_gid[gid]
        if view["image_uid"] != row["image_uid"]:
            raise ValueError("Photograph UID differs from canonical manifest")
        if view["n_usable"] != row["n_usable"] or int(view["usable_bits_hex"], 16) != row["usable_bits"]:
            raise ValueError("Photograph retained support differs from released view")
        image = photo_root / "images" / f"{gid}.jpg"
        if image.is_symlink() or not image.is_file() or sha(image) != view["image_sha256"]:
            raise ValueError("Exact photograph bytes do not match their receipt")
        view.update({k: row[k] for k in ("source", "capture_date", "pano_id",
                                      "mapillary_image_id", "lat", "lon", "fov")})
        view["file"] = f"photos/images/{gid}.jpg"
        available.add(gid)
    photo["missing_views"] = [{**r, "status": "unavailable",
        "reason": "Exact canonical photograph unavailable; no substitute selected."}
        for gid, r in by_gid.items() if gid not in available]
    return {"status": "matched", "supported_views": len(rows),
            "available_views": len(available), "missing_views": len(rows) - len(available)}


def role_result(check, role):
    if check.get("status") != "available":
        return {"status": "unavailable", "matching_view_ids": [], "unambiguous_view_ids": []}
    matching, unambiguous = [], []
    for view in check["views"]:
        a, b = view["condition_passes"]
        matches = (a and b) if role == "joint" else (a and not b) if role == "a_only" else (not a and b)
        if matches:
            matching.append(view["global_index"])
            if not view["any_threshold_ambiguous"]:
                unambiguous.append(view["global_index"])
    return {"status": "supported" if unambiguous else "rounding_ambiguous_only" if matching else "no_same_view_match",
            "matching_view_ids": matching, "unambiguous_view_ids": unambiguous,
            "meaning": "Numerical view-level role only; not an automatic landscape interpretation or exclusion."}


def contact_sheets(records, out):
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 15)
    title_font = ImageFont.truetype(font_path, 22)
    groups = OrderedDict()
    for record in records:
        groups.setdefault((record["nominee"]["pattern_id"], record["nominee"]["role"]), []).append(record)
    sheets = []
    directory = out / "contact_sheets"; directory.mkdir(exist_ok=True)

    def lines(draw, text, x, y, width, font=font, max_lines=4):
        words = str(text).split(); rows, current = [], ""
        for word in words:
            proposed = (current + " " + word).strip()
            if current and draw.textlength(proposed, font=font) > width:
                rows.append(current); current = word
            else:
                current = proposed
        if current:
            rows.append(current)
        for offset, row in enumerate(rows[:max_lines]):
            draw.text((x, y + 20 * offset), row, font=font, fill="#182325")

    for (pid, role), group in groups.items():
        for start in range(0, len(group), 4):
            page = group[start:start + 4]
            sheet = Image.new("RGB", (1440, 115 + 410 * len(page)), "#f5f3ed")
            draw = ImageDraw.Draw(sheet)
            draw.text((20, 15), f"{pid} | {role} | frozen site nominees | page {start // 4 + 1}",
                      font=title_font, fill="#142327")
            conditions = page[0]["nominee"]["conditions"]
            lines(draw, " ; ".join(f"{chr(65+i)}: direction {c['axis']+1} {c['pole']} at {c['threshold']:.6g}"
                                  for i, c in enumerate(conditions)), 20, 50, 1390, max_lines=2)
            draw.text((20, 90), "Internal photographic evidence. All exact supported views shown; no scene substitution.", font=font, fill="#46545a")
            for row_number, record in enumerate(page):
                nominee = record["nominee"]; y = 115 + 410 * row_number
                draw.line((15, y, 1425, y), fill="#b2bbb6")
                heading = (f"Capture {nominee['capture_id']} | {nominee.get('municipality', 'place unavailable')}, "
                    f"{nominee.get('canton', '')} | {nominee['source']} | LV95 {nominee['e']:.1f}, {nominee['n']:.1f} | "
                    f"capture support {100*nominee['support_fraction']:.1f}% | view role: {record['same_view_role']['status']}")
                lines(draw, heading, 20, y + 8, 1395, max_lines=2)
                photos = {v["global_index"]: v for v in record["photo"].get("views", [])}
                checks = {v["global_index"]: v for v in record["view_conditions"].get("views", [])}
                views = record.get("exact_view_metadata", [])[:4]
                if not views:
                    lines(draw, "Exact view metadata unavailable. " + json.dumps(record["errors"]), 20, y + 85, 1390, max_lines=8)
                for column, view in enumerate(views):
                    x = 20 + 355 * column; gid = view["global_index"]
                    draw.rectangle((x, y + 58, x + 340, y + 292), fill="#dce1dc")
                    if gid in photos:
                        with Image.open(out / photos[gid]["file"]) as image:
                            thumbnail = image.convert("RGB"); thumbnail.thumbnail((340, 234), Image.Resampling.LANCZOS)
                            sheet.paste(thumbnail, (x + (340-thumbnail.width)//2, y + 58 + (234-thumbnail.height)//2))
                    else:
                        lines(draw, "Exact photograph unavailable. No replacement.", x + 12, y + 128, 315)
                    diagnostic = checks.get(gid, {})
                    passes = diagnostic.get("condition_passes")
                    text = (f"View {gid} | {view.get('capture_date') or 'date unavailable'} | "
                        f"retained {view['n_usable']}/64 | A/B: {passes if passes is not None else 'unchecked'} | "
                        f"rounding ambiguity: {diagnostic.get('any_threshold_ambiguous', 'unchecked')}")
                    if gid in photos:
                        text += " | " + photos[gid].get("identity_status", "identity unavailable")
                    lines(draw, text, x, y + 302, 340, max_lines=5)
            path = directory / f"{pid}_{role}_{start // 4 + 1:02d}.jpg"
            temp = path.with_suffix(".tmp.jpg"); sheet.save(temp, quality=92, subsampling=0); temp.replace(path)
            sheets.append({"pattern_id": pid, "role": role, "file": str(path.relative_to(out)),
                "capture_ids": [r["nominee"]["capture_id"] for r in page], "sha256": sha(path)})
    return sheets


def run(input_path, out, threads=4, cached_only=False):
    started = time.monotonic(); out = Path(out).expanduser().resolve()
    input_path = Path(input_path).expanduser().resolve()
    rows = validate_input(json.loads(input_path.read_text()))
    input_sha = sha(input_path)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 2 * 2**30:
        raise RuntimeError("Photo review requires at least2GiB free output space")
    source_files = [Path(__file__)] + [Path(__file__).with_name(name) for name in (
        "national_review_photos.py", "direct_recurrence_review_20261013.py", "national_pattern_parts.py",
        "national_review_parts.py")]
    binding = {"input": str(input_path), "input_sha256": input_sha,
        "source_sha256": {p.name: sha(p) for p in source_files}, "cached_only": cached_only,
        "metadata_inputs": [identity(RELEASE / "views.parquet"), identity(MANIFEST)]}
    with locked(out), threadpool_limits(limits=threads):
        from national_pattern_parts import view_conditions
        from national_review_photos import MODEL

        target = out / "PHOTO_REVIEW_INPUT.json"
        if target.exists() and json.loads(target.read_text()).get("binding") != binding:
            raise ValueError("Changed-input resume refused; use a new review directory")
        ids = list(dict.fromkeys(row["capture_id"] for row in rows))
        exact = metadata(ids)
        photos, photo_errors = recover(ids, out / "photos", cached_only)
        records = []
        report = {"schema": SCHEMA, "complete": False, "binding": binding, "model": MODEL,
            "unique_capture_count": len(ids), "nominee_occurrences": len(rows), "records": records,
            "meaning": "Frozen exploratory site nominations with exact local photographic evidence. Missing or numerically discordant views are retained; no final sites chosen.",
            "image_meaning": "Complete-view display thumbnails, not full spherical panoramas or exact model-input pixels.",
            "gpu_used": False, "model_fits": 0, "model_inference": False, "network_used": False}
        write(target, report)
        for index, nominee in enumerate(rows):
            cid = nominee["capture_id"]
            photo = json.loads(json.dumps(photos[cid])); errors = []
            if cid in photo_errors:
                errors.append(photo_errors[cid])
            metadata_rows = exact.get(cid, [])
            try:
                validation = validate_photo(photo, metadata_rows, out / "photos", nominee)
            except Exception as error:
                errors.append(error_record("photo_identity", error))
                validation = {"status": "failed"}
                # A failed identity never becomes a displayed photograph.
                photo = {"capture_id": cid, "status": "identity_error", "views": [],
                         "missing_views": metadata_rows}
            conditions = [{key: condition[key] for key in ("axis", "pole", "threshold")}
                          for condition in nominee["conditions"]]
            try:
                check = view_conditions(cid, conditions, out / "view_checks")
                if (check.get("capture_id") != cid or check.get("conditions") != conditions
                        or check.get("provenance", {}).get("model") != MODEL
                        or check["validation"].get("sparse_bytes_read") != 0
                        or check["validation"].get("gpu_used") is not False):
                    raise ValueError("Archived check changed identity, conditions or computation scope")
                by_gid = {r["global_index"]: r for r in metadata_rows}
                if set(by_gid) != {v["global_index"] for v in check["views"]}:
                    raise ValueError("Archived score identities differ from canonical photo metadata")
                for view in check["views"]:
                    row = by_gid[view["global_index"]]
                    if view["n_usable"] != row["n_usable"] or int(view["usable_bits_hex"], 16) != row["usable_bits"]:
                        raise ValueError("Archived score footprint differs from photo metadata")
                check["status"] = "available"
            except Exception as error:
                errors.append(error_record("archived_view_check", error))
                check = {"status": "error", "capture_id": cid, "conditions": conditions, "views": []}
            record = {"nominee": nominee, "photo": photo, "exact_view_metadata": metadata_rows,
                "photo_identity_validation": validation, "view_conditions": check,
                "same_view_role": role_result(check, nominee["role"]), "errors": errors}
            checkpoint = out / "photo_review_checkpoints" / f"{nominee['pattern_id']}_{nominee['role']}_{cid}.json"
            write(checkpoint, {"binding_sha256": digest(binding), "record": record})
            records.append(record); write(target, report)
            print(json.dumps({"stage": "view_checks", "nominee": index + 1, "total": len(rows),
                "capture_id": cid, "role_status": record["same_view_role"]["status"], "errors": len(errors)}), flush=True)
        report["contact_sheets"] = contact_sheets(records, out)
        if sha(input_path) != input_sha or any(sha(p) != binding["source_sha256"][p.name] for p in source_files):
            raise ValueError("Nomination input or helper source changed during execution")
        if [identity(RELEASE / "views.parquet"), identity(MANIFEST)] != binding["metadata_inputs"]:
            raise ValueError("Canonical metadata changed during execution")
        report.update(complete=True, completed_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-started, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            error_occurrences=sum(bool(r["errors"]) for r in records),
            unavailable_photo_occurrences=sum(not r["photo"]["views"] for r in records),
            same_view_role_counts={status: sum(r["same_view_role"]["status"] == status for r in records)
                for status in ("supported", "rounding_ambiguous_only", "no_same_view_match", "unavailable")},
            archive_workers=2, photo_batch_limit=6, cpu_threads=threads)
        write(target, report)
        print(json.dumps({"complete": True, "record": str(target), "contact_sheets": len(report["contact_sheets"]),
            "error_occurrences": report["error_occurrences"], "seconds": report["elapsed_seconds"]}), flush=True)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT / "BANK_NOMINEES.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--cached-only", action="store_true", help="Disable new local archive reads")
    args = parser.parse_args()
    run(args.input, args.out, args.threads, args.cached_only)
