"""Bounded, local-only photograph adapter for the national review workbench.

Pictures come from the existing exact-identity resolver, never a web search or
nearby-picture substitute. The little 8x8 diagram is retained *model-crop*
support; it is not a photograph overlay or an attribution map.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from functools import lru_cache
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import re
import shutil
import time
from typing import Iterable


MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
MAX_CAPTURES = 6
NEGATIVE_CACHE_SECONDS = 300
SEED_REVIEWS = (
    Path("/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/photo_review/REVIEW.json"),
    Path("/media/jubooz/DISK_4/direct_recurrence_20261013/photo_review/REVIEW.json"),
)
IMAGE_NAME = re.compile(r"[0-9]+\.jpg\Z")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


@contextmanager
def _locked(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    # This persistent inode is never removed. A single resolver also bounds the
    # number of archive-reader workers across concurrent browser requests.
    with (cache / ".photo-recovery.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _ids(values: Iterable[int]) -> list[int]:
    values = list(values)
    if len(values) > MAX_CAPTURES:
        raise ValueError("At most six capture identities may be requested at once")
    result = []
    for value in values:
        if isinstance(value, bool) or not (
            isinstance(value, Integral)
            or isinstance(value, str) and re.fullmatch(r"[0-9]+", value)
        ):
            raise ValueError("Capture identities must be nonnegative integers")
        number = int(value)
        if not 0 <= number < 2**63:
            raise ValueError("Capture identity is outside the signed int64 range")
        if number not in result:
            result.append(number)
    return result


def _image_path(cache: Path, filename: str) -> Path:
    if not isinstance(filename, str) or not IMAGE_NAME.fullmatch(filename):
        raise ValueError("Invalid cached photograph filename")
    root = (cache / "images").resolve()
    path = root / filename
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("Cached photograph must be a regular file inside images")
    return path


@lru_cache(maxsize=4)
def _seed_index(path_string: str, mtime_ns: int) -> dict:
    del mtime_ns  # A changed receipt creates a fresh cache entry.
    path = Path(path_string)
    data = json.loads(path.read_text())
    if data.get("model") != MODEL or not data.get("local_only"):
        raise ValueError("Photograph seed review is not bound to the national model")
    return {int(photo["capture_id"]): photo for photo in data.get("photos", [])}


def _seed_exact_images(ids: list[int], cache: Path) -> None:
    """Copy receipt-checked prior images; recover() rechecks canonical UID next."""
    images = cache / "images"
    images.mkdir(exist_ok=True)
    for review in SEED_REVIEWS:
        if not review.exists():
            continue
        index = _seed_index(str(review), review.stat().st_mtime_ns)
        for cid in ids:
            for view in index.get(cid, {}).get("views", []):
                gid = int(view["global_index"])
                name = f"{gid}.jpg"
                # Do not follow arbitrary file references from a review receipt.
                if view.get("file") != f"images/{name}":
                    continue
                src = review.parent / "images" / name
                receipt = src.with_suffix(".json")
                dest = _image_path(cache, name)
                if dest.exists() and dest.with_suffix(".json").exists():
                    continue
                if not src.is_file() or not receipt.is_file():
                    continue
                rec = json.loads(receipt.read_text())
                if (int(rec.get("capture_id", -1)) != cid
                        or int(rec.get("global_index", -1)) != gid
                        or rec.get("image_uid") != view.get("image_uid")
                        or rec.get("image_sha256") != view.get("image_sha256")
                        or _sha(src) != view.get("image_sha256")):
                    raise ValueError(f"Existing photograph identity differs for frame {gid}")
                tmp = dest.with_suffix(".jpg.tmp")
                shutil.copyfile(src, tmp)
                tmp.replace(dest)
                _write_json(dest.with_suffix(".json"), rec)


def _public_record(photo: dict) -> dict:
    """No canonical paths, archive names, creator identifiers or raw errors."""
    result = {key: photo[key] for key in (
        "capture_id", "e", "n", "source_code", "source", "group_id",
        "supported_views", "canonical_views",
    ) if key in photo}
    result["views"] = []
    for view in photo.get("views", []):
        gid = int(view["global_index"])
        name = f"{gid}.jpg"
        if view.get("file") != f"images/{name}":
            raise ValueError("Resolver returned an unexpected image filename")
        bits = str(view.get("usable_bits_hex", ""))
        if not re.fullmatch(r"[0-9a-fA-F]{16}", bits):
            raise ValueError("Resolver returned an invalid crop-support mask")
        n_usable = int(view["retained_patches"])
        if int(bits, 16).bit_count() != n_usable:
            raise ValueError("Retained-cell count differs from crop-support mask")
        identity = view.get("identity_status")
        if identity not in ("identical", "equivalent_not_identical"):
            raise ValueError("Resolver did not establish canonical photo identity")
        result["views"].append(dict(
            url=f"/photos/{name}", global_index=gid,
            image_uid=str(view["image_uid"]), image_sha256=view["image_sha256"],
            raw_member_sha256=view.get("raw_member_sha256"),
            view_slot=view.get("view_slot"), usable_bits_hex=bits.lower(),
            n_usable=n_usable, status="available", identity_status=identity,
            image_transform=view.get("image_transform"),
        ))
    result["missing_views"] = [dict(
        global_index=int(view["global_index"]), status="unavailable",
        reason="Exact canonical photograph is unavailable locally; no substitute chosen.",
    ) for view in photo.get("missing_views", [])]
    if not result["views"]:
        result["status"] = "unavailable"
    elif result["missing_views"]:
        result["status"] = "partial"
    else:
        result["status"] = "available"
    result["support_note"] = (
        "Retained cells describe the model crop, not an overlay on this context "
        "photograph and not a contribution map."
    )
    return result


def _cached(cache: Path, cid: int, cached_only: bool) -> dict | None:
    path = cache / "capture_manifests" / f"{cid}.json"
    if not path.exists():
        return None
    entry = json.loads(path.read_text())
    if (entry.get("schema") != "national-review-photo-cache-v1"
            or entry.get("model") != MODEL
            or entry.get("photo", {}).get("capture_id") != cid):
        raise ValueError("Cached photograph manifest has a different identity")
    photo = entry["photo"]
    # A later normal request may recover a view missed by cached-only mode. Other
    # missing views are retried after five minutes, rather than on every render.
    if photo["status"] != "available" and (
        entry.get("cached_only") and not cached_only
        or time.time() - entry["created_at"] > NEGATIVE_CACHE_SECONDS
    ):
        return None
    for view in photo["views"]:
        name = view["url"].removeprefix("/photos/")
        image = _image_path(cache, name)
        if not image.is_file() or _sha(image) != view["image_sha256"]:
            raise ValueError(f"Cached photograph changed for frame {view['global_index']}")
    return photo


def load_photos(ids: Iterable[int], cache_dir: Path | str, *, cached_only: bool = False) -> list[dict]:
    """Recover at most six captures, with two archive workers and persistent cache.

    `cached_only=True` disables archive reads. Absent/unmounted archives in normal
    mode produce explicit missing views through the canonical resolver; no remote
    requests, substitute photos or model computation are attempted. Its metadata
    reads use Arrow `filters` for these capture/global IDs before conversion to
    pandas, and successful per-capture manifests avoid those reads on later calls.
    """
    selected = _ids(ids)
    if not selected:
        return []
    cache = Path(cache_dir).expanduser().resolve()
    with _locked(cache):
        manifests = cache / "capture_manifests"
        manifests.mkdir(exist_ok=True)
        found = {cid: _cached(cache, cid, cached_only) for cid in selected}
        missing = [cid for cid, photo in found.items() if photo is None]
        if missing:
            # Importing this adapter alone does not initialize Arrow, torch, or a
            # corpus reader. The original helper is a sibling script.
            from direct_recurrence_review_20261013 import recover

            _seed_exact_images(missing, cache)
            recovered = recover(missing, cache, cached_only=cached_only, workers=2)
            for cid in missing:
                photo = _public_record(recovered[cid])
                _write_json(manifests / f"{cid}.json", dict(
                    schema="national-review-photo-cache-v1", model=MODEL,
                    created_at=time.time(), cached_only=bool(cached_only), photo=photo,
                ))
                found[cid] = photo
        return [found[cid] for cid in selected]
