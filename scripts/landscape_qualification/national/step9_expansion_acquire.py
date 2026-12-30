#!/usr/bin/env python3
"""Freeze/fetch original Apple faces and Google tiles for a bound Step 9 roster.

No discovery or outcome selection occurs here. Freeze is metadata/source only;
fetch must be called later against the frozen plan. A failed capture requires a
named diagnosis receipt for one targeted retry. Provider cooldown/auth/systemic
failures stop the provider and leave the remaining population explicitly pending.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

from PIL import Image


SCHEMA = "step9_expansion_acquisition/1"
ROSTER_SCHEMA = "step9_expansion_acquisition_roster/1"
TRANSPORT = Path(__file__).resolve().parents[2] / "zug_wsl/acquisition.py"
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path: Path, limit: int = 32 * 1024 * 1024) -> dict:
    if not 0 < path.stat().st_size <= limit:
        raise ValueError(f"JSON size outside bound: {path}")
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError(f"JSON object required: {path}")
    return obj


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        raise RuntimeError(f"Unresolved partial receipt: {temp}")
    with temp.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load_transport():
    spec = importlib.util.spec_from_file_location("step9_expansion_retained_transport", TRANSPORT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specs(cap: dict) -> list[dict]:
    if cap["provider"] == "apple":
        return [{"face": i} for i in range(6)]
    return [{"x": x, "y": y}
            for x in range(math.ceil(cap["width"] / cap["tile_width"]))
            for y in range(math.ceil(cap["height"] / cap["tile_height"]))]


def key_spec(asset: dict, provider: str) -> tuple:
    return (asset["face"],) if provider == "apple" else (asset["x"], asset["y"])


def validate_assets(cap: dict, receipt: dict, *, full: bool) -> list[dict]:
    import pillow_heif
    pillow_heif.register_heif_opener()
    wanted = {key_spec(x, cap["provider"]) for x in specs(cap)}
    assets = receipt.get("assets", [])
    if not isinstance(assets, list):
        raise ValueError("Asset list missing")
    got = [key_spec(a, cap["provider"]) for a in assets]
    if len(got) != len(set(got)) or not set(got) <= wanted or (full and set(got) != wanted):
        raise ValueError(f"Incomplete/duplicated asset grid: {cap['capture_key']}")
    for asset in assets:
        p = Path(asset["path"])
        if not p.is_absolute() or p.stat().st_size != asset["bytes"] or sha(p) != asset["sha256"]:
            raise ValueError(f"Original asset binding differs: {cap['capture_key']}")
        with Image.open(p) as im:
            size, fmt = im.size, im.format
            im.verify()
        if (size != (asset["width"], asset["height"]) or min(size) <= 0 or fmt != asset["format"]
                or (cap["provider"] == "google" and (fmt != "JPEG" or size != (cap["tile_width"], cap["tile_height"])))
                or (cap["provider"] == "apple" and fmt not in ("HEIF", "HEIC"))):
            raise ValueError(f"Original asset decoding differs: {cap['capture_key']}")
    return assets


def normalized_roster(path: Path) -> list[dict]:
    roster = read_json(path)
    if roster.get("schema") != ROSTER_SCHEMA or not isinstance(roster.get("captures"), list):
        raise ValueError(f"Frozen roster schema {ROSTER_SCHEMA} required")
    captures = roster["captures"]
    if not captures:
        raise ValueError("Empty roster is not an empty scientific population")
    keys = set()
    for cap in captures:
        for k in ("capture_key", "provider", "provider_id", "metadata_path", "metadata_sha256", "eligibility", "exposure"):
            if k not in cap:
                raise ValueError(f"Capture lacks {k}")
        if cap["provider"] not in ("apple", "google") or not cap["capture_key"] or cap["capture_key"] in keys:
            raise ValueError("Invalid/duplicate capture identity")
        keys.add(cap["capture_key"])
        if cap["eligibility"].get("status") != "eligible":
            raise ValueError(f"Only explicitly eligible captures enter frozen acquisition: {cap['capture_key']}")
        meta_path = Path(cap["metadata_path"])
        if not meta_path.is_absolute() or sha(meta_path) != cap["metadata_sha256"]:
            raise ValueError(f"Exact metadata binding differs: {cap['capture_key']}")
        if cap["provider"] == "apple":
            if cap.get("zoom") != 2:
                raise ValueError("Apple requires six zoom-2 original faces")
            records = cap.get("all_camera_calibration_metadata")
            if not isinstance(records, list) or sorted(r.get("face") for r in records) != list(range(6)):
                raise ValueError("Apple six-camera calibration missing")
            pid, build = cap["provider_id"].split("_")
            int(pid); int(build)
        else:
            if not isinstance(cap.get("zoom"), int) or cap["zoom"] < 0:
                raise ValueError("Google exact zoom missing")
            w, h, tw, th = (cap[k] for k in ("width", "height", "tile_width", "tile_height"))
            if any(not isinstance(v, int) or v <= 0 for v in (w, h, tw, th)) or w != 2*h:
                raise ValueError("Google full 2:1 panorama dimensions invalid")
        if "reuse_receipt_path" in cap:
            old_path = Path(cap["reuse_receipt_path"])
            if sha(old_path) != cap.get("reuse_receipt_sha256"):
                raise ValueError(f"Named reuse receipt differs: {cap['capture_key']}")
            old = read_json(old_path)
            if not old.get("complete"):
                raise ValueError(f"Named reuse receipt incomplete: {cap['capture_key']}")
            validate_assets(cap, old, full=True)
    return captures


def freeze(roster_path: Path, out: Path) -> dict:
    captures = normalized_roster(roster_path)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "plan.json"
    binding = {"roster_path": str(roster_path), "roster_sha256": sha(roster_path),
               "adapter_sha256": sha(Path(__file__)), "transport_sha256": sha(TRANSPORT)}
    n = sum(0 if "reuse_receipt_path" in cap else len(specs(cap)) for cap in captures)
    plan = {"schema": SCHEMA, "status": "frozen", "bindings": binding, "captures": captures,
            "planned_capture_count": len(captures), "planned_new_asset_count": n,
            "below_reference_resolution_capture_keys": [c["capture_key"] for c in captures if c["provider"] == "google" and (c["width"] < 1024 or c["height"] < 512)],
            "named_reuse_capture_count": sum("reuse_receipt_path" in c for c in captures),
            "limits": {"max_network_attempts": 2*n, "max_attempts_per_asset": 2,
                       "automatic_retry": False, "one_response_bytes": MAX_RESPONSE_BYTES,
                       "rps": 2, "basis": "Finite exact roster; one initial attempt and at most one diagnosis-bound retry per failed capture. Physical disk/RAM checked at fetch."},
            "scope": "Original bytes only. No imagery requested by freeze; no stitching, rendering, extraction or effects."}
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise RuntimeError("Existing frozen plan differs")
        return {"status": "already_frozen", "captures": len(captures), "new_assets": n}
    save(plan_path, plan)
    return {"status": "frozen", "captures": len(captures), "new_assets": n,
            "plan_path": str(plan_path)}


def diagnosis(path: Path | None, plan_sha: str) -> set[str]:
    if path is None:
        return set()
    doc = read_json(path, 1_048_576)
    keys = doc.get("capture_keys")
    if (doc.get("schema") != "step9_expansion_acquisition_retry/1" or doc.get("plan_sha256") != plan_sha
            or not isinstance(keys, list) or not keys or len(set(keys)) != len(keys)
            or not isinstance(doc.get("diagnosis"), str) or not doc["diagnosis"].strip()):
        raise ValueError("Targeted retry requires plan-bound capture keys and diagnosis")
    return set(keys)


def classify(exc: Exception, mod, db: sqlite3.Connection, provider: str) -> str:
    if isinstance(exc, (mod.Stop, mod.Deferred)):
        return "provider_stop"
    # The retained transport logs status; only HTTP 404 is an eligible
    # capture-level miss. 429/auth/5xx and transport errors stop the provider.
    last = db.execute("select status from requests where provider=? order by rowid desc limit 1", (provider,)).fetchone()
    status = None if last is None else last[0]
    if status == 404:
        return "capture_failure"
    if status in (401, 403, 429) or (status is not None and status >= 500):
        return "provider_stop"
    if isinstance(exc, (OSError, ValueError)) and status == 200:
        return "capture_failure"  # decode/format failure, original body retained
    return "provider_stop"


def fetch(roster_path: Path, out: Path, retry_path: Path | None) -> dict:
    plan_path = out / "plan.json"
    plan = read_json(plan_path)
    if plan.get("schema") != SCHEMA or plan.get("status") != "frozen":
        raise ValueError("Frozen acquisition plan required")
    binds = plan["bindings"]
    if (str(roster_path) != binds["roster_path"] or sha(roster_path) != binds["roster_sha256"]
            or sha(Path(__file__)) != binds["adapter_sha256"] or sha(TRANSPORT) != binds["transport_sha256"]):
        raise RuntimeError("Frozen roster/code/transport binding differs")
    for cap in plan["captures"]:
        if sha(Path(cap["metadata_path"])) != cap["metadata_sha256"]:
            raise RuntimeError(f"Exact metadata changed: {cap['capture_key']}")
    retry_keys = diagnosis(retry_path, sha(plan_path))
    known = {c["capture_key"] for c in plan["captures"]}
    if not retry_keys <= known:
        raise ValueError("Retry key absent from frozen population")
    lock = (out / "fetch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    db = sqlite3.connect(out / "request_ledger.sqlite")
    db.row_factory = sqlite3.Row
    db.executescript("create table if not exists state(key text primary key,value text);"
                     "create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));")
    mod = load_transport()
    max_attempts = plan["limits"]["max_network_attempts"]
    # Worst-case response total is bounded by finite requests; disk headroom
    # remains the practical live guard, not an arbitrary pilot storage quota.
    session = mod.Session(db, out, SimpleNamespace(max_requests=max_attempts,
        max_gib=max(1, max_attempts * MAX_RESPONSE_BYTES / 2**30),
        response_mib=MAX_RESPONSE_BYTES / 2**20, min_free_gib=10,
        retries=2, rps=plan["limits"]["rps"]))
    session.context = "step9_expansion_originals"
    from streetlevel import lookaround
    import pillow_heif
    pillow_heif.register_heif_opener()
    auth = None
    began = time.monotonic()
    blocked_providers: set[str] = set()
    provider_stops: list[dict] = []
    for cap in plan["captures"]:
        key = cap["capture_key"]
        if cap["provider"] in blocked_providers:
            continue
        path = out / "panoramas" / (digest(key.encode()) + ".json")
        if "reuse_receipt_path" in cap:
            old = read_json(Path(cap["reuse_receipt_path"]))
            validate_assets(cap, old, full=True)
            rec = {"schema": SCHEMA + "_capture", "capture_key": key, "provider": cap["provider"],
                   "provider_id": cap["provider_id"], "complete": True, "status": "reused",
                   "assets": old["assets"], "original_receipt_path": cap["reuse_receipt_path"],
                   "original_receipt_sha256": cap["reuse_receipt_sha256"], "retry_count": 0,
                   "plan_sha256": sha(plan_path)}
            if path.exists() and read_json(path) != rec:
                raise RuntimeError(f"Named reuse output changed: {key}")
            if not path.exists(): save(path, rec)
            continue
        rec = read_json(path) if path.exists() else {"schema": SCHEMA + "_capture",
            "capture_key": key, "provider": cap["provider"], "provider_id": cap["provider_id"],
            "assets": [], "complete": False, "status": "pending", "retry_count": 0,
            "plan_sha256": sha(plan_path)}
        if rec["plan_sha256"] != sha(plan_path) or rec["capture_key"] != key:
            raise RuntimeError(f"Capture receipt binding differs: {key}")
        if rec.get("complete"):
            validate_assets(cap, rec, full=True)
            continue
        if rec["status"] in ("failed_capture", "blocked_provider"):
            if key not in retry_keys:
                continue
            if rec["retry_count"] >= 1:
                raise RuntimeError(f"Second retry forbidden: {key}")
            rec["retry_count"] += 1
            rec["retry_diagnosis_path"] = str(retry_path)
            rec["retry_diagnosis_sha256"] = sha(retry_path)
            rec["status"] = "retrying"
            save(path, rec)
        elif key in retry_keys:
            raise ValueError(f"Retry requested for capture without recorded failure: {key}")
        validate_assets(cap, rec, full=False)
        assets = {key_spec(a, cap["provider"]): a for a in rec["assets"]}
        session.provider = cap["provider"]
        try:
            for spec in specs(cap):
                if key_spec(spec, cap["provider"]) in assets:
                    continue
                if cap["provider"] == "apple":
                    if auth is None:
                        auth = lookaround.Authenticator()
                    pid, build = map(int, cap["provider_id"].split("_"))
                    data = lookaround.get_panorama_face((pid, build), spec["face"], 2, auth, session=session)
                else:
                    url = "https://streetviewpixels-pa.googleapis.com/v1/tile?" + urlencode({
                        "cb_client": "maps_sv.tactile", "panoid": cap["provider_id"],
                        "x": spec["x"], "y": spec["y"], "zoom": cap["zoom"]})
                    data = session.get(url).content
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        width, height = im.size; fmt = im.format; im.verify()
                    if (cap["provider"] == "apple" and fmt not in ("HEIF", "HEIC")) or (
                            cap["provider"] == "google" and (fmt != "JPEG" or (width, height) != (cap["tile_width"], cap["tile_height"]))):
                        raise ValueError("Original image format/dimensions differ")
                except Exception:
                    # Retained 200 body is invalidated in the transport ledger;
                    # only a diagnosis-bound retry may fetch it again.
                    rel = str(Path(session.last_path).relative_to(out))
                    bad = db.execute("select key,attempt,provider from requests where path=? order by attempt desc limit 1", (rel,)).fetchone()
                    if bad:
                        response = SimpleNamespace(_zug_request_key=bad["key"], _zug_attempt=bad["attempt"], _zug_provider=bad["provider"])
                        session.invalidate_response(response, "Image body failed frozen format/dimension verification")
                    raise
                rec["assets"].append({**spec, "path": str(session.last_path), "bytes": len(data),
                     "sha256": digest(data), "width": width, "height": height, "format": fmt,
                     "original_response_bytes": True})
                save(path, rec)
                assets[key_spec(spec, cap["provider"])] = rec["assets"][-1]
            rec["complete"] = len(rec["assets"]) == len(specs(cap))
            rec["status"] = "complete" if rec["complete"] else "failed_capture"
            save(path, rec)
        except Exception as exc:
            cls = classify(exc, mod, db, cap["provider"])
            rec["status"] = "failed_capture" if cls == "capture_failure" else "blocked_provider"
            rec["failure"] = {"class": type(exc).__name__, "category": cls,
                              "message": str(exc)[:160] if cls == "capture_failure" else "See retained request ledger; provider access or systemic failure."}
            save(path, rec)
            if cls == "provider_stop":
                blocked_providers.add(cap["provider"])
                provider_stops.append({"provider": cap["provider"], "class": type(exc).__name__,
                    "reason": "Provider-wide failure; retained transport ledger has exact status."})
    complete, failed, pending = [], [], []
    for cap in plan["captures"]:
        p = out / "panoramas" / (digest(cap["capture_key"].encode()) + ".json")
        rec = read_json(p) if p.exists() else None
        if rec and rec.get("complete"):
            complete.append(cap["capture_key"])
        elif rec and rec.get("status") == "failed_capture":
            failed.append(cap["capture_key"])
        else:
            pending.append(cap["capture_key"])
    receipt = {"schema": SCHEMA + "_fetch", "status": "complete" if len(complete) == len(plan["captures"]) else "incomplete",
               "plan_sha256": sha(plan_path), "complete_capture_keys": complete,
               "failed_capture_keys": failed, "pending_capture_keys": pending,
               "provider_stops": provider_stops, "network_attempts": session.budget_attempts,
               "charged_response_bytes": session.budget_bytes, "elapsed_seconds": time.monotonic()-began,
               "comparison_ready": False}
    save(out / "fetch_runs" / f"{time.time_ns()}.json", receipt)
    save(out / "fetch_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "fetch"))
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retry-diagnosis", type=Path)
    args = parser.parse_args()
    result = freeze(args.roster, args.out) if args.command == "freeze" else fetch(args.roster, args.out, args.retry_diagnosis)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
