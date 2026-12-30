#!/usr/bin/env python3
"""Native DINOv3-7B extraction for admitted Step 9 expansion views.

Plan/run interface:
  conda run -n baukultur_vpr python step9_expansion_extract.py plan \
      --views VIEW_MANIFEST --admission COORDINATOR_ADMISSION --out OUTPUT
  conda run -n baukultur_vpr python step9_expansion_extract.py run  \
      --views VIEW_MANIFEST --admission COORDINATOR_ADMISSION --out OUTPUT

The coordinator admission is JSON schema step9_expansion_gpu_admission/1 with
status=admitted, views_sha256, eligible_capture_keys, and evidence objects
protocol, roster, photographic_eligibility, independent_geometry_review, each
with absolute path and sha256. Independent review must have pass=true and bind
the view manifest SHA. No GPU is touched by plan. Optional --reuse-index binds
existing authentic A face receipts without copying arrays; --exclude-cached-keys
names captures whose authentic A must be reused. New captures extract all 32
views. Reuse requires exact decoded RGB and qualified interface agreement.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import step9_native7b_extract as prior
else:
    import step9_native7b_extract as prior


SCHEMA = "step9_expansion_extraction/1"
ADMISSION_SCHEMA = "step9_expansion_gpu_admission/1"
REFERENCE = prior.OUT / "interface.json"
EVIDENCE = ("protocol", "roster", "photographic_eligibility", "independent_geometry_review")
LAYOUT_PHASES = {"A": (0.0, 45.0), "B": (22.5, 67.5)}
TREATMENTS = ("authentic", "horizon_context25")
SIZE_PER_VIEW_FORECAST = 1_197_856_005 / 120  # observed 9T2 native output bytes / views


def sha(path: Path) -> str:
    return prior.sha_file(path)


def json_data(path: Path, limit: int = 128 * 1024 * 1024) -> dict:
    if not 0 < path.stat().st_size <= limit:
        raise ValueError(f"JSON size outside bound: {path}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def save_new(path: Path, obj: dict) -> None:
    if path.exists():
        raise RuntimeError(f"Immutable output already exists: {path}")
    prior.atomic_json(path, obj)


def evidence_check(views_path: Path, admission_path: Path) -> tuple[dict, dict, dict]:
    views = json_data(views_path)
    admission = json_data(admission_path, 1_048_576)
    if views.get("schema") != "step9_expansion_views/1" or views.get("status") != "complete":
        raise ValueError("Complete versioned view manifest required")
    if admission.get("schema") != ADMISSION_SCHEMA or admission.get("status") != "admitted":
        raise ValueError("Explicit coordinator GPU admission required")
    if admission.get("views_sha256") != sha(views_path):
        raise ValueError("Admission binds different view manifest")
    refs = admission.get("evidence")
    if not isinstance(refs, dict) or set(EVIDENCE) - set(refs):
        raise ValueError("Four admission evidence bindings required")
    for name in EVIDENCE:
        item = refs[name]
        if not isinstance(item, dict) or not Path(item.get("path", "")).is_absolute():
            raise ValueError(f"Absolute evidence path required: {name}")
        if sha(Path(item["path"])) != item.get("sha256"):
            raise ValueError(f"Evidence hash differs: {name}")
    review = json_data(Path(refs["independent_geometry_review"]["path"]), 1_048_576)
    reviewed_sha = review.get("views_sha256", review.get("producer_manifest_sha256"))
    if review.get("pass") is not True or reviewed_sha != admission["views_sha256"]:
        raise ValueError("Independent renderer review has not passed this exact view manifest")
    eligible = admission.get("eligible_capture_keys")
    if not isinstance(eligible, list) or not eligible or len(set(eligible)) != len(eligible):
        raise ValueError("Explicit unique eligible capture keys required")
    return views, admission, review


def select_rows(views: dict, admission: dict) -> list[dict]:
    eligible = set(admission["eligible_capture_keys"])
    view_rows = views.get("view_rows")
    if not isinstance(view_rows, list) or len(view_rows) != views.get("view_count"):
        raise ValueError("View rows/count differ")
    bindings = views.get("source_bindings")
    if not isinstance(bindings, list) or {x["capture_key"] for x in bindings} != {r["capture_key"] for r in view_rows}:
        raise ValueError("Source bindings and view rows differ")
    all_keys = {r["capture_key"] for r in view_rows}
    if not eligible <= all_keys:
        raise ValueError("Admitted capture absent from view manifest")
    expected = {(t, layout, phase, slot)
                for t in TREATMENTS for layout, phases in LAYOUT_PHASES.items()
                for phase in phases for slot in range(4)}
    by_key: dict[str, list[dict]] = {}
    for row in view_rows:
        key = row["capture_key"]
        if key in eligible:
            by_key.setdefault(key, []).append(row)
    for key, rows in by_key.items():
        got = [(r["treatment"], r["layout"], float(r["phase_deg"]), r["slot"]) for r in rows]
        if len(got) != 32 or set(got) != expected or len(set(got)) != 32:
            raise ValueError(f"Missing/duplicated slots for {key}")
        if any(r.get("full_support") is not True or r.get("full_supported_pixels") != 518*518 for r in rows):
            raise ValueError(f"Unsupported view for {key}")
    selected = []
    for row in view_rows:
        if row["capture_key"] not in eligible:
            continue
        p = Path(row["path"])
        if p.stat().st_size != row["png_bytes"] or sha(p) != row["sha256"]:
            raise ValueError(f"View source hash/size differs: {p}")
        # Decoded RGB is the exact encoder input; no image rewrite at this stage.
        with Image.open(p) as image:
            if image.mode != "RGB" or image.size != (518, 518):
                raise ValueError(f"View RGB/shape differs: {p}")
            rgb_sha = prior.sha_bytes(np.asarray(image).tobytes())
        if rgb_sha != row["rgb_sha256"]:
            raise ValueError(f"Decoded RGB differs: {p}")
        selected.append(row)
    if len(selected) != 32 * len(eligible):
        raise ValueError("Planned selected count differs")
    return selected


def reuse_bind(rows: list[dict], reference: dict, reuse_path: Path | None,
               cached_keys: set[str]) -> tuple[list[dict], dict]:
    index = {((r["capture_key"]), float(r["phase_deg"]), r["slot"]): r
             for r in rows if r["layout"] == "A" and r["treatment"] == "authentic"}
    reuse_rows = [] if reuse_path is None else json_data(reuse_path, 32*1024*1024).get("rows")
    if not isinstance(reuse_rows, list):
        raise ValueError("Reuse index requires rows array")
    reused: dict[tuple, dict] = {}
    for item in reuse_rows:
        for k in ("capture_key", "phase_deg", "slot", "source_rgb_sha256", "receipt_path", "interface_path"):
            if k not in item:
                raise ValueError(f"Reuse index missing {k}")
        key = (item["capture_key"], float(item["phase_deg"]), item["slot"])
        if key not in index or key in reused:
            raise ValueError(f"Unexpected/duplicate reuse slot: {key}")
        current = index[key]
        if current["rgb_sha256"] != item["source_rgb_sha256"]:
            raise ValueError(f"Reused and new decoded RGB differ: {key}")
        old_interface_path = Path(item["interface_path"])
        old_interface = json_data(old_interface_path, 1_048_576)
        if any(old_interface.get(k) != reference[k] for k in ("model", "preprocess", "native", "regional")):
            raise ValueError(f"Reused model/preprocess/native/regional interface differs: {key}")
        old_interface_sha = sha(old_interface_path)
        receipt_path = Path(item["receipt_path"])
        face = json_data(receipt_path, 1_048_576)
        if (face.get("status") != "complete" or face.get("interface_sha256") != old_interface_sha
                or face.get("capture_key") != key[0] or float(face.get("phase_deg")) != key[1]
                or face.get("slot") != key[2] or face.get("source", {}).get("rgb_sha256") != current["rgb_sha256"]):
            raise ValueError(f"Reused face receipt binding differs: {key}")
        old_source = Path(face["source"]["path"])
        if sha(old_source) != face["source"]["sha256"]:
            raise ValueError(f"Reused face source PNG differs: {key}")
        with Image.open(old_source) as image:
            if image.size != (518, 518) or image.mode != "RGB" or prior.sha_bytes(np.asarray(image).tobytes()) != current["rgb_sha256"]:
                raise ValueError(f"Reused face decoded source differs: {key}")
        dest = receipt_path.parent
        paths = {"patch_path": dest / "patch_tokens.pt", "regional_path": dest / "regional.npy",
                 "cls_path": dest / "cls_token.pt"}
        for path_key, hash_key in (("patch_path", "patch_sha256"), ("regional_path", "regional_sha256"), ("cls_path", "cls_sha256")):
            if sha(paths[path_key]) != face[hash_key]:
                raise ValueError(f"Reused face output differs: {key}/{path_key}")
        import torch  # CPU-only structure check during plan; no CUDA access.
        patch = torch.load(paths["patch_path"], map_location="cpu", weights_only=True)
        cls = torch.load(paths["cls_path"], map_location="cpu", weights_only=True)
        regional = np.load(paths["regional_path"], mmap_mode="r", allow_pickle=False)
        if (tuple(patch.shape) != (1, 1089, 4096) or patch.dtype != torch.bfloat16
                or tuple(cls.shape) != (1, 4096) or cls.dtype != torch.bfloat16
                or regional.shape != (64, 4096) or regional.dtype != np.float32):
            raise ValueError(f"Reused native/regional shape or dtype differs: {key}")
        reused[key] = {"reused": True, "original_interface_sha256": old_interface_sha,
                       "original_receipt_sha256": sha(receipt_path),
                       "original_interface_path": str(old_interface_path),
                       "receipt_path": str(receipt_path),
                       **{k: str(v) for k, v in paths.items()},
                       "patch_sha256": face["patch_sha256"],
                       "regional_sha256": face["regional_sha256"],
                       "cls_sha256": face["cls_sha256"]}
    for key in cached_keys:
        missing = sorted((k[1], k[2]) for k in index if k[0] == key and k not in reused)
        if missing:
            raise ValueError(f"Cached capture authentic A lacks exact reuse: {key}: {missing}")
    if not cached_keys <= {r["capture_key"] for r in rows}:
        raise ValueError("Cached key absent from admitted rows")
    return [{**r, **reused.get((r["capture_key"], float(r["phase_deg"]), r["slot"]), {"reused": False})}
             if r["layout"] == "A" and r["treatment"] == "authentic" else {**r, "reused": False}
             for r in rows], {"reused_count": len(reused), "cached_capture_keys": sorted(cached_keys),
                             "reuse_index_path": None if reuse_path is None else str(reuse_path),
                             "reuse_index_sha256": None if reuse_path is None else sha(reuse_path)}


def model_check(reference: dict) -> dict:
    if reference.get("schema") != "step9_native7b_extraction_interface/1":
        raise ValueError("Qualified native 7B reference interface required")
    st = prior.WEIGHT.stat()
    binding = {"device": st.st_dev, "inode": st.st_ino, "mtime_ns": st.st_mtime_ns}
    if st.st_size != reference["model"]["weight_size_bytes"] or binding != reference["model"]["weight_stat"]:
        raise ValueError("Qualified model weight identity differs")
    if prior.source_hashes() != reference["model"]["source_sha256"]:
        raise ValueError("Qualified model/source code differs")
    can = json_data(prior.CANARY / "receipt.json", 1_048_576)
    if (can.get("status") != "passed" or sha(prior.CANARY / "receipt.json") != reference["canary"]["receipt_sha256"]
            or sha(prior.CANARY / "patch_tokens.pt") != reference["canary"]["patch_sha256"]):
        raise ValueError("Qualified canary binding differs")
    operator = prior.pool_operator()
    if (operator.shape != (64, 1089) or prior.sha_bytes(operator.tobytes()) != reference["regional"]["operator_sha256"]):
        raise ValueError("Qualified fractional pooling operator differs")
    return {"weight_stat": binding, "canary": can}


def index_rows(rows: list[dict], out: Path) -> list[dict]:
    indexed = []
    for row in rows:
        key_hash = prior.sha_bytes(row["capture_key"].encode())
        dest = (out / "faces" / key_hash / row["treatment"] / row["layout"]
                / f"p{int(round(float(row['phase_deg']) * 10)):04d}" / f"s{row['slot']}")
        defaults = {"patch_path": str(dest / "patch_tokens.pt"),
                    "regional_path": str(dest / "regional.npy"),
                    "cls_path": str(dest / "cls_token.pt"),
                    "receipt_path": str(dest / "receipt.json")}
        indexed.append({**defaults, **row, "key_sha256": key_hash})
    return indexed


def forecast(rows: list[dict], out: Path) -> dict:
    free = shutil.disk_usage(out).free
    available = next(int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines()
                     if s.startswith("MemAvailable:"))
    total = next(int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines()
                 if s.startswith("MemTotal:"))
    projected = int(len(rows) * SIZE_PER_VIEW_FORECAST)
    return {"basis": "9T2 measured 1,197,856,005 native output bytes / 120 views; 14.60 seconds inference after model load / 120 views",
            "new_face_count": len(rows), "projected_output_bytes": projected,
            "projected_inference_seconds_after_load": len(rows) * 14.60 / 120,
            "image_source_bytes": sum(r["png_bytes"] for r in rows),
            "disk_free_bytes_at_plan": free, "mem_available_bytes_at_plan": available,
            "mem_total_bytes_at_plan": total,
            "prior_peak_rss_bytes": int(27.81 * 10**9),
            "prior_gpu_allocation_bytes": int(13.66 * 10**9),
            "interpretation": "Operational forecast, not a user-set budget or guaranteed throughput; assess current live-service headroom before GPU run."}


def plan(views_path: Path, admission_path: Path, out: Path,
         reuse_path: Path | None, cached_keys: set[str]) -> dict:
    views, admission, _ = evidence_check(views_path, admission_path)
    selected = select_rows(views, admission)
    reference = json_data(REFERENCE, 1_048_576)
    model_check(reference)
    selected, reuse_info = reuse_bind(selected, reference, reuse_path, cached_keys)
    out.mkdir(parents=True, exist_ok=True)
    index = {"schema": SCHEMA + "_index", "status": "planned",
             "rows": index_rows(selected, out), "reuse": reuse_info,
             "reuse_policy": "Only explicit exact-matched authentic A rows are reused. Every other view is extracted."}
    interface = {"schema": SCHEMA, "status": "planned_unrun",
                 "views": {"path": str(views_path), "sha256": sha(views_path)},
                 "admission": {"path": str(admission_path), "sha256": sha(admission_path)},
                 "reference": {"path": str(REFERENCE), "sha256": sha(REFERENCE)},
                 "adapter_sha256": sha(Path(__file__)),
                 "source_view_count": views["view_count"], "eligible_capture_count": len(admission["eligible_capture_keys"]),
                 "selected_count": len(selected), "reused_count": reuse_info["reused_count"],
                 "reuse_index_sha256": reuse_info["reuse_index_sha256"],
                 "cached_capture_keys": reuse_info["cached_capture_keys"],
                 "index_sha256": prior.sha_bytes(json.dumps(index, sort_keys=True, indent=2).encode() + b"\n"),
                 "population": {"capture_count": len(admission["eligible_capture_keys"]),
                                "face_count": len(selected),
                                "rows_sha256": prior.sha_bytes(json.dumps(index, sort_keys=True, indent=2).encode() + b"\n")},
                 "model": reference["model"], "preprocess": reference["preprocess"],
                 "native": reference["native"], "regional": reference["regional"],
                 "canary": reference["canary"], "forecast": forecast([r for r in selected if not r["reused"]], out)}
    index_path, interface_path = out / "manifest.json", out / "interface.json"
    if index_path.exists() or interface_path.exists():
        old_i = json_data(interface_path)
        old_x = json_data(index_path)
        immutable = ("views", "admission", "reference", "adapter_sha256", "model", "preprocess", "native", "regional", "canary", "index_sha256", "reuse_index_sha256", "cached_capture_keys")
        if any(old_i[k] != interface[k] for k in immutable) or old_x != index:
            raise RuntimeError("Existing plan differs from immutable inputs/config")
        return {"status": "already_planned", "selected": len(selected), "reused": reuse_info["reused_count"]}
    save_new(index_path, index)
    if sha(index_path) != interface["index_sha256"]:
        raise RuntimeError("Index serialization hash differs")
    save_new(interface_path, interface)
    return {"status": "planned", "selected": len(selected), "reused": reuse_info["reused_count"],
            "projected_output_bytes": interface["forecast"]["projected_output_bytes"]}


def check_done(row: dict, interface_sha: str) -> bool:
    dest = Path(row["receipt_path"]).parent
    recpath = dest / "receipt.json"
    if not recpath.exists():
        if any(Path(row[k]).exists() for k in ("patch_path", "regional_path", "cls_path")):
            raise RuntimeError(f"Partial face output requires diagnosed cleanup: {dest}")
        return False
    rec = json_data(recpath, 1_048_576)
    if (rec.get("status") != "complete" or rec.get("interface_sha256") != interface_sha
            or any(rec.get(k) != row[k] for k in ("capture_key", "provider", "layout", "treatment", "phase_deg", "slot"))
            or rec.get("source", {}).get("rgb_sha256") != row["rgb_sha256"]
            or rec.get("source", {}).get("sha256") != row["sha256"]
            or rec.get("source", {}).get("path") != row["path"]):
        raise RuntimeError(f"Completed face binding differs: {dest}")
    for name, field in (("patch_path", "patch_sha256"), ("regional_path", "regional_sha256"), ("cls_path", "cls_sha256")):
        if sha(Path(row[name])) != rec[field]:
            raise RuntimeError(f"Completed face hash differs: {row[name]}")
    return True


def verify_view_source(row: dict) -> None:
    path = Path(row["path"])
    raw = path.read_bytes()
    if len(raw) != row["png_bytes"] or prior.sha_bytes(raw) != row["sha256"]:
        raise RuntimeError(f"View PNG changed: {path}")
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode != "RGB" or im.size != (518, 518):
            raise RuntimeError(f"View RGB/shape changed: {path}")
        if prior.sha_bytes(np.asarray(im).tobytes()) != row["rgb_sha256"]:
            raise RuntimeError(f"Decoded view changed: {path}")


def verify_reused(row: dict) -> None:
    receipt_path = Path(row["receipt_path"])
    if sha(receipt_path) != row["original_receipt_sha256"]:
        raise RuntimeError(f"Reused face receipt changed: {receipt_path}")
    if sha(Path(row["original_interface_path"])) != row["original_interface_sha256"]:
        raise RuntimeError(f"Reused interface changed: {row['original_interface_path']}")
    rec = json_data(receipt_path, 1_048_576)
    if (rec.get("interface_sha256") != row["original_interface_sha256"]
            or rec.get("source", {}).get("rgb_sha256") != row["rgb_sha256"]):
        raise RuntimeError(f"Reused face identity changed: {receipt_path}")
    if (sha(Path(row["path"])) != row["sha256"]
            or sha(Path(rec["source"]["path"])) != rec["source"]["sha256"]):
        raise RuntimeError(f"Reused current/original view changed: {receipt_path}")
    for key, field in (("patch_path", "patch_sha256"), ("regional_path", "regional_sha256"), ("cls_path", "cls_sha256")):
        if sha(Path(row[key])) != row[field] or rec[field] != row[field]:
            raise RuntimeError(f"Reused output changed: {row[key]}")


def run(views_path: Path, admission_path: Path, out: Path,
        reuse_path: Path | None, cached_keys: set[str]) -> dict:
    views, admission, _ = evidence_check(views_path, admission_path)
    interface_path, index_path = out / "interface.json", out / "manifest.json"
    interface = json_data(interface_path)
    index = json_data(index_path)
    if (out / "run_receipt.json").exists():
        raise RuntimeError("Completed extraction already has run receipt")
    if (interface.get("schema") != SCHEMA or sha(Path(__file__)) != interface["adapter_sha256"]
            or sha(views_path) != interface["views"]["sha256"]
            or sha(admission_path) != interface["admission"]["sha256"]
            or sha(REFERENCE) != interface["reference"]["sha256"]
            or sha(index_path) != interface["index_sha256"]):
        raise RuntimeError("Frozen extraction bindings differ")
    if (interface["cached_capture_keys"] != sorted(cached_keys)
            or interface["reuse_index_sha256"] != (None if reuse_path is None else sha(reuse_path))):
        raise RuntimeError("Run reuse/cached-key arguments differ from frozen plan")
    if set(admission["eligible_capture_keys"]) != {r["capture_key"] for r in index["rows"]}:
        raise RuntimeError("Admitted capture set differs")
    reference = json_data(REFERENCE, 1_048_576)
    model_check(reference)
    rows = index["rows"]
    if len(rows) != interface["selected_count"] or sum(r["reused"] for r in rows) != interface["reused_count"]:
        raise RuntimeError("Indexed face count differs")
    for row in rows:
        if row["reused"]:
            verify_reused(row)
    fresh_rows = [r for r in rows if not r["reused"]]
    remaining = []
    for row in fresh_rows:
        if check_done(row, sha(interface_path)):
            # Resume must bind already-computed faces to unchanged encoder pixels.
            verify_view_source(row)
        else:
            remaining.append(row)
    # Capacity check is based on current physical free space and observed 9T2 bytes.
    need = int(len(remaining) * SIZE_PER_VIEW_FORECAST * 1.2)
    free = shutil.disk_usage(out).free
    if free < need:
        raise RuntimeError(f"Current disk free {free} below measured-output forecast plus 20% working allowance {need}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", reference["model"]["gpu_uuid"]):
        raise RuntimeError("Foreign visible GPU selection")
    sys.path.insert(0, str(prior.LOADER_DIR))
    import gpu_admission
    lock, gpu_receipt = gpu_admission.admit("Step 9 admitted expansion native 7B extraction", card="5090")
    import torch
    from torchvision.transforms import v2 as T
    import native7b_query
    gpu_admission.verify_torch_device("5090")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model, load_info = native7b_query.load(threads=4, device="cuda")
    operator = torch.from_numpy(prior.pool_operator()).to("cuda")
    pre = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                     T.Resize((528, 528), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                     T.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    can = json_data(prior.CANARY / "receipt.json", 1_048_576)
    can_path = Path(can["source"]["face_path"])
    if sha(can_path) != can["source"]["face_sha256"]:
        raise RuntimeError("Fixed canary image changed")
    with torch.inference_mode():
        can_input = pre(Image.open(can_path).convert("RGB"))
        can_output = model.forward_features(can_input.unsqueeze(0).to("cuda", dtype=torch.bfloat16))["x_norm_patchtokens"].cpu()
    can_saved = torch.load(prior.CANARY / "patch_tokens.pt", map_location="cpu", weights_only=True)
    canary_exact = bool(torch.equal(can_output, can_saved))
    if not canary_exact:
        raise RuntimeError("Unchanged native 7B canary differs")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    nnew = nskip = image_bytes = output_bytes = 0
    interface_sha = sha(interface_path)
    for i, row in enumerate(fresh_rows):
        if check_done(row, interface_sha):
            nskip += 1
            continue
        if i % 32 == 0:
            current_free = shutil.disk_usage(out).free
            current_available = next(int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines()
                                     if s.startswith("MemAvailable:"))
            if current_free < SIZE_PER_VIEW_FORECAST * 2 or current_available < 4*1024**3:
                raise RuntimeError("Physical disk/RAM pressure before next extraction segment")
        raw = Path(row["path"]).read_bytes()
        if len(raw) != row["png_bytes"] or prior.sha_bytes(raw) != row["sha256"]:
            raise RuntimeError(f"View PNG changed: {row['path']}")
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode != "RGB" or im.size != (518, 518):
                raise RuntimeError(f"View RGB/shape changed: {row['path']}")
            image = im.copy()
        if prior.sha_bytes(np.asarray(image).tobytes()) != row["rgb_sha256"]:
            raise RuntimeError(f"Decoded view changed: {row['path']}")
        image_bytes += len(raw)
        began = time.monotonic()
        with torch.inference_mode():
            x = pre(image)
            if tuple(x.shape) != (3, 528, 528) or x.dtype != torch.float32:
                raise RuntimeError("Qualified preprocessing shape/dtype differs")
            features = model.forward_features(x.unsqueeze(0).to("cuda", dtype=torch.bfloat16))
            patch = features["x_norm_patchtokens"]
            if (tuple(patch.shape) != (1, 1089, 4096) or tuple(features["x_prenorm"].shape) != (1, 1094, 4096)
                    or model.n_storage_tokens != 4 or not bool(torch.isfinite(patch).all())):
                raise RuntimeError("Qualified native patch contract differs")
            regional = (operator @ patch.float()).squeeze(0).cpu().numpy()
            native = patch.cpu().contiguous()
            cls = features["x_norm_clstoken"].cpu().contiguous()
            torch.cuda.synchronize()
        if (regional.dtype != np.float32 or regional.shape != (64, 4096) or not np.isfinite(regional).all()
                or tuple(cls.shape) != (1, 4096) or cls.dtype != torch.bfloat16):
            raise RuntimeError("Qualified regional/CLS contract differs")
        dest = Path(row["receipt_path"]).parent
        dest.mkdir(parents=True, exist_ok=True)
        if any(Path(row[k]).exists() for k in ("patch_path", "regional_path", "cls_path")):
            raise RuntimeError(f"Partial face output at {dest}")
        patch_path, reg_path, cls_path = (Path(row[k]) for k in ("patch_path", "regional_path", "cls_path"))
        temp = patch_path.with_suffix(".tmp.pt"); torch.save(native, temp); os.replace(temp, patch_path)
        temp = reg_path.with_suffix(".tmp.npy"); np.save(temp, regional, allow_pickle=False); os.replace(temp, reg_path)
        temp = cls_path.with_suffix(".tmp.pt"); torch.save(cls, temp); os.replace(temp, cls_path)
        rec = {"schema": SCHEMA + "_face", "status": "complete", "interface_sha256": interface_sha,
               "capture_key": row["capture_key"], "provider": row["provider"], "layout": row["layout"],
               "treatment": row["treatment"], "phase_deg": row["phase_deg"], "slot": row["slot"],
               "source": {"path": row["path"], "sha256": row["sha256"], "rgb_sha256": row["rgb_sha256"]},
               "patch_sha256": sha(patch_path), "regional_sha256": sha(reg_path), "cls_sha256": sha(cls_path),
               "patch_shape": [1, 1089, 4096], "patch_dtype": "bfloat16",
               "regional_shape": [64, 4096], "regional_dtype": "float32",
               "elapsed_seconds": time.monotonic() - began}
        save_new(dest / "receipt.json", rec)
        nnew += 1
        output_bytes += sum(p.stat().st_size for p in (patch_path, reg_path, cls_path, dest / "receipt.json"))
        if nnew % 32 == 0:
            prior.atomic_json(out / "progress.json", {"new_faces": nnew, "skipped_faces": nskip,
                        "last_index": i, "elapsed_seconds": time.monotonic() - started,
                        "input_image_bytes": image_bytes, "output_bytes": output_bytes})
    receipt = {"schema": SCHEMA + "_run", "status": "complete", "interface_sha256": interface_sha,
               "face_count": len(rows),
               "new_faces": nnew, "skipped_faces": nskip, "reused_faces": interface["reused_count"],
               "elapsed_seconds": time.monotonic() - started, "input_image_bytes": image_bytes,
               "output_bytes": output_bytes, "load": load_info, "gpu_admission": gpu_receipt,
               "unchanged_canary_exact": canary_exact,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "peak_vram_bytes": torch.cuda.max_memory_allocated()}
    save_new(out / "run_receipt.json", receipt)
    return {"status": "complete", "new": nnew, "skipped": nskip}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run"))
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-index", type=Path)
    parser.add_argument("--exclude-cached-keys", default="", help="Comma-separated capture keys whose authentic A requires exact reuse")
    args = parser.parse_args()
    cached_keys = {s for s in args.exclude_cached_keys.split(",") if s}
    result = (plan(args.views, args.admission, args.out, args.reuse_index, cached_keys)
              if args.command == "plan" else run(args.views, args.admission, args.out, args.reuse_index, cached_keys))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
