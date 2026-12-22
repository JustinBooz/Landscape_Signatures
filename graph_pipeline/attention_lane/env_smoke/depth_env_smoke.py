#!/usr/bin/env python
"""MoGe-3 (ViT-L) environment smoke on quick-look 518 crops. MoGe-3 is the only depth model in the attention lane.

User, 2026-09-21 (v2/DECISIONS.md): "moge-2 isn't a good basis for comparison because moge-3 is a high improvement";
"run it next to the aim and vjepa2 fits" (GPU 1, the RTX 4090, beside the running fits); "ok, get rid of apple depth pro
in that case and focus on moge-3". Depth Pro is removed (env_smoke/REMOVED_depth_pro.txt).

This is an environment smoke test, not an instrument: it checks that the model loads and gives sane outputs, and it
records timings, memory and output conventions. It selects nothing and gates nothing.

Env:     /media/jubooz/DISK_2/conda_envs/depth_metric  (python 3.11, torch 2.11.0+cu128, triton 3.6.0, flex_gemm 1.0.0)
Weights: Ruicheng/moge-3-vitl @ 184008f8 in HF_HOME=/media/jubooz/DISK_2/hf_cache (symlink in /media/jubooz/DISK_2/weights/moge3/)
Code:    /media/jubooz/DISK_2/depth_metric_src/MoGe @ 74fbce05 (editable), FlexGEMM @ b2fadb29 (Triton kernels only; no CUDA ext)

Inference call = the published one (docs/eval.md, baselines/moge.py): model.infer(image, resolution_level=9 -> num_tokens
3600, refine_steps=3, use_fp16=<flag>, fov_x=None|given). Weights stay fp32; use_fp16 is autocast (the official CLI does
not call model.half() for v3). The published evaluation runs without --fp16, so fp32 is run beside fp16 as a reference.

GPU mode (one process, model loaded once), per frame:
  est_fp16_r3     own FOV estimate, fp16 autocast, 3 refinement steps (the first call of the process: includes Triton JIT)
  given_fp16_r3   fov_x given (only when the crop's horizontal FOV is known from the source geometry)
  est_fp32_r3     reference: the published evaluation precision
  est_fp16_r0     refinement skipped (the FlexGEMM/Triton-free path; what a CPU run can do)
  then a steady-state timing loop and a batch-throughput probe.
CPU mode: est_r0, given_r0 (fp32) and a refine probe (refine_steps=3) that records the failure; the flex_gemm import needs
a GPU-name lookup, shimmed for the import only.

Usage:
  GPU: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 nice -n 10 $ENV/bin/python depth_env_smoke.py --device cuda
  CPU: CUDA_VISIBLE_DEVICES= nice -n 10 $ENV/bin/python depth_env_smoke.py --device cpu --frames 19
(the cache env vars in run_depth_env_smoke.sh keep every cache on DISK_2)
"""
import argparse
import io
import json
import math
import os
import resource
import subprocess
import sys
import threading
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GP = os.path.dirname(os.path.dirname(HERE))
QL = os.path.join(GP, "outputs_v2_vitl", "attention_lane", "quicklook")
MOGE_REPO, MOGE_REV = "Ruicheng/moge-3-vitl", "184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be"
CKPT = f"/media/jubooz/DISK_2/hf_cache/hub/models--Ruicheng--moge-3-vitl/snapshots/{MOGE_REV}/model.pt"
CKPT_SHA256 = "9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925"
MOGE_SRC = "/media/jubooz/DISK_2/depth_metric_src/MoGe"
FG_SRC = "/media/jubooz/DISK_2/depth_metric_src/FlexGEMM"
CROP = 518
RSS_CAP_GB = 12.0
VRAM_CAP_GB = 7.0                     # hard per-process cap on the shared 4090 (the AIM fit holds ~8.6 GB)
MIN_FREE_GB = 10.0                    # refuse to start below this much free memory on the card
EXPECTED_GPU = "4090"


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def rss_watchdog(cap_gb):
    def loop():
        while True:
            if rss_gb() > cap_gb:
                sys.stderr.write(f"[smoke] RSS {rss_gb():.1f} GB > cap {cap_gb} GB -> abort\n")
                sys.stderr.flush()
                os._exit(99)
            time.sleep(0.2)
    threading.Thread(target=loop, daemon=True).start()


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception as e:                                                   # noqa: BLE001
        return f"? ({e})"


def nvsmi(idx="1"):
    try:
        return subprocess.check_output(
            ["nvidia-smi", "-i", idx, "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], text=True).strip()
    except Exception as e:                                                   # noqa: BLE001
        return f"? ({e})"


# ------------------------------------------------------------------------------------------------ frame geometry
def frame_geometry(n):
    """Horizontal FOV of the 518 crop, from the source's rendering and the stream's crop geometry.
    google / mapillary_pano / mapillary_pano_ch 'fovNN__' frames are rectilinear faces rendered by
    scripts/archive_ingestion/reproject_fix.py: Equi2Pers(height=518, width=518, fov_x=NN) at pitch 0, roll 0.
    The stream's decode (quicklook.crop_geometry): shortest edge -> 518 (bicubic), centre crop 518.
    Pinhole: f_px = (w/2)/tan(fov_face/2); after the resize f2 = f_px*sc; crop HFOV = 2*atan(259/f2).
    apple fov_capped carries a per-frame fov_deg in its tar meta, not read here (None); other sources: unknown."""
    from PIL import Image
    photos = json.load(open(os.path.join(QL, "photos.json")))
    meta = json.load(open(os.path.join(QL, "maps", f"{n}.json")))
    assert photos[n]["uid"] == meta["uid"], (photos[n]["uid"], meta["uid"])  # photos.json order == map index
    stem, source = photos[n]["stem"], photos[n]["source"]
    z = np.load(os.path.join(QL, "maps", f"{n}.npz"))
    crop = z["crop518"]
    im = Image.open(io.BytesIO(z["jpeg"].tobytes())).convert("RGB")
    w, h = im.size
    sc = CROP / min(w, h)
    w2, h2 = max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)
    rec = {"frame": n, "uid": meta["uid"], "stem": stem, "source": source, "stored_jpeg_wh": [w, h],
           "resized_wh": [w2, h2], "crop_offset_xy": [(w2 - CROP) // 2, (h2 - CROP) // 2]}
    if (w, h) == (CROP, CROP):
        rec["crop_equals_stored_jpeg_maxabs"] = int(np.abs(np.asarray(im, dtype=np.int16) - crop.astype(np.int16)).max())
    face_fov = None
    for pre, fv in (("fov90__", 90.0), ("fov72__", 72.0)):
        if stem.startswith(pre) and source in ("google", "mapillary_pano", "mapillary_pano_ch"):
            face_fov = fv
    rec["face_fov_x_deg"] = face_fov
    if face_fov is None:
        rec["crop_fov_x_deg"] = None
        rec["fov_note"] = "no known FOV for this source/variant"
    else:
        f2 = (w / 2) / math.tan(math.radians(face_fov / 2)) * sc
        rec["crop_fov_x_deg"] = 2 * math.degrees(math.atan((CROP / 2) / f2))
        rec["crop_f_px"] = f2
        rec["fov_note"] = (f"Equi2Pers {w}x{h} fov_x={face_fov:g} pitch 0 roll 0; the stream's crop keeps the whole face"
                           if (w, h) == (CROP, CROP) else f"Equi2Pers face fov_x={face_fov:g}, resized and centre-cropped")
    return crop, rec


# ------------------------------------------------------------------------------------------------ summaries
def pct(v, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    q = np.percentile(v, qs)
    return {f"p{k:02d}" if k not in (0, 100) else ("min" if k == 0 else "max"): round(float(x), 3) for k, x in zip(qs, q)}


def summarize(out, crop):
    """Everything the task asks to see: keys/shapes, FOV, depth range, mask share and where it falls, normals."""
    from scipy import ndimage
    r = {"out_keys_shapes_dtypes": {k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in out.items()
                                    if hasattr(v, "shape")}}
    depth = out["depth"].float().cpu().numpy()
    mask = out["mask"].cpu().numpy().astype(bool)
    K = out["intrinsics"].float().cpu().numpy()
    H, W = depth.shape
    r["intrinsics_norm"] = np.round(K, 5).tolist()
    r["fov_x_deg"] = round(float(2 * np.degrees(np.arctan(0.5 / K[0, 0]))), 3)
    r["fov_y_deg"] = round(float(2 * np.degrees(np.arctan(0.5 / K[1, 1]))), 3)
    inv = ~mask
    r["mask_frac_invalid"] = round(float(inv.mean()), 4)
    r["depth_is_inf_exactly_on_invalid"] = bool(np.array_equal(np.isinf(depth), inv))
    v = depth[mask]
    r["depth_m_valid"] = pct(v) if v.size else None
    if v.size:
        r["depth_valid_share_by_band_m"] = {"<24": round(float((v < 24).mean()), 4),
                                            "24-37.5": round(float(((v >= 24) & (v <= 37.5)).mean()), 4),
                                            ">37.5": round(float((v > 37.5).mean()), 4),
                                            ">100": round(float((v > 100).mean()), 4)}
    # where the invalid mask falls
    bands = np.array_split(np.arange(H), 6)
    r["invalid_share_by_row_sixth_top_to_bottom"] = [round(float(inv[b].mean()), 3) for b in bands]
    rows_inv = inv.mean(axis=1)
    below = np.nonzero(rows_inv > 0.5)[0]
    r["lowest_row_with_majority_invalid"] = int(below.max()) if below.size else None
    r["horizon_row_if_pitch0"] = (H - 1) / 2
    if inv.any():
        lab, nlab = ndimage.label(inv)
        top_ids = np.unique(lab[0][lab[0] > 0])
        r["invalid_components"] = int(nlab)
        r["invalid_share_in_components_touching_top_edge"] = round(float(np.isin(lab, top_ids).sum() / inv.sum()), 4)
        rgb = crop.reshape(-1, 3).astype(np.float64)
        iv, vv = rgb[inv.ravel()], rgb[mask.ravel()]
        blue = lambda a: float(((a[:, 2] > a[:, 0]) & (a[:, 2] >= a[:, 1])).mean())   # noqa: E731
        r["invalid_px_colour"] = {"mean_rgb": np.round(iv.mean(0), 1).tolist(), "blue_dominant_share": round(blue(iv), 3),
                                  "mean_brightness": round(float(iv.mean()), 1)}
        r["valid_px_colour"] = {"mean_rgb": np.round(vv.mean(0), 1).tolist(), "blue_dominant_share": round(blue(vv), 3),
                                "mean_brightness": round(float(vv.mean()), 1)}
    # normals: OpenCV camera frame (README: x right, y down, z forward)
    if "normal" in out:
        nrm = out["normal"].float().cpu().numpy()
        nn_ = np.linalg.norm(nrm[mask], axis=-1)
        r["normal_unit_norm_valid_minmax"] = [round(float(nn_.min()), 4), round(float(nn_.max()), 4)]
        r["normal_zero_on_invalid"] = bool(np.allclose(nrm[inv], 0)) if inv.any() else None
        nv = nrm[mask]
        r["normal_share_valid"] = {"up_facing(ny<-0.7)": round(float((nv[:, 1] < -0.7).mean()), 4),
                                   "down_facing(ny>0.7)": round(float((nv[:, 1] > 0.7).mean()), 4),
                                   "towards_viewer(nz<-0.7)": round(float((nv[:, 2] < -0.7).mean()), 4),
                                   "away_from_viewer(nz>0.7)": round(float((nv[:, 2] > 0.7).mean()), 4),
                                   "sideways(|nx|>0.7)": round(float((np.abs(nv[:, 0]) > 0.7).mean()), 4)}
        bot = np.zeros_like(mask)
        bot[int(H * 0.85):] = True
        sel = mask & bot
        if sel.any():
            m = nrm[sel].mean(0)
            r["mean_normal_bottom15pct_rows_valid"] = np.round(m / np.linalg.norm(m), 4).tolist()
        # independent orientation check: normals from the point map's own gradients, oriented to face the camera
        P = out["points"].float().cpu().numpy()
        dxp, dyp = P[:-1, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, :-1]
        ng = np.cross(dyp, dxp)                                             # faces the camera for a fronto-parallel plane
        ng /= np.linalg.norm(ng, axis=-1, keepdims=True) + 1e-12
        ok = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & np.isfinite(ng).all(-1)
        cosang = np.clip((ng[ok] * nrm[:-1, :-1][ok]).sum(-1), -1, 1)
        ang = np.degrees(np.arccos(cosang))
        r["angle_pred_normal_vs_pointmap_normal_deg"] = {"median": round(float(np.median(ang)), 2),
                                                         "share_under_30": round(float((ang < 30).mean()), 4),
                                                         "share_over_150": round(float((ang > 150).mean()), 4)}
        # ground: up-facing valid pixels in the bottom 20 % rows -> implied camera height and camera tilt
        g = np.zeros_like(mask)
        g[int(H * 0.8):] = True
        gsel = mask & g & (nrm[..., 1] < -0.9)
        if gsel.sum() > 200:
            gn = nrm[gsel].mean(0)
            gn /= np.linalg.norm(gn)
            r["ground_bottom20pct"] = {
                "n_px": int(gsel.sum()),
                "mean_up_normal_cam": np.round(gn, 4).tolist(),
                "pitch_from_normal_deg(+ = camera looks down)": round(float(np.degrees(np.arctan2(-gn[2], -gn[1]))), 2),
                "roll_from_normal_deg": round(float(np.degrees(np.arctan2(gn[0], -gn[1]))), 2),
                "implied_camera_height_m(median y of ground pts)": round(float(np.median(P[gsel][:, 1])), 3),
            }
    return r, depth, mask


def compare(a, b):
    """Depth agreement of two runs on pixels valid in both (log ratio)."""
    da, ma = a
    db, mb = b
    both = ma & mb
    lr = np.abs(np.log(da[both] / db[both]))
    return {"mask_agreement": round(float((ma == mb).mean()), 4), "n_both_valid": int(both.sum()),
            "abs_log_ratio_median": round(float(np.median(lr)), 5), "abs_log_ratio_p95": round(float(np.percentile(lr, 95)), 5),
            "median_ratio_a_over_b": round(float(np.exp(np.median(np.log(da[both] / db[both])))), 5)}


def montage(path, crop, rows, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), 4, figsize=(16, 4.1 * len(rows)), squeeze=False)
    for i, (name, depth, mask, normal) in enumerate(rows):
        ax[i, 0].imshow(crop)
        ax[i, 0].set_title(f"{title}  [{name}]", fontsize=9)
        d = np.where(mask, depth, np.nan)
        im = ax[i, 1].imshow(np.log10(d), cmap="turbo")
        ax[i, 1].set_title("log10 depth (m); masked = white", fontsize=9)
        fig.colorbar(im, ax=ax[i, 1], fraction=0.046)
        ov = crop.astype(np.float64) / 255
        ov[~mask] = 0.4 * ov[~mask] + 0.6 * np.array([1.0, 0.0, 1.0])
        ax[i, 2].imshow(ov)
        ax[i, 2].set_title(f"invalid mask (magenta) {100 * (~mask).mean():.1f} %", fontsize=9)
        ax[i, 3].imshow(np.clip((normal * np.array([1, -1, -1]) + 1) / 2, 0, 1))
        ax[i, 3].set_title("normal (x, -y, -z)->RGB: up=green, towards viewer=blue", fontsize=9)
        for a in ax[i]:
            a.axis("off")
            a.axhline((crop.shape[0] - 1) / 2, color="w", lw=0.5, ls=":")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ model
def import_moge_v3(torch):
    """moge.model.v3 imports flex_gemm, whose import-time Triton autotune setup calls torch.cuda.get_device_name().
    With no visible GPU the import raises 'No CUDA GPUs are available'. Only then are those two torch.cuda functions
    patched for the duration of the import and restored immediately; no installed file is modified."""
    if torch.cuda.is_available():
        from moge.model.v3 import MoGeModel
        return MoGeModel, None
    orig_name, orig_avail = torch.cuda.get_device_name, torch.cuda.is_available
    torch.cuda.get_device_name = lambda *a, **k: "no-gpu-import-shim"
    torch.cuda.is_available = lambda: True
    try:
        from moge.model.v3 import MoGeModel
    finally:
        torch.cuda.get_device_name, torch.cuda.is_available = orig_name, orig_avail
    assert torch.cuda.is_available() is False
    return MoGeModel, "flex_gemm import-time GPU-name lookup shimmed (patched during import only, restored after)"


def load_model(torch, dev, rec):
    t0 = time.perf_counter()
    MoGeModel, shim = import_moge_v3(torch)
    rec["import_s"] = round(time.perf_counter() - t0, 2)
    rec["import_shim"] = shim
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        model = MoGeModel.from_pretrained(CKPT).to(dev).eval()
    rec["load_s"] = round(time.perf_counter() - t0, 2)
    rec["load_warnings"] = [str(w.message)[:300] for w in wl]
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    mk, ck = set(model.state_dict().keys()), set(sd["model"].keys())
    rec["weights_missing"] = sorted(mk - ck)[:10]              # from_pretrained loads strict=False: check it here
    rec["weights_unexpected"] = sorted(ck - mk)[:10]
    rec["n_params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    rec["model_dtype"] = str(model.dtype)
    rec["num_tokens_range"] = list(model.num_tokens_range)
    rec["has_refiner"] = hasattr(model, "refiner")
    rec["refiner_depth_resolution"] = getattr(model, "refiner_depth_resolution", None)
    del sd
    return model


def infer_timed(torch, model, img, kw, dev):
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = model.infer(img, **kw)
    if cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mem = None
    if cuda:
        mem = {"max_allocated_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "max_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
    return out, dt, mem


def main(args):
    import torch
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    rss_watchdog(RSS_CAP_GB)
    dev = torch.device("cuda", 0) if args.device == "cuda" else torch.device(args.device)   # the one visible card
    tag = "gpu" if dev.type == "cuda" else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    import importlib.metadata as md
    vers = {}
    for p in ["torch", "torchvision", "triton", "numpy", "moge", "flex_gemm", "utils3d_moge", "huggingface_hub",
              "opencv-python-headless", "pillow", "scipy", "matplotlib"]:
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    tri = os.environ.get("TRITON_CACHE_DIR")
    res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "env": {"python": sys.executable, "python_version": sys.version.split()[0], "versions": vers,
                   "torch_cuda_build": torch.version.cuda,
                   "commits": {"MoGe": git_head(MOGE_SRC), "FlexGEMM": git_head(FG_SRC)},
                   "weights": {"moge3": f"{MOGE_REPO}@{MOGE_REV}", "ckpt": CKPT, "sha256_recorded": CKPT_SHA256},
                   "env_vars": {k: os.environ.get(k) for k in
                                ["CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "HF_HOME", "TORCH_HOME", "TMPDIR",
                                 "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLEX_GEMM_AUTOTUNE_CACHE_PATH",
                                 "FLEX_GEMM_AUTOTUNE_MODE", "PIP_CACHE_DIR"]},
                   "triton_cache_entries_at_start": len(os.listdir(tri)) if tri and os.path.isdir(tri) else None,
                   "threads": torch.get_num_threads()}}
    if dev.type == "cuda":
        name = torch.cuda.get_device_name(dev)
        free, total = torch.cuda.mem_get_info(dev)
        res["env"]["gpu"] = {"torch_name": name, "free_GB_at_start": round(free / 2**30, 2),
                             "total_GB": round(total / 2**30, 2), "nvidia_smi_idx1_at_start": nvsmi("1")}
        if EXPECTED_GPU not in name:
            sys.exit(f"refusing: visible device is {name!r}, expected the RTX {EXPECTED_GPU} (GPU 1)")
        if free / 2**30 < MIN_FREE_GB:
            sys.exit(f"refusing: only {free / 2**30:.1f} GB free on {name}")
        torch.cuda.set_per_process_memory_fraction(min(1.0, VRAM_CAP_GB * 2**30 / total), dev)
        res["env"]["gpu"]["per_process_cap_GB"] = VRAM_CAP_GB
    print(json.dumps(res["env"], indent=1), flush=True)

    mrec = {}
    model = load_model(torch, dev, mrec)
    res["model"] = mrec
    print("[model]", json.dumps(mrec), flush=True)

    frames = [int(x) for x in args.frames.split(",")]
    geo, crops = {}, {}
    for n in frames:
        crops[n], geo[n] = frame_geometry(n)
    res["frames"] = geo
    print("[frames]", json.dumps(geo, indent=1), flush=True)

    base = {"resolution_level": 9}                      # -> num_tokens 3600 (60x60 base tokens for a square image)
    if dev.type == "cuda":
        cases = [("est_fp16_r3", dict(refine_steps=3, use_fp16=True), False),
                 ("given_fp16_r3", dict(refine_steps=3, use_fp16=True), True),
                 ("est_fp32_r3", dict(refine_steps=3, use_fp16=False), False),
                 ("est_fp16_r0", dict(refine_steps=0, use_fp16=True), False)]
    else:
        cases = [("est_fp32_r0", dict(refine_steps=0, use_fp16=False), False),
                 ("given_fp32_r0", dict(refine_steps=0, use_fp16=False), True),
                 ("refine_probe_fp32_r3", dict(refine_steps=3, use_fp16=False), False)]
    res["cases"] = []
    kept = {}
    call_no = 0
    for n in frames:
        img = torch.tensor(crops[n] / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)
        for name, kw0, given in cases:
            kw = dict(base, **kw0)
            rec = {"frame": n, "case": name}
            if given:
                if geo[n]["crop_fov_x_deg"] is None:
                    rec["skipped"] = "no known FOV for this frame"
                    res["cases"].append(rec)
                    continue
                kw["fov_x"] = float(geo[n]["crop_fov_x_deg"])
            rec["infer_kwargs"] = kw
            call_no += 1
            rec["call_no_in_process"] = call_no
            try:
                out, dt, mem = infer_timed(torch, model, img, kw, dev)
            except Exception as e:                                           # noqa: BLE001
                import traceback
                tb = traceback.extract_tb(e.__traceback__)
                rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
                rec["error_where"] = [f"{os.path.relpath(f.filename, '/media/jubooz/DISK_2')}:{f.lineno} {f.name}"
                                      for f in tb[-4:]]
                res["cases"].append(rec)
                print(json.dumps(rec, indent=1), flush=True)
                continue
            rec["wall_s"] = round(dt, 3)
            rec["vram"] = mem
            s, depth, mask = summarize(out, crops[n])
            rec.update(s)
            kept[(n, name)] = (depth, mask, out["normal"].float().cpu().numpy() if "normal" in out else None)
            npz = os.path.join(args.out_dir, f"{tag}_moge3_{name}_frame{n}.npz")
            np.savez_compressed(npz, depth=depth.astype(np.float32), mask=mask,
                                normal=(kept[(n, name)][2] if kept[(n, name)][2] is not None else np.zeros(1)).astype(np.float16),
                                intrinsics=out["intrinsics"].float().cpu().numpy())
            rec["out_npz"] = npz
            res["cases"].append(rec)
            print(json.dumps(rec, indent=1), flush=True)
        # pairwise comparisons for this frame
        cmp_ = {}
        ref = (n, cases[0][0])
        for other in [c[0] for c in cases[1:]]:
            if (n, other) in kept and ref in kept:
                cmp_[f"{ref[1]}_vs_{other}"] = compare(kept[ref][:2], kept[(n, other)][:2])
        res.setdefault("comparisons", {})[str(n)] = cmp_
        print(f"[compare frame {n}]", json.dumps(cmp_), flush=True)
        rows = [(nm, *kept[(n, nm)]) for nm in [c[0] for c in cases] if (n, nm) in kept and kept[(n, nm)][2] is not None]
        if rows:
            png = os.path.join(args.out_dir, f"{tag}_moge3_montage_frame{n}.png")
            montage(png, crops[n], rows, f"#{n} {geo[n]['source']} {geo[n]['stem']}")
            res.setdefault("montages", []).append(png)

    if dev.type == "cuda" and not args.no_timing:
        tim = {}
        imgs = [torch.tensor(crops[n] / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1) for n in frames]
        for name, kw0 in [("est_fp16_r3", dict(refine_steps=3, use_fp16=True)),
                          ("est_fp16_r0", dict(refine_steps=0, use_fp16=True)),
                          ("est_fp32_r3", dict(refine_steps=3, use_fp16=False))]:
            ts = []
            for rep in range(args.reps):
                for im in imgs:
                    _, dt, _ = infer_timed(torch, model, im, dict(base, **kw0), dev)
                    ts.append(dt)
            tim[f"single_{name}"] = {"n": len(ts), "median_s": round(float(np.median(ts)), 4),
                                     "min_s": round(float(np.min(ts)), 4), "max_s": round(float(np.max(ts)), 4)}
            print(f"[timing] {name}", json.dumps(tim[f'single_{name}']), flush=True)
        for B in (8, 4):
            try:
                xb = torch.stack([imgs[i % len(imgs)] for i in range(B)])
                ts, mem = [], None
                for rep in range(3):
                    _, dt, mem = infer_timed(torch, model, xb, dict(base, refine_steps=3, use_fp16=True), dev)
                    ts.append(dt)
                tim[f"batch{B}_est_fp16_r3"] = {"median_s_per_batch": round(float(np.median(ts)), 4),
                                                "median_s_per_image": round(float(np.median(ts)) / B, 4),
                                                "all_s": [round(t, 3) for t in ts], "vram": mem}
                print(f"[timing] batch {B}", json.dumps(tim[f'batch{B}_est_fp16_r3']), flush=True)
                break
            except Exception as e:                                           # noqa: BLE001  (OOM under the cap, ...)
                tim[f"batch{B}_est_fp16_r3"] = {"error": f"{type(e).__name__} (cap {VRAM_CAP_GB} GB): {str(e)[:200]}"}
                torch.cuda.empty_cache()
        tim["nvidia_smi_idx1_at_end"] = nvsmi("1")
        tim["note"] = ("GPU 1 is shared with the running AIM fit; these are contended timings. FlexGEMM autotune mode is "
                       "'adaptive': untuned first config until a shape bucket is seen 100 times, then a one-off tune.")
        res["timing"] = tim
    if tri and os.path.isdir(tri):
        res["env"]["triton_cache_entries_at_end"] = len(os.listdir(tri))
    res["peak_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dst = os.path.join(args.out_dir, f"smoke_{tag}.json")
    json.dump(res, open(dst, "w"), indent=1)
    print(f"\n[smoke] wrote {dst}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", help="cuda (GPU 1 only: CUDA_DEVICE_ORDER=PCI_BUS_ID "
                                                    "CUDA_VISIBLE_DEVICES=1) | cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--frames", default="19,31")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    if a.device.startswith("cuda"):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            sys.exit("GPU runs only on GPU 1: set CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1")
    main(a)
