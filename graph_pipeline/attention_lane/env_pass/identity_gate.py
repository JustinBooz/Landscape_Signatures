#!/usr/bin/env python
"""Identity gate for the single-read attention-pass environment. CPU ONLY. A check of the environment, not an instrument:
it selects nothing and names nothing.

User rulings 2026-09-21 (v2/DECISIONS.md, entries 20:46 / 20:51 / 20:56): one pass decodes each photo once and feeds the
ViT-L attention graph, DINO.txt and MoGe-3 (num_tokens 1369, refine_steps 0, fp16, else as pinned in
depth_reliability.py); nothing on either GPU during the scene caption backfill; build, certify and smoke on CPU only.

The new env  /media/jubooz/DISK_2/conda_envs/attention_pass  is a clone of depth_metric (MoGe-3's env) plus the four
packages the DINOv3 / dino.txt code needs (see ENV_NOTES.md). This script is run in three envs by run_identity_gate.sh:

  vitl  --tag dinotxt          (dinotxt env)        the reference: dino.txt ViT-L backbone + text-alignment head
  both  --tag attention_pass   (the new env)        ONE process: both models loaded, each photo decoded once and fed to
                                                    the ViT-L tower (+ attention hooks) and, for the MoGe photos, MoGe-3
  moge  --tag depth_metric     (depth_metric env)   MoGe-3 on CPU in the env that produced the stored GPU outputs
  compare                      (any env)            -> env_pass/identity_report.json

ViT-L path = the stream's (scripts/archive_ingestion/extract_vitl_patch_stream.py): _decode (518 crop), Tower._pre
(uint8/255, ImageNet norm, bicubic 518->528), vision tower get_backbone_features + head (Tower.forward), 33 -> 8x8
fractional-area pooling (pool_operator / pool_regions). The model comes from dinotxt_bridge._model() itself; that
function ends in .cuda(), so torch.nn.Module.cuda is a no-op for the duration of that one call only (restored after).
Precision here: CPU fp32, matmul precision 'highest'. The stream ran tf32 on GPU (run_manifest.json), so its sidecar
references differ from a CPU fp32 forward by tf32 rounding plus fp16 storage.

Attention: quicklook.hook on the dino.txt backbone's blocks 11/17/23 (softmax(q k^T) recomputed after RoPE from the
block's own qkv, checked against the fused output), and quicklook.graph_maps on the last-layer raw patch tokens: the
same code as the stored quick look (maps/NN.npz, made in the dinotxt env with the plain backbone).

MoGe-3 path = depth_reliability.load_moge (checkpoint sha256, code commits, strict keys, pinned infer() signature)
with DR_VARIANT=t1369_r0 (the adopted setting), called as run_moge does but without its CUDA calls; fp32 and fp16
(= torch.autocast on CPU; the stored outputs are GPU fp16 autocast). The fp16 call cannot run on CPU (MoGe's
conv_stack.py:170 opens an fp32 autocast region, which CPU autocast does not support, so fp16 activations reach an
fp32 conv bias); the error is recorded per call, and only the fp32 calls are compared.

Arrays (float32 tokens, depth maps) go to WORK on DISK_2 (re-creatable in minutes); small json summaries to env_pass/out/.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(HERE)
GP = os.path.dirname(LANE)
REPO = os.path.dirname(GP)
QL = os.path.join(GP, "outputs_v2_vitl", "attention_lane", "quicklook")
DR_OUT = os.path.join(GP, "outputs_v2_vitl", "attention_lane", "depth_reliability_t1369_r0", "ours")
WORK = "/media/jubooz/DISK_2/tmp/attention_pass_identity"
OUT = os.path.join(HERE, "out")
QL_PHOTOS = (0, 12, 19, 42)                  # apple / flickr / google / mapillary_sequence; all fit-sample frames
MOGE_PHOTOS = (19, 12)                       # google (FOV given, level) and flickr (FOV estimated)
EXTRA_SIDECAR = "/media/jubooz/EXTERNAL_4/v2_patch_vitl/native__corrected-commonscore-000011.vitl.sample8x8_fp16.pt"
N_EXTRA, SEED = 4, 20260921
N_TEXT_TERMS = 2                             # text-encoder identity check: first 2 measured terms x 80 templates
LAYERS = [11, 17, 23]                        # blocks = layers 12 / 18 / 24 (quicklook.LAYERS)
NREG = 4
THREADS = int(os.environ.get("OMP_NUM_THREADS", "6"))
RSS_CAP_GB = 12.0
STREAM_BRIDGE_SHA1 = "5d6f068d0be54643b0dd9368d91a5a024387b215"   # outputs_v2_vitl/run_manifest.json model_shas
STORED_MOGE_CFG_SHA1 = "1afc5df5b99dfa309f585aa3a479500e28eec80f"  # depth_reliability_t1369_r0/ours/*.json
WEIGHT_COPIES = {                            # torch.hub's copies of the snapshot files (file name = the blob sha256)
    "backbone": "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035",
    "head_and_text": "a442d8f52a3a7ad715bf6b7d8117fb3a84d54249389b0a13f6956cd0d2eca4f0"}


def log(*a):
    print(f"[identity-gate {time.strftime('%H:%M:%S')}]", *a, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def sha1_bytes(b):
    return hashlib.sha1(b).hexdigest()


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def cpu_only(torch):
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        sys.exit("CPU only: run with CUDA_VISIBLE_DEVICES= (empty)")
    assert torch.cuda.is_available() is False, "a GPU is visible; refusing"
    torch.set_num_threads(THREADS)
    torch.set_float32_matmul_precision("highest")


def env_record(torch):
    import importlib.metadata as md
    vers = {}
    for p in ("torch", "numpy", "scipy", "pillow", "ftfy", "regex", "pyarrow", "moge", "flex_gemm", "setuptools"):
        try:
            vers[p] = md.version(p)
        except Exception:
            vers[p] = None
    return {"python": sys.executable, "prefix": sys.prefix, "versions": vers, "threads": torch.get_num_threads(),
            "numpy_blas": _numpy_blas(), "torch_config_blas": _torch_blas(torch)}


def _numpy_blas():
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg.get("Build Dependencies", {}).get("blas", {})
        return f"{b.get('name')} {b.get('version')}"
    except Exception as e:
        return f"unknown ({e})"


def _torch_blas(torch):
    s = torch.__config__.show()
    return [ln.strip() for ln in s.splitlines() if "BLAS" in ln or "LAPACK" in ln or "MKL" in ln][:4]


# ------------------------------------------------------------------------------------------------ frames
def stream_module():
    sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
    import extract_vitl_patch_stream as X
    return X


def load_frames(torch):
    """The 4 quick-look photos (stored crop518 + JPEG) and 4 other fit-sample frames from one sidecar; every frame's
    8x8 fp16 references ('aligned', 'raw') come from its own sample sidecar."""
    X = stream_module()
    photos = json.load(open(os.path.join(QL, "photos.json")))
    frames = []
    cache = {}

    def sidecar(p):
        if p not in cache:
            cache[p] = torch.load(p, map_location="cpu", weights_only=False)
        return cache[p]
    for n in QL_PHOTOS:
        p = photos[n]
        z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
        jpeg = z["jpeg"].tobytes()
        _, chw = X._decode((0, jpeg))
        stored = np.ascontiguousarray(z["crop518"].transpose(2, 0, 1))
        sc = sidecar(p["sidecar"])
        pos = sc["uids"].index(p["uid"])
        assert bytes(sc["jpeg"][pos]) == jpeg, f"quick-look JPEG != sidecar JPEG for {p['uid']}"
        frames.append({"id": f"ql{n:02d}", "set": "quicklook", "ql_n": n, "uid": p["uid"], "source": p["source"],
                       "sidecar": p["sidecar"], "chw": chw,
                       "decode_vs_stored_crop518_maxabs": int(np.abs(chw.astype(np.int16) - stored.astype(np.int16)).max()),
                       "ref_aligned": sc["aligned"][pos].float().numpy(), "ref_raw": sc["raw"][pos].float().numpy()})
    ql_uids = {p["uid"] for p in photos}
    sc = sidecar(EXTRA_SIDECAR)
    ok = [i for i, (u, b) in enumerate(zip(sc["uids"], sc["jpeg"])) if b and u not in ql_uids]
    pick = sorted(np.random.default_rng(SEED).choice(ok, N_EXTRA, replace=False).tolist())
    for i in pick:
        _, chw = X._decode((0, bytes(sc["jpeg"][i])))
        frames.append({"id": f"fs{i:04d}", "set": "fit_sample", "uid": sc["uids"][i], "source": "commons",
                       "sidecar": EXTRA_SIDECAR, "chw": chw, "sidecar_pos": i,
                       "ref_aligned": sc["aligned"][i].float().numpy(), "ref_raw": sc["raw"][i].float().numpy()})
    for f in frames:
        assert f["chw"] is not None and f["chw"].shape == (3, 518, 518)
        f["chw_sha1"] = sha1_bytes(f["chw"].tobytes())
    return frames


# ------------------------------------------------------------------------------------------------ ViT-L + dino.txt
def load_vitl(torch):
    """dinotxt_bridge._model() as the stream loads it; its closing .cuda() is a no-op during this call only."""
    sys.path.insert(0, GP)
    import dinotxt_bridge as B
    orig = torch.nn.Module.cuda
    torch.nn.Module.cuda = lambda self, *a, **k: self
    try:
        t0 = time.perf_counter()
        model, tok, meta = B._model()
        dt = time.perf_counter() - t0
    finally:
        torch.nn.Module.cuda = orig
    assert all(p.device.type == "cpu" for p in model.parameters())
    vm = model.visual_model
    assert vm.use_class_token and vm.use_patch_tokens and vm.patch_tokens_pooler_type == "mean"
    assert int(vm.num_register_tokens) == NREG and len(vm.backbone.blocks) == 24
    meta = dict(meta, load_s=round(dt, 1), bridge_file_sha1=sha1_file(B.__file__),
                stream_bridge_sha1=STREAM_BRIDGE_SHA1, cuda_noop_during_model_call=True,
                torch_hub_dir=torch.hub.get_dir(), n_params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 1))
    meta["bridge_equals_stream"] = meta["bridge_file_sha1"] == STREAM_BRIDGE_SHA1
    return model, tok, meta


def weight_copy_check(torch):
    """torch.hub loads the dino.txt weights from its own copies (named by sha256); check they are intact."""
    d = os.path.join(torch.hub.get_dir(), "checkpoints")
    out = {}
    for k, name in WEIGHT_COPIES.items():
        p = os.path.join(d, name)
        if not os.path.exists(p):
            out[k] = {"path": p, "exists": False}
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        out[k] = {"path": p, "exists": True, "sha256_matches_name": h.hexdigest() == name}
    return out


class VitL:
    def __init__(self, torch, model):
        X = stream_module()
        sys.path.insert(0, GP)
        from ws3d_causal_ablation import IMAGENET_MEAN, IMAGENET_STD
        sys.path.insert(0, LANE)
        import quicklook as QLm
        self.torch, self.model, self.X, self.QL = torch, model, X, QLm
        self.vm = model.visual_model
        self.P_patch = int(self.vm.backbone.patch_size)
        self.mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1))
        self.std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1))
        self.P = torch.from_numpy(X.pool_operator())                     # (64, 1089) f32
        for li in LAYERS:
            QLm.hook(self.vm.backbone.blocks[li].attn, li, torch)
        self.checked = None

    def _pre(self, x_u8):                                               # Tower._pre, without .cuda()
        F = self.torch.nn.functional
        x = x_u8.float().div_(255.0)
        x = (x - self.mean) / self.std
        H, W = x.shape[-2:]
        nH, nW = -(-H // self.P_patch) * self.P_patch, -(-W // self.P_patch) * self.P_patch
        if (H, W) != (nH, nW):
            x = F.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False)
        return x

    def forward(self, chw):
        torch = self.torch
        x = self._pre(torch.from_numpy(np.ascontiguousarray(chw))[None])
        self.QL.CAP.clear()
        t0 = time.perf_counter()
        with torch.no_grad():
            cls_raw, pt_raw, reg = self.vm.get_backbone_features(x)
            image_tokens = self.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1))
            proj_cls = image_tokens[:, 0]
            pt_al = image_tokens[:, NREG + 1:]
        dt = time.perf_counter() - t0
        cap = {li: (self.QL.CAP[li]["cls"].numpy().copy(), float(self.QL.CAP[li]["rel_err"])) for li in LAYERS}
        if self.checked is None:                                        # Tower.forward's identity self-check
            with torch.no_grad():
                g_ref, pt_ref, raw_ref = self.model.encode_image_with_patch_tokens(x)
            g_here = torch.cat([proj_cls, pt_al.mean(1)], dim=-1)
            self.checked = {}
            for a, b, nm in ((g_ref, g_here, "global"), (pt_ref, pt_al, "aligned"), (raw_ref, pt_raw, "raw")):
                err = (a.float() - b.float()).abs().max().item()
                assert err <= 1e-3 * (a.float().abs().max().item() + 1e-6), \
                    f"forward decomposition != encode_image_with_patch_tokens ({nm}: {err})"   # Tower's rule
                self.checked[nm] = float(err)
        out = {"pt_raw": pt_raw[0].float().numpy(), "pt_al": pt_al[0].float().numpy(),
               "global": torch.cat([proj_cls.float(), pt_al.float().mean(1)], dim=-1)[0].numpy(),
               "cls_raw": cls_raw[0].float().numpy(),
               "regions_al": self.X.pool_regions(pt_al.float(), self.P)[0].numpy(),
               "regions_raw": self.X.pool_regions(pt_raw.float(), self.P)[0].numpy()}
        for li in LAYERS:
            row, err = cap[li]
            assert err < 1e-4, (li, err)
            out[f"cls_L{li + 1}"] = row[:, 1 + NREG:].reshape(16, 33, 33).astype(np.float32)
            out[f"regshare_L{li + 1}"] = row[:, 1:1 + NREG].sum(-1).astype(np.float32)
            out[f"attn_rel_err_L{li + 1}"] = np.float64(err)
        u, groups = self.QL.graph_maps(out["pt_raw"].astype(np.float64))
        out["graph_u"], out["graph_groups"] = u.astype(np.float32), groups
        out["t_vitl_s"] = np.float64(dt)
        return out


def cos_rows(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)


def vs_sidecar(o, f):
    r = {}
    for k, ref in (("aligned", f["ref_aligned"]), ("raw", f["ref_raw"])):
        c = cos_rows(o["regions_al" if k == "aligned" else "regions_raw"], ref)
        r[k] = {"cos_min": round(float(c.min()), 6), "cos_median": round(float(np.median(c)), 6),
                "rel_maxabs": round(float(np.abs(o["regions_al" if k == "aligned" else "regions_raw"] - ref).max()
                                          / (np.abs(ref).max() + 1e-12)), 6)}
    return r


# ------------------------------------------------------------------------------------------------ MoGe-3
def import_dr():
    os.environ["DR_VARIANT"] = "t1369_r0"
    sys.path.insert(0, LANE)
    import depth_reliability as DR
    assert DR.MOGE_CFG["infer_kwargs"]["num_tokens"] == 1369 and DR.MOGE_CFG["infer_kwargs"]["refine_steps"] == 0
    return DR


def load_moge(torch, DR):
    t0 = time.perf_counter()
    model, rec = DR.load_moge(torch, torch.device("cpu"))
    rec["load_total_s"] = round(time.perf_counter() - t0, 1)
    rec["moge_cfg_sha1"] = DR.MOGE_SHA1
    rec["moge_cfg_sha1_equals_stored"] = DR.MOGE_SHA1 == STORED_MOGE_CFG_SHA1
    return model, rec


def moge_cpu(torch, DR, model, chw, fov_x, use_fp16):
    """depth_reliability.run_moge without its CUDA synchronise / memory calls; use_fp16 the only change (fp32 run)."""
    assert chw.dtype == np.uint8 and chw.shape == (3, 518, 518)
    x = torch.from_numpy(np.ascontiguousarray(chw)).float().div(255.0)
    kw = dict(DR.MOGE_CFG["infer_kwargs"])
    kw["fov_x"] = None if fov_x is None else float(fov_x)
    kw["use_fp16"] = bool(use_fp16)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.infer(x, **kw)
    dt = time.perf_counter() - t0
    r = {k: out[k].float().cpu().numpy() for k in ("depth", "normal", "points", "intrinsics")}
    r["mask"] = out["mask"].cpu().numpy().astype(bool)
    r["depth"] = np.where(r["mask"], r["depth"], np.inf)
    return r, {"fov_x_in": kw["fov_x"], "fov_x_out_deg": round(DR.fov_from_K(r["intrinsics"]), 4),
               "t_s": round(dt, 3), "use_fp16": bool(use_fp16)}


def moge_photo_runs(n):
    j = json.load(open(os.path.join(DR_OUT, f"{n:02d}.json")))
    runs = {"est": None}
    if "given" in j["runs"]:
        runs["given"] = j["runs"]["given"]["fov_x_in"]
    return runs, j["primary_run"], j["moge_cfg_sha1"]


def moge_photo_chw(X, n):
    z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
    _, chw = X._decode((0, z["jpeg"].tobytes()))
    return chw


# ------------------------------------------------------------------------------------------------ subcommands
def run(args):
    import torch
    cpu_only(torch)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    rec = {"tag": args.tag, "mode": args.cmd, "env": env_record(torch), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "code_sha1": sha1_file(os.path.abspath(__file__))}
    arrs = {}
    do_vitl, do_moge = args.cmd in ("vitl", "both"), args.cmd in ("moge", "both")
    X = stream_module()
    frames = load_frames(torch) if do_vitl else []
    rec["rss_after_frames_GB"] = round(rss_gb(), 2)
    if do_vitl:
        model, _tok, meta = load_vitl(torch)
        rec["vitl_model"] = meta
        rec["weight_copies"] = weight_copy_check(torch)
        tower = VitL(torch, model)
        rec["rss_after_vitl_load_GB"] = round(rss_gb(), 2)
    if do_moge:
        DR = import_dr()
        moge, mrec = load_moge(torch, DR)
        rec["moge_model"] = mrec
        rec["rss_after_moge_load_GB"] = round(rss_gb(), 2)
    if rss_gb() > RSS_CAP_GB:
        sys.exit(f"RSS {rss_gb():.1f} GB over the {RSS_CAP_GB} GB cap")
    rec["frames"] = []
    for f in frames:
        o = tower.forward(f["chw"])
        fr = {k: f[k] for k in ("id", "set", "uid", "source", "sidecar", "chw_sha1")}
        if "decode_vs_stored_crop518_maxabs" in f:
            fr["decode_vs_stored_crop518_maxabs"] = f["decode_vs_stored_crop518_maxabs"]
        fr["vs_sidecar"] = vs_sidecar(o, f)
        fr["t_vitl_s"] = round(float(o["t_vitl_s"]), 3)
        fr["attn_rel_err"] = {f"L{li + 1}": float(o[f"attn_rel_err_L{li + 1}"]) for li in LAYERS}
        fr["cls_to_registers_head_mean"] = {f"L{li + 1}": round(float(o[f"regshare_L{li + 1}"].mean()), 4) for li in LAYERS}
        for k, v in o.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1:
                arrs[f"{f['id']}/{k}"] = v
        # the single read: a MoGe photo is fed to MoGe-3 from the SAME decoded array the tower just used
        if do_moge and f.get("ql_n") in MOGE_PHOTOS:
            fr["moge_from_same_decoded_array"] = True
        rec["frames"].append(fr)
        log(f"vitl {f['id']:<8} aligned cos_min {fr['vs_sidecar']['aligned']['cos_min']:.6f}  raw cos_min "
            f"{fr['vs_sidecar']['raw']['cos_min']:.6f}  {fr['t_vitl_s']}s  rss {rss_gb():.1f} GB")
    if do_vitl:
        rec["decomposition_check_maxabs"] = tower.checked
        # text side (tokenizer = ftfy + regex, text encoder): the bridge's own measured_vocabulary() and Meta's templates
        # (meta_templates(), parsed from the notebook) -- existing instrument text, nothing new; identity check only
        import dinotxt_bridge as Bm
        terms = Bm.measured_vocabulary()[:N_TEXT_TERMS]
        templates = Bm.meta_templates()
        texts = [tp.format(t) for t in terms for tp in templates]
        t0 = time.perf_counter()
        with torch.no_grad():
            toks = _tok.tokenize(texts)
            E = model.encode_text(toks).float().numpy()
        rec["text"] = {"terms": terms, "n_templates": len(templates), "n_texts": len(texts),
                       "tokens_sha1": sha1_bytes(toks.numpy().tobytes()), "t_s": round(time.perf_counter() - t0, 2)}
        arrs["text/E"] = E
        log(f"text: {len(texts)} texts encoded in {rec['text']['t_s']}s")
    if do_moge:
        rec["moge"] = []
        by_ql = {f.get("ql_n"): f for f in frames}
        for n in MOGE_PHOTOS:
            chw = by_ql[n]["chw"] if n in by_ql else moge_photo_chw(X, n)
            runs, primary, stored_sha = moge_photo_runs(n)
            for prec in args.precisions.split(","):
                for name, fov in runs.items():
                    try:
                        r, m = moge_cpu(torch, DR, moge, chw, fov, prec == "fp16")
                    except Exception as e:                      # recorded, not hidden (e.g. an op without CPU fp16)
                        rec["moge"].append({"photo": n, "run": name, "precision": prec,
                                            "error": f"{type(e).__name__}: {str(e)[:300]}"})
                        log(f"moge {n:02d} {name} {prec} FAILED: {type(e).__name__}: {str(e)[:200]}")
                        continue
                    m.update({"photo": n, "run": name, "precision": prec, "primary": name == primary,
                              "stored_moge_cfg_sha1": stored_sha, "chw_sha1": sha1_bytes(chw.tobytes()),
                              "fed_same_decoded_array_as_vitl": n in by_ql})
                    rec["moge"].append(m)
                    key = f"moge{n:02d}_{name}_{prec}"
                    arrs[f"{key}/depth"] = r["depth"].astype(np.float32)
                    arrs[f"{key}/mask"] = r["mask"]
                    arrs[f"{key}/normal"] = r["normal"].astype(np.float32)
                    log(f"moge {n:02d} {name:<5} {prec}  fov_out {m['fov_x_out_deg']}  {m['t_s']}s  rss {rss_gb():.1f} GB")
    rec["peak_rss_GB"] = round(rss_gb(), 2)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    np.savez(os.path.join(WORK, f"{args.cmd}_{args.tag}.npz"), **arrs)
    with open(os.path.join(OUT, f"{args.cmd}_{args.tag}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    log(f"wrote {args.cmd}_{args.tag}: peak RSS {rec['peak_rss_GB']} GB")


def _maxabs(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def compare(args):
    sys.path.insert(0, LANE)
    import depth_reliability as DR0                     # pool33 / call3 only (no model)
    A = dict(np.load(os.path.join(WORK, "vitl_dinotxt.npz")))
    Bz = dict(np.load(os.path.join(WORK, "both_attention_pass.npz")))
    Mz = dict(np.load(os.path.join(WORK, "moge_depth_metric.npz")))
    ja = json.load(open(os.path.join(OUT, "vitl_dinotxt.json")))
    jb = json.load(open(os.path.join(OUT, "both_attention_pass.json")))
    jm = json.load(open(os.path.join(OUT, "moge_depth_metric.json")))
    rep = {"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "cpu_only": True, "code_sha1": sha1_file(os.path.abspath(__file__)),
           "steps_ran_this_code": all(j.get("code_sha1") == sha1_file(os.path.abspath(__file__)) for j in (ja, jb, jm)),
           "envs": {"dinotxt": ja["env"], "attention_pass": jb["env"], "depth_metric": jm["env"]},
           "vitl": {"frames": []}, "attention": {"frames": []}, "moge": {"runs": []}}
    # (1) ViT-L + dino.txt head: new env vs dinotxt env, and both vs the stream's sidecar references
    fa = {f["id"]: f for f in ja["frames"]}
    for fb in jb["frames"]:
        i = fb["id"]
        f = fa[i]
        row = {"id": i, "set": fb["set"], "source": fb["source"], "uid": fb["uid"],
               "decode_identical_across_envs": f["chw_sha1"] == fb["chw_sha1"],
               "decode_vs_stored_crop518_maxabs": fb.get("decode_vs_stored_crop518_maxabs"),
               "sidecar_new_env": fb["vs_sidecar"], "sidecar_dinotxt_env": f["vs_sidecar"],
               "between_envs_maxabs": {k: _maxabs(A[f"{i}/{k}"], Bz[f"{i}/{k}"])
                                       for k in ("pt_raw", "pt_al", "global", "cls_raw", "regions_al", "regions_raw")},
               "between_envs_bitwise_equal": {k: bool(np.array_equal(A[f"{i}/{k}"], Bz[f"{i}/{k}"]))
                                              for k in ("pt_raw", "pt_al", "global", "cls_raw")},
               "raw_patch_token_absmax": float(np.abs(A[f"{i}/pt_raw"]).max())}
        rep["vitl"]["frames"].append(row)
        # attention maps + patch graph: envs vs each other and vs the stored quick look (dinotxt env, plain backbone)
        at = {"id": i, "between_envs_cls_maxabs": {f"L{li + 1}": _maxabs(A[f"{i}/cls_L{li + 1}"], Bz[f"{i}/cls_L{li + 1}"])
                                                   for li in LAYERS},
              "between_envs_graph_groups_equal_share": float((A[f"{i}/graph_groups"] == Bz[f"{i}/graph_groups"]).mean()),
              "between_envs_graph_u_maxabs": _maxabs(A[f"{i}/graph_u"], Bz[f"{i}/graph_u"]),
              "cls_to_registers_L24_new_env": fb["cls_to_registers_head_mean"]["L24"]}
        if fb["set"] == "quicklook":
            z = np.load(os.path.join(QL, "maps", f"{int(i[2:]):02d}.npz"))
            at["vs_stored_quicklook"] = {
                "cls_maxabs_new_env": {f"L{li + 1}": _maxabs(z[f"cls_L{li + 1}"].astype(np.float32), Bz[f"{i}/cls_L{li + 1}"])
                                       for li in LAYERS},
                "cls_stored_dtype": "float16 (so up to ~5e-4 relative rounding is storage)",
                "cls_equal_after_fp16_rounding_new_env": {
                    f"L{li + 1}": bool(np.array_equal(Bz[f"{i}/cls_L{li + 1}"].astype(np.float16), z[f"cls_L{li + 1}"]))
                    for li in LAYERS},
                "graph_groups_equal_share_new_env": float((z["graph_groups"] == Bz[f"{i}/graph_groups"]).mean()),
                "graph_groups_equal_share_dinotxt_env": float((z["graph_groups"] == A[f"{i}/graph_groups"]).mean()),
                "graph_u_maxabs_new_env": _maxabs(z["graph_u"], Bz[f"{i}/graph_u"]),
                "graph_u_maxabs_dinotxt_env": _maxabs(z["graph_u"], A[f"{i}/graph_u"])}
        rep["attention"]["frames"].append(at)
    fr = rep["vitl"]["frames"]
    rep["vitl"]["summary"] = {
        "n_frames": len(fr),
        "sidecar_aligned_cos_min_new_env": min(r["sidecar_new_env"]["aligned"]["cos_min"] for r in fr),
        "sidecar_raw_cos_min_new_env": min(r["sidecar_new_env"]["raw"]["cos_min"] for r in fr),
        "sidecar_aligned_cos_min_dinotxt_env": min(r["sidecar_dinotxt_env"]["aligned"]["cos_min"] for r in fr),
        "sidecar_raw_cos_min_dinotxt_env": min(r["sidecar_dinotxt_env"]["raw"]["cos_min"] for r in fr),
        "gate_cos_ge_0.999": all(min(r["sidecar_new_env"][k]["cos_min"] for k in ("aligned", "raw")) >= 0.999 for r in fr),
        "raw_patch_tokens_maxabs_between_envs": max(r["between_envs_maxabs"]["pt_raw"] for r in fr),
        "aligned_patch_tokens_maxabs_between_envs": max(r["between_envs_maxabs"]["pt_al"] for r in fr),
        "all_tokens_bitwise_equal_between_envs": all(all(r["between_envs_bitwise_equal"].values()) for r in fr),
        "decode_identical_across_envs": all(r["decode_identical_across_envs"] for r in fr),
        "decomposition_check_maxabs_new_env": jb.get("decomposition_check_maxabs"),
        "vitl_s_per_frame_new_env_median": float(np.median([f["t_vitl_s"] for f in jb["frames"]])),
        "model_new_env": jb["vitl_model"], "weight_copies": jb["weight_copies"]}
    rep["text"] = {"terms": jb["text"]["terms"], "n_texts": jb["text"]["n_texts"],
                   "tokens_identical": ja["text"]["tokens_sha1"] == jb["text"]["tokens_sha1"],
                   "text_embeddings_bitwise_equal": bool(np.array_equal(A["text/E"], Bz["text/E"])),
                   "text_embeddings_maxabs": _maxabs(A["text/E"], Bz["text/E"]),
                   "t_s_new_env": jb["text"]["t_s"], "t_s_dinotxt_env": ja["text"]["t_s"]}
    # (2) MoGe-3 at t1369_r0: CPU (new env / depth_metric env) vs the stored GPU fp16 outputs, and the two envs vs each other
    for m in jb["moge"]:
        n, name, prec = m["photo"], m["run"], m["precision"]
        if "error" in m:
            rep["moge"]["runs"].append(m)
            continue
        key = f"moge{n:02d}_{name}_{prec}"
        z = np.load(os.path.join(DR_OUT, f"{n:02d}.npz"))
        gd = z[f"depth_{name}"]
        cd = Bz[f"{key}/depth"]
        cm = Bz[f"{key}/mask"]
        gm = np.isfinite(gd)
        both = gm & cm
        lr = np.abs(np.log(cd[both] / gd[both]))
        pc, _ = DR0.pool33(cd, cm, np.inf)
        row = {"photo": n, "run": name, "precision_cpu": prec, "stored": "GPU (RTX 5090) fp16 autocast, same config sha1",
               "primary": m["primary"], "t_cpu_s": m["t_s"], "fov_out_cpu": m["fov_x_out_deg"],
               "mask_agreement": round(float((cm == gm).mean()), 5),
               "depth_abs_log_ratio_median": round(float(np.median(lr)), 5),
               "depth_abs_log_ratio_p95": round(float(np.percentile(lr, 95)), 5),
               "depth_abs_log_ratio_max": round(float(lr.max()), 4),
               "depth_rel_diff_median_pct": round(100 * float(np.median(np.abs(cd[both] / gd[both] - 1))), 3),
               "patch33_zone_call_k1.25_agreement": round(float((DR0.call3(pc, 1.25) == z[f"call_k1.25_{name}"]).mean()), 5),
               "patch33_zone_call_k1.25_n_changed": int((DR0.call3(pc, 1.25) != z[f"call_k1.25_{name}"]).sum())}
        if m["primary"]:
            gn = z["normal_primary"].astype(np.float64)
            cn = Bz[f"{key}/normal"].astype(np.float64)
            b2 = both & (np.linalg.norm(gn, axis=-1) > 0.5)
            cosn = np.clip((gn[b2] * cn[b2]).sum(-1) / (np.linalg.norm(gn[b2], axis=-1) * np.linalg.norm(cn[b2], axis=-1)), -1, 1)
            ang = np.degrees(np.arccos(cosn))
            row["normal_angle_deg_median"] = round(float(np.median(ang)), 3)
            row["normal_angle_deg_p95"] = round(float(np.percentile(ang, 95)), 3)
        stored_json = json.load(open(os.path.join(DR_OUT, f"{n:02d}.json")))
        row["fov_out_gpu"] = stored_json["runs"][name]["fov_x_out_deg"]
        dm = f"{key}"
        if f"{dm}/depth" in Mz:
            row["new_env_vs_depth_metric_env_cpu"] = {
                "depth_bitwise_equal": bool(np.array_equal(Mz[f"{dm}/depth"], cd)),
                "depth_maxabs_finite": _maxabs(np.where(np.isfinite(cd), cd, 0), np.where(np.isfinite(Mz[f"{dm}/depth"]),
                                                                                         Mz[f"{dm}/depth"], 0)),
                "mask_equal": bool(np.array_equal(Mz[f"{dm}/mask"], cm)),
                "normal_maxabs": _maxabs(Mz[f"{dm}/normal"], Bz[f"{key}/normal"])}
        rep["moge"]["runs"].append(row)
    rep["moge"]["model_new_env"] = jb["moge_model"]
    rep["single_process"] = {"both_models_loaded_in_one_process": True,
                             "rss_after_vitl_load_GB": jb.get("rss_after_vitl_load_GB"),
                             "rss_after_moge_load_GB": jb.get("rss_after_moge_load_GB"),
                             "peak_rss_GB": jb["peak_rss_GB"],
                             "moge_fed_from_the_tower's_decoded_array": all(m["fed_same_decoded_array_as_vitl"]
                                                                            for m in jb["moge"] if "error" not in m)}
    with open(os.path.join(HERE, "identity_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    log("wrote identity_report.json")
    print(json.dumps({"vitl": {k: v for k, v in rep["vitl"]["summary"].items() if k not in ("model_new_env",)},
                      "moge": rep["moge"]["runs"], "single_process": rep["single_process"]}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vitl", "moge", "both", "compare"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--precisions", default="fp32,fp16")
    a = ap.parse_args()
    if a.cmd == "compare":
        compare(a)
    else:
        assert a.tag, "--tag required"
        run(a)


if __name__ == "__main__":
    main()
