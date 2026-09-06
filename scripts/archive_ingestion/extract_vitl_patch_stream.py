#!/usr/bin/env python
"""extract_vitl_patch_stream — corpus-wide 8x8 region-token stream from the
dino.txt-aligned DINOv3 ViT-L/16 (prereg: v2/patch_stream_prereg.md, REGISTERED
2026-09-02 14:30; user decisions: ViT-L corpus-wide, int8, fit-sample rule).

Runs in the `dinotxt` conda env (own env; NEVER baukultur_vpr), GPU 1 via the
launcher. Driven by the 2,028 7B CLS shards (`training_data_v2_7b/<stem>.pt`):
row order, sample_keys and image_type are taken from the CLS shard, so every
sidecar is POSITIONALLY identical to the frame-level stream (uid = the join key
everywhere else). Source tar = the tar the 7B CLS shard was extracted from
(`<stem>.rows.json::tar_path`, size-verified), else the prefix-consistent tar
index; member = the strict `{sample_key}.{image_type}.jpg`.

Per frame (one forward, the certified bridge's model + loader):
  518 crop (ws3d load_crop_pil; identity for the stored 518 crops)
  -> ImageNet norm -> bicubic 528 (align_corners=False) -> 33x33 = 1,089 patches
  -> vision tower get_backbone_features + head (== get_class_and_patch_tokens)
  -> text-aligned patch tokens (B,1089,1024) pooled 33 -> 8 by the fractional-
     area operator (f32, GPU) -> int8 per-token max-abs (scale fp16)
  -> global 2048-d (== encode_image_with_patch_tokens[0]) fp16, raw backbone
     CLS 1024-d fp16.
Fit-sample rows (uid in --sample-uids) additionally get fp16 aligned + raw
backbone 8x8 regions in a per-shard sample sidecar (arms C/D/E references).

Products (per shard, under one of the SSD roots, index in outputs_v2_vitl/):
  <stem>.vitl.patch8x8_1024.pt   {'q': int8 (N,64,1024), 'scale': f16 (N,64), ...}
  <stem>.vitl.cls.pt             {'global': f16 (N,2048), 'cls_raw': f16 (N,1024), ...}
  <stem>.vitl.sample8x8_fp16.pt  {'uids', 'aligned': f16 (n,64,1024), 'raw': f16 (n,64,1024)}
  <stem>.vitl.rows.json          rows, n_missing, missing_rows, shas, precision, saved_at
Written atomically (tmp + rename); rows.json last. Resume = rows.json present,
rows == N, contract + model shas match.

Subcommands: selftest (CPU, no model) | bench (arm F on one shard: batch
invariance, fp32-vs-bf16 rule, img/s; writes run_manifest.json) | run.
"""
import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tarfile
import threading
import time

import numpy as np

R = "/home/jubooz/landscape_signatures"
GP = os.path.join(R, "graph_pipeline")
CLS_DIR = os.path.join(R, "training_data_v2_7b")
OUT_META = os.path.join(GP, "outputs_v2_vitl")
INDEX = os.path.join(OUT_META, "patch_stream_index.json")
RUN_MANIFEST = os.path.join(OUT_META, "run_manifest.json")
# Placement amendment 2026-09-03 14:50: DISK_1 is NTFS and, after the 14:38 kernel-update reboot,
# only mounts through ntfs-3g/FUSE (ntfs3 refuses its dirty flag). Shards 1-410 already there are
# READ through the index; NEW shards go to the ext4 roots first. DISK_1 stays last (never
# dropped: the index must keep resolving).
ROOTS = ["/media/jubooz/EXTERNAL_4/v2_patch_vitl",
         "/media/jubooz/DISK_2/v2_patch_vitl",
         "/media/jubooz/DISK_1/v2_patch_vitl"]
FLOOR_GB = 40
CONTRACT = "vitl-patch8x8-int8-maxabs-v1"   # bump => every sidecar is re-extracted
CROP, G_NATIVE, L, D = 518, 33, 8, 1024
PATCH_SUFFIX, CLS_SUFFIX = ".vitl.patch8x8_1024.pt", ".vitl.cls.pt"
SAMPLE_SUFFIX, ROWS_SUFFIX = ".vitl.sample8x8_fp16.pt", ".vitl.rows.json"
PREFIX_DIR = {"fov90": "/fov90/", "fov_capped": "/fov_capped/", "native": "/native/"}
UID_SEP = "::"


def log(m):
    print(f"[vitl-patch {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


def file_sha1(path, bufsize=1 << 24):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ============================ pure operators (selftested) ============================
def area_weights_1d(G, Lout):
    """(Lout, G) fractional-overlap weights of G equal patch cells on [0,1) into
    Lout equal region cells; each row sums to 1. Exact block means when G % Lout == 0."""
    W = np.zeros((Lout, G), np.float64)
    for i in range(Lout):
        a0, a1 = i / Lout, (i + 1) / Lout
        for g in range(G):
            b0, b1 = g / G, (g + 1) / G
            ov = min(a1, b1) - max(a0, b0)
            if ov > 0:
                W[i, g] = ov
    W /= W.sum(1, keepdims=True)
    return W


def pool_operator(G=G_NATIVE, Lout=L):
    """(Lout*Lout, G*G) row-major region-pooling matrix: region r = i*Lout + j pools
    patches p = y*G + x with weight Wy[i,y] * Wx[j,x]. Rows sum to 1."""
    W = area_weights_1d(G, Lout)
    return np.kron(W, W).astype(np.float32)


def pool_regions(tokens, P):
    """tokens (B, G*G, D) torch -> (B, Lout*Lout, D) float32 via P (torch, same device)."""
    return P @ tokens.to(P.dtype)


def quantize_int8_np(x):
    """x (B, R, D) float32 -> (q int8, scale fp16); per-token max-abs scale."""
    s = np.abs(x).max(-1, keepdims=True) / 127.0
    s = np.maximum(s, 1e-8)
    q = np.clip(np.rint(x / s), -127, 127).astype(np.int8)
    return q, s[..., 0].astype(np.float16)


def dequantize_np(q, s):
    return q.astype(np.float32) * s.astype(np.float32)[..., None]


def member_name(sample_key, image_type):
    return f"{sample_key}.{image_type}.jpg"


def uid_for(sample_key, image_type):
    return f"{sample_key}{UID_SEP}{image_type}"


# ============================ shard / tar resolution ============================
def cls_stems():
    fs = [f for f in os.listdir(CLS_DIR) if f.endswith(".pt") and ".patch" not in f
          and ".vitl" not in f]
    return sorted(f[:-3] for f in fs)


def resolve_tar(stem):
    """The tar the 7B CLS shard came from: rows.json tar_path if present with the recorded size
    (the primary, size-verified path); else the CANONICAL resolver `corpus_tars.resolve` (registered
    2026-09-04 after audit F16 — never a glob, never first-wins). None if unresolvable."""
    rj = os.path.join(CLS_DIR, stem + ".rows.json")
    if os.path.exists(rj):
        try:
            rec = json.load(open(rj))
            tp = rec.get("tar_path")
            if tp and os.path.exists(tp) and (rec.get("size") in (None, os.path.getsize(tp))):
                return tp
        except Exception:
            pass
    try:
        sys.path.insert(0, GP)
        from corpus_tars import resolve
        tp, _status = resolve(stem + ".pt")
        return tp if tp and os.path.exists(tp) else None
    except Exception:
        return None


def load_cls_shard(stem):
    import torch
    d = torch.load(os.path.join(CLS_DIR, stem + ".pt"), map_location="cpu", weights_only=False)
    keys, types = list(d["sample_keys"]), list(d["image_type"])
    assert len(keys) == len(types)
    return keys, types


# ============================ placement ============================
def free_gb(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def pick_root():
    for r in ROOTS:
        base = os.path.dirname(r)
        if os.path.ismount(base) or os.path.isdir(base):
            os.makedirs(r, exist_ok=True)
            if free_gb(r) > FLOOR_GB:
                return r
    raise SystemExit("[vitl-patch] every SSD root is at its floor — refusing to write")


def load_index():
    if os.path.exists(INDEX):
        return json.load(open(INDEX))
    return {}


def save_index(idx):
    os.makedirs(OUT_META, exist_ok=True)
    tmp = INDEX + ".tmp"
    json.dump(idx, open(tmp, "w"), indent=0)
    os.replace(tmp, INDEX)


class _Locked:
    """flock on <path>.lock — the index and run manifest are shared by concurrent workers."""
    def __init__(self, path):
        self.path = path + ".lock"

    def __enter__(self):
        import fcntl
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fh = open(self.path, "a+")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def update_index(stem, root):
    """Merge one entry into the on-disk index under the lock (never write a stale copy)."""
    with _Locked(INDEX):
        idx = load_index()
        idx[stem] = root
        save_index(idx)
    return idx


CLAIMS = os.path.join(OUT_META, "claims")


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def claim_stem(stem, tag):
    """Atomically claim a shard for this worker (O_EXCL). A claim whose pid is dead is stale
    and is taken over. Returns True if this process holds the claim."""
    os.makedirs(CLAIMS, exist_ok=True)
    path = os.path.join(CLAIMS, stem + ".claim")
    body = json.dumps({"pid": os.getpid(), "tag": tag, "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, body.encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                other = json.load(open(path))
            except Exception:
                other = {}
            if other.get("pid") == os.getpid():
                return True
            if _pid_alive(other.get("pid", -1)):
                return False
            try:
                os.unlink(path)              # stale (worker died mid-shard) — take over
            except FileNotFoundError:
                pass
    return False


def release_claim(stem):
    try:
        os.unlink(os.path.join(CLAIMS, stem + ".claim"))
    except FileNotFoundError:
        pass


def unit_active(name):
    import subprocess
    r = subprocess.run(["systemctl", "--user", "is-active", name], capture_output=True, text=True)
    return r.stdout.strip() == "active"


def sidecar_dir(stem, idx):
    return idx.get(stem)


def is_done(stem, idx, n_rows, shas):
    d = sidecar_dir(stem, idx)
    if not d:
        return False
    rj = os.path.join(d, stem + ROWS_SUFFIX)
    if not (os.path.exists(rj) and os.path.exists(os.path.join(d, stem + PATCH_SUFFIX))
            and os.path.exists(os.path.join(d, stem + CLS_SUFFIX))):
        return False
    try:
        rec = json.load(open(rj))
    except Exception:
        return False
    return (rec.get("rows") == n_rows and rec.get("contract") == CONTRACT
            and rec.get("model_shas") == shas)


# ============================ decode pipeline ============================
def _decode(args):
    """(row, jpeg bytes) -> (row, uint8 CHW 518x518) or (row, None) on decode failure.
    Crop = ws3d load_crop_pil geometry (identity for stored 518x518 crops)."""
    row, b = args
    try:
        import io
        from PIL import Image
        img = Image.open(io.BytesIO(b)).convert("RGB")
        w, h = img.size
        if (w, h) != (CROP, CROP):
            sc = CROP / min(w, h)
            img = img.resize((max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)),
                             Image.BICUBIC)
            w2, h2 = img.size
            dx, dy = (w2 - CROP) // 2, (h2 - CROP) // 2
            img = img.crop((dx, dy, dx + CROP, dy + CROP))
        a = np.asarray(img, dtype=np.uint8)
        return row, np.ascontiguousarray(a.transpose(2, 0, 1))
    except Exception:
        return row, None


def iter_tar_members(tar_path, wanted, ahead, keep_rows=None, keep=None):
    """Sequential tar scan; yields (row, bytes) for wanted members. `ahead` is a
    bounded semaphore so at most that many undecoded/unconsumed items are in flight.
    Rows in `keep_rows` also have their raw JPEG bytes stored in `keep` (the fit
    sample's source bytes — so the 7B sample pass never re-scans the tars)."""
    with tarfile.open(tar_path, "r|") as tf:      # streaming mode: strictly sequential I/O
        for m in tf:
            row = wanted.get(m.name)
            if row is None or not m.isfile():
                continue
            b = tf.extractfile(m).read()
            if keep_rows and row in keep_rows:
                keep[row] = b
            ahead.acquire()
            yield row, b


def decoded_batches(tar_path, wanted, batch, workers, ahead_n=256, keep_rows=None, keep=None):
    """Yields (rows list, uint8 tensor (b,3,518,518)) batches; decode failures are
    yielded separately as the second element of a trailing ('failed', rows) item."""
    import torch
    ahead = threading.Semaphore(ahead_n)
    failed = []
    with mp.get_context("fork").Pool(workers) as pool:
        rows, arrs = [], []
        for row, a in pool.imap_unordered(_decode, iter_tar_members(tar_path, wanted, ahead,
                                                                    keep_rows, keep),
                                          chunksize=4):
            ahead.release()
            if a is None:
                failed.append(row)
                continue
            rows.append(row)
            arrs.append(a)
            if len(rows) == batch:
                yield rows, torch.from_numpy(np.stack(arrs))
                rows, arrs = [], []
        if rows:
            yield rows, torch.from_numpy(np.stack(arrs))
    yield "failed", failed


# ============================ model ============================
class Tower:
    """The certified bridge's model (imported loader). forward(uint8 B,3,518,518) ->
    dict of f32 GPU tensors: regions_al (B,64,1024), regions_raw (B,64,1024),
    global (B,2048), cls_raw (B,1024)."""

    def __init__(self, precision="fp32", compile=False):
        import torch
        sys.path.insert(0, GP)
        from dinotxt_bridge import _model
        from ws3d_causal_ablation import IMAGENET_MEAN, IMAGENET_STD
        self.torch = torch
        self.model, _tok, meta = _model()
        self.meta = meta
        vm = self.model.visual_model
        self.compiled = bool(compile)
        if compile:
            # kernel fusion only (inductor, default mode; no CUDA graphs); numerics are re-benched
            # against the UNCOMPILED fp32 reference under the registered rule before use
            vm.backbone = torch.compile(vm.backbone, dynamic=False)
        assert vm.use_class_token and vm.use_patch_tokens and \
            vm.patch_tokens_pooler_type == "mean", "vision tower config differs from the bridge's"
        self.vm = vm
        self.nreg = int(vm.num_register_tokens)
        self.P_patch = int(vm.backbone.patch_size)
        self.mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1)).cuda()
        self.std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1)).cuda()
        self.P = torch.from_numpy(pool_operator()).cuda()          # (64, 1089) f32
        self.precision = precision
        self.checked = False

    def _pre(self, x_u8):
        F = self.torch.nn.functional
        x = x_u8.cuda(non_blocking=True).float().div_(255.0)
        x = (x - self.mean) / self.std
        H, W = x.shape[-2:]
        nH, nW = -(-H // self.P_patch) * self.P_patch, -(-W // self.P_patch) * self.P_patch
        if (H, W) != (nH, nW):
            x = F.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False)
        return x

    def forward(self, x_u8, want_raw=False, precision=None):
        torch = self.torch
        prec = precision or self.precision
        # tf32 (user 2026-09-02 22:10): fp32 weights/activations/accumulation, tensor-core
        # matmul inputs rounded to 10-bit mantissa; a THIRD candidate under the same rule
        tf32 = prec == "tf32"
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        x = self._pre(x_u8)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(prec == "bf16")):
            cls_raw, pt_raw, reg = self.vm.get_backbone_features(x)
            image_tokens = self.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1))
            proj_cls = image_tokens[:, 0]
            pt_al = image_tokens[:, self.nreg + 1:]
            if not self.checked:                    # identity with the bridge's forward
                g_ref, pt_ref, raw_ref = self.model.encode_image_with_patch_tokens(x)
                g_here = torch.cat([proj_cls, pt_al.mean(1)], dim=-1)
                for a, b, nm in ((g_ref, g_here, "global"), (pt_ref, pt_al, "aligned"),
                                 (raw_ref, pt_raw, "raw")):
                    err = (a.float() - b.float()).abs().max().item()
                    assert err <= 1e-3 * (a.float().abs().max().item() + 1e-6), \
                        f"forward decomposition != encode_image_with_patch_tokens ({nm}: {err})"
                self.checked = True
                log("forward decomposition verified against encode_image_with_patch_tokens")
            assert pt_al.shape[1] == G_NATIVE * G_NATIVE, pt_al.shape
            out = {
                "regions_al": pool_regions(pt_al.float(), self.P),
                "global": torch.cat([proj_cls.float(), pt_al.float().mean(1)], dim=-1),
                "cls_raw": cls_raw.float(),
            }
            if want_raw:
                out["regions_raw"] = pool_regions(pt_raw.float(), self.P)
        return out


# ============================ shard processing ============================
def process_shard(stem, tower, root, sample_uids, batch, workers, shas, precision):
    import torch
    keys, types = load_cls_shard(stem)
    N = len(keys)
    tar_path = resolve_tar(stem)
    q = np.zeros((N, L * L, D), np.int8)
    sc = np.zeros((N, L * L), np.float16)
    g = np.zeros((N, 2048), np.float16)
    c = np.zeros((N, D), np.float16)
    done = np.zeros(N, bool)
    samp_rows = [i for i in range(N) if uid_for(keys[i], types[i]) in sample_uids] if sample_uids else []
    samp_set = set(samp_rows)
    samp_al = np.zeros((len(samp_rows), L * L, D), np.float16)
    samp_raw = np.zeros((len(samp_rows), L * L, D), np.float16)
    samp_pos = {r: k for k, r in enumerate(samp_rows)}
    samp_jpeg = {}
    n_decode_fail = 0
    t0 = time.time()
    if tar_path is not None:
        wanted = {member_name(k, t): i for i, (k, t) in enumerate(zip(keys, types))}
        for rows, x in decoded_batches(tar_path, wanted, batch, workers,
                                       keep_rows=samp_set, keep=samp_jpeg):
            if rows == "failed":
                n_decode_fail = len(x)
                continue
            want_raw = any(r in samp_set for r in rows)
            out = tower.forward(x, want_raw=want_raw, precision=precision)
            ra = out["regions_al"].cpu().numpy()
            qi, si = quantize_int8_np(ra)
            idx = np.asarray(rows)
            q[idx], sc[idx] = qi, si
            g[idx] = out["global"].cpu().numpy().astype(np.float16)
            c[idx] = out["cls_raw"].cpu().numpy().astype(np.float16)
            done[idx] = True
            if want_raw:
                rr = out["regions_raw"].cpu().numpy()
                for j, r in enumerate(rows):
                    if r in samp_set:
                        samp_al[samp_pos[r]] = ra[j].astype(np.float16)
                        samp_raw[samp_pos[r]] = rr[j].astype(np.float16)
    missing = np.flatnonzero(~done).tolist()
    dt = time.time() - t0
    rec = {
        "rows": N, "n_done": int(done.sum()), "n_missing": len(missing),
        "missing_rows": missing if len(missing) <= 10000 else missing[:10000],
        "n_decode_fail": n_decode_fail, "tar_path": tar_path,
        "lattice": f"{L}x{L}", "grid_native": G_NATIVE, "dim": D,
        "dtype": "int8", "quant": "per-token max-abs, scale fp16",
        "precision": precision, "compiled": bool(getattr(tower, "compiled", False)),
        "contract": CONTRACT, "model_shas": shas,
        "code_sha1": code_sha(), "seconds": round(dt, 1),
        "img_per_s": round(int(done.sum()) / max(dt, 1e-6), 2),
        "n_sample_rows": len(samp_rows),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    common = {"sample_keys": keys, "image_type": types, "row_contract":
              f"rows positionally identical to training_data_v2_7b/{stem}.pt", "contract": CONTRACT}
    _save_atomic(os.path.join(root, stem + PATCH_SUFFIX),
                 dict(common, q=torch.from_numpy(q), scale=torch.from_numpy(sc),
                      lattice=f"{L}x{L}", dim=D, quant=rec["quant"]))
    _save_atomic(os.path.join(root, stem + CLS_SUFFIX),
                 dict(common, **{"global": torch.from_numpy(g), "cls_raw": torch.from_numpy(c)}))
    if samp_rows:
        _save_atomic(os.path.join(root, stem + SAMPLE_SUFFIX),
                     {"uids": [uid_for(keys[i], types[i]) for i in samp_rows],
                      "rows": samp_rows, "aligned": torch.from_numpy(samp_al),
                      "raw": torch.from_numpy(samp_raw), "contract": CONTRACT,
                      "jpeg": [samp_jpeg.get(r) for r in samp_rows],
                      "jpeg_note": "raw tar member bytes of the fit-sample rows (None = absent)"})
    rj = os.path.join(root, stem + ROWS_SUFFIX)
    json.dump(rec, open(rj + ".tmp", "w"), indent=1)
    os.replace(rj + ".tmp", rj)
    return rec


def _save_atomic(path, obj):
    import torch
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def model_shas(tower):
    """sha1 of the two weight files (cached in run_manifest; ~1 min for the backbone)."""
    snap = glob.glob("/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*")[0]
    mf = json.load(open(RUN_MANIFEST)) if os.path.exists(RUN_MANIFEST) else {}
    if mf.get("model_shas", {}).get("head_file") == tower.meta["head"] and \
            mf.get("model_shas", {}).get("backbone_file") == tower.meta["backbone"]:
        return mf["model_shas"]
    shas = {"head_file": tower.meta["head"],
            "head_sha1": file_sha1(os.path.join(snap, tower.meta["head"])),
            "backbone_file": tower.meta["backbone"],
            "backbone_sha1": file_sha1(os.path.join(snap, tower.meta["backbone"])),
            "bridge_module_sha1": tower.meta["module_sha1"]}
    return shas


def _update_manifest(**kw):
    os.makedirs(OUT_META, exist_ok=True)
    with _Locked(RUN_MANIFEST):
        mf = json.load(open(RUN_MANIFEST)) if os.path.exists(RUN_MANIFEST) else {}
        mf.update(kw)
        tmp = RUN_MANIFEST + ".tmp"
        json.dump(mf, open(tmp, "w"), indent=1)
        os.replace(tmp, RUN_MANIFEST)
    return mf


# ============================ bench (arm F + precision rule) ============================
def cmd_bench(a):
    import torch
    tower = Tower("fp32")
    shas = model_shas(tower)
    tower_c = Tower("fp32", compile=True) if a.compile else tower   # candidates' tower
    stems = [s for s in cls_stems() if resolve_tar(s) is not None]
    # a mid-size shard with >= n frames, from the corpus's bulk (native_corrected)
    stem = None
    for s in stems:
        if s.startswith(a.bench_prefix) and len(load_cls_shard(s)[0]) >= a.n_frames:
            stem = s
            break
    assert stem, "no shard satisfies the bench request"
    keys, types = load_cls_shard(stem)
    wanted = {member_name(k, t): i for i, (k, t) in enumerate(zip(keys, types))}
    log(f"bench shard {stem} ({len(keys)} rows), n_frames={a.n_frames}")
    xs = []
    for rows, x in decoded_batches(resolve_tar(stem), wanted, 64, a.workers):
        if rows == "failed":
            continue
        xs.append(x)
        if sum(len(t) for t in xs) >= a.n_frames:
            break
    X = torch.cat(xs)[:a.n_frames]
    log(f"decoded {len(X)} frames")

    def cosr(u, v):
        u = u.reshape(-1, u.shape[-1]).float(); v = v.reshape(-1, v.shape[-1]).float()
        return torch.nn.functional.cosine_similarity(u, v, dim=-1)

    # batch invariance (fp32): sizes 1, 8, 64 on the same 64 frames
    x64 = X[:64]
    r64 = tower.forward(x64)["regions_al"]
    r8 = torch.cat([tower.forward(x64[i:i + 8])["regions_al"] for i in range(0, 64, 8)])
    r1 = torch.cat([tower.forward(x64[i:i + 1])["regions_al"] for i in range(0, 64)])
    inv = {"cos_min_b8_vs_b64": cosr(r8, r64).min().item(),
           "cos_min_b1_vs_b64": cosr(r1, r64).min().item()}
    log(f"batch invariance {inv}")

    # fp32 reference vs the candidates (bf16, tf32) + throughput, on n_frames
    cands = [c.strip() for c in a.candidates.split(",") if c.strip()]
    res = {}
    for prec in ["fp32"] + [c for c in cands if c != "fp32"]:
        outs = []
        torch.cuda.synchronize(); t0 = time.time()
        tw = tower if prec == "fp32" else tower_c
        if tw is not tower and prec == cands[0] and a.compile:
            tw.forward(X[:a.batch], precision=prec)          # warm-up: compile once, off the clock
            torch.cuda.synchronize()
        for i in range(0, len(X), a.batch):
            outs.append(tw.forward(X[i:i + a.batch], precision=prec)["regions_al"])
        torch.cuda.synchronize(); dt = time.time() - t0
        res[prec] = {"img_per_s": len(X) / dt, "regions": torch.cat(outs)}
        log(f"{prec}{'+compile' if (tw is not tower and a.compile) else ''}: {len(X) / dt:.1f} img/s (batch {a.batch})")
    q8, _ = quantize_int8_np(res["fp32"]["regions"].cpu().numpy())
    cq = cosr(torch.from_numpy(dequantize_np(q8, np.abs(res["fp32"]["regions"].cpu().numpy()).max(-1) / 127.0)),
              res["fp32"]["regions"].cpu())
    rule = {"int8_vs_fp32_cos_median": cq.median().item(), "int8_vs_fp32_cos_min": cq.min().item(),
            "floors": {"cos_median": 0.999, "cos_min": 0.995, "speedup": 1.5}}
    passing = {"fp32": True}
    stats = {}
    for prec in res:
        if prec == "fp32":
            continue
        cs = cosr(res[prec]["regions"], res["fp32"]["regions"])
        per_frame_min = cs.reshape(len(X), -1).min(1).values
        st = {"cos_median": cs.median().item(), "cos_min": cs.min().item(),
              "cos_p01": cs.float().quantile(0.01).item(),
              "frame_min_median": per_frame_min.median().item(),
              "speedup": res[prec]["img_per_s"] / res["fp32"]["img_per_s"]}
        stats[prec] = st
        # Amendment 2026-09-02 22:20 (user): the 1.5x speed floor justifies a PRECISION cost; it is
        # waived when the candidate's accuracy loss is below the int8 quantization noise the stream
        # already accepts (cos_min >= int8_vs_fp32_cos_min) — any speed-up is then pure gain.
        lossless = st["cos_min"] >= rule["int8_vs_fp32_cos_min"] and st["cos_median"] >= rule["int8_vs_fp32_cos_median"]
        st["lossless_vs_int8_noise"] = bool(lossless)
        passing[prec] = bool(st["cos_median"] >= 0.999 and st["cos_min"] >= 0.995
                             and (st["speedup"] >= 1.5 or (lossless and st["speedup"] > 1.0)))
        for k, v in st.items():
            rule[f"{prec}_vs_fp32_{k}"] = v
        rule[f"{prec}_passes_floors"] = passing[prec]
    # tf32 must also be at least as good as bf16 on every accuracy statistic (user condition)
    if "tf32" in stats and "bf16" in stats:
        better = all(stats["tf32"][k] >= stats["bf16"][k] for k in ("cos_median", "cos_min", "cos_p01", "frame_min_median"))
        rule["tf32_ge_bf16_on_every_accuracy_stat"] = bool(better)
        passing["tf32"] = passing["tf32"] and better
    # decision: the fastest candidate that passes (fp32 always passes)
    decision = max((p for p in res if passing.get(p)), key=lambda p: res[p]["img_per_s"])
    ips = res[decision]["img_per_s"]
    n_corpus = 16_576_564
    bench = {"shard": stem, "n_frames": int(len(X)), "batch": a.batch, "invariance": inv,
             "candidates_compiled": bool(a.compile),
             "precision_rule": rule, "precision_decision": decision,
             "img_per_s": {k: v["img_per_s"] for k, v in res.items()},
             "projected_corpus_hours": n_corpus / ips / 3600,
             "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _update_manifest(bench=bench, precision_decision=decision, model_shas=shas,
                     contract=CONTRACT, code_sha1=code_sha(), compile_decision=bool(a.compile and decision != "fp32"))
    log(f"DECISION precision={decision}; projected corpus {bench['projected_corpus_hours']:.1f} h "
        f"at {ips:.1f} img/s; manifest {RUN_MANIFEST}")
    assert inv["cos_min_b1_vs_b64"] >= 0.9999 and inv["cos_min_b8_vs_b64"] >= 0.9999, \
        "arm F batch invariance FAILED"
    return 0


# ============================ run ============================
def cmd_run(a):
    mf = json.load(open(RUN_MANIFEST)) if os.path.exists(RUN_MANIFEST) else {}
    precision = a.precision or mf.get("precision_decision")
    if not precision:
        raise SystemExit("no precision decision: run `bench` first (arm F) or pass --precision")
    compile_ = mf.get("compile_decision", False) if a.compile is None else bool(a.compile)
    tower = Tower(precision, compile=compile_)
    shas = model_shas(tower)
    log(f"run: precision {precision}, compiled backbone {compile_}")
    mf0 = json.load(open(RUN_MANIFEST)) if os.path.exists(RUN_MANIFEST) else {}
    hist = mf0.get("precision_history", [])
    hist.append({"precision": precision, "worker": a.worker_tag or f"pid{os.getpid()}",
                 "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    _update_manifest(model_shas=shas, contract=CONTRACT, code_sha1=code_sha(),
                     run_started=time.strftime("%Y-%m-%dT%H:%M:%S"), precision=precision,
                     precision_history=hist)
    sample_uids = set()
    if a.sample_uids:
        sample_uids = {ln.strip() for ln in open(a.sample_uids) if ln.strip() and not ln.startswith("#")}
        log(f"fit-sample uids: {len(sample_uids):,} from {a.sample_uids}")
    stems = cls_stems()
    if a.shards:
        lo, hi = a.shards.split(":")
        stems = stems[int(lo or 0):int(hi) if hi else None]
    if a.prefix:
        stems = [s for s in stems if s.startswith(a.prefix)]
    tag = a.worker_tag or f"pid{os.getpid()}"
    total_rows = n_done = n_skipped = 0
    t_run = time.time()
    for k, stem in enumerate(stems):
        keys, _ = load_cls_shard(stem)
        N = len(keys)
        total_rows += N
        if is_done(stem, load_index(), N, shas):     # re-read: another worker may have finished it
            n_done += N
            continue
        if a.yield_to_unit and unit_active(a.yield_to_unit):
            log(f"[{tag}] YIELD: user unit {a.yield_to_unit} is active — exiting rc=75 "
                f"(launcher re-tries later); {n_done:,} rows done this pass")
            return 75
        if not claim_stem(stem, tag):
            n_skipped += 1
            continue                                  # a live peer worker holds this shard
        try:
            root = pick_root()
            rec = process_shard(stem, tower, root, sample_uids, a.batch, a.workers, shas, precision)
            update_index(stem, root)
        finally:
            release_claim(stem)
        n_done += rec["n_done"]
        el = time.time() - t_run
        log(f"[{tag}] [{k + 1}/{len(stems)}] {stem}: {rec['n_done']}/{N} rows, missing {rec['n_missing']}, "
            f"{rec['img_per_s']} img/s, {rec['seconds']}s -> {root} "
            f"(free {free_gb(root):.0f} G); cumulative {n_done:,} rows, {el / 3600:.2f} h")
    if n_skipped:
        log(f"[{tag}] pass complete; {n_skipped} shards were held by a live peer worker "
            f"(rc=76: the launcher runs a final sweep)")
        return 76
    _update_manifest(run_finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
                     rows_total=total_rows, rows_done=n_done)
    log(f"[{tag}] DONE: {n_done:,}/{total_rows:,} rows over {len(stems)} shards")
    return 0


# ============================ selftest (CPU, no model) ============================
def cmd_selftest(a):
    import torch
    # 1. pooling operator: exact block means for G=32; rows sum to 1; kron layout
    P32 = pool_operator(32, 8)
    assert np.allclose(P32.sum(1), 1)
    t = np.random.default_rng(0).standard_normal((2, 1024, 5)).astype(np.float32)
    ref = t.reshape(2, 8, 4, 8, 4, 5).mean((2, 4)).reshape(2, 64, 5)
    got = pool_regions(torch.from_numpy(t), torch.from_numpy(P32)).numpy()
    assert np.allclose(got, ref, atol=1e-5), "G=32 pooling != block means"
    P33 = pool_operator(33, 8)
    assert P33.shape == (64, 1089) and np.allclose(P33.sum(1), 1)
    # brute-force overlap check for one region on G=33
    W = area_weights_1d(33, 8)
    assert abs(W[0].sum() - 1) < 1e-12 and np.count_nonzero(W[0]) == 5   # 4.125 cells -> 5 touched
    assert abs(W[0, 4] * (33 / 8) - 0.125) < 1e-9                       # partial cell weight
    # symmetry: region (i,j) weight for patch (y,x) = Wy*Wx
    assert np.allclose(P33.reshape(8, 8, 33, 33)[2, 5], np.outer(W[2], W[5]))
    # 2. quantization round trip
    x = np.random.default_rng(1).standard_normal((3, 64, 1024)).astype(np.float32) * \
        np.random.default_rng(2).uniform(0.1, 10, (3, 64, 1)).astype(np.float32)
    q, s = quantize_int8_np(x)
    xd = dequantize_np(q, s)
    cos = (x * xd).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(xd, axis=-1))
    assert cos.min() > 0.9999, cos.min()
    assert q.dtype == np.int8 and s.dtype == np.float16 and s.shape == (3, 64)
    # 3. decode path on a synthetic JPEG (non-518 to exercise the crop) + uid/member
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(3).integers(0, 255, (600, 900, 3), np.uint8)).save(buf, "JPEG")
    row, arr = _decode((7, buf.getvalue()))
    assert row == 7 and arr.shape == (3, CROP, CROP) and arr.dtype == np.uint8
    assert _decode((1, b"not a jpeg"))[1] is None
    assert member_name("k", "img1") == "k.img1.jpg" and uid_for("k", "img") == "k::img"
    # 4. tar streaming + bounded pipeline on a synthetic tar
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, "t.tar")
        with tarfile.open(tp, "w") as tf:
            for i in range(10):
                b = io.BytesIO()
                Image.fromarray(np.full((CROP, CROP, 3), i * 20, np.uint8)).save(b, "JPEG")
                info = tarfile.TarInfo(f"k{i}.img.jpg"); info.size = len(b.getvalue())
                tf.addfile(info, io.BytesIO(b.getvalue()))
                info = tarfile.TarInfo(f"k{i}.meta.json"); info.size = 2
                tf.addfile(info, io.BytesIO(b"{}"))
        wanted = {f"k{i}.img.jpg": i for i in range(10) if i != 3}
        wanted["absent.img.jpg"] = 99
        seen, kept = {}, {}
        for rows, x in decoded_batches(tp, wanted, 4, 2, keep_rows={2, 5, 99}, keep=kept):
            if rows == "failed":
                assert x == []
                continue
            assert x.dtype == torch.uint8 and x.shape[1:] == (3, CROP, CROP)
            for r, xi in zip(rows, x):
                seen[r] = int(xi.float().mean().round())
        assert sorted(seen) == [i for i in range(10) if i != 3], sorted(seen)
        assert all(abs(seen[i] - i * 20) <= 2 for i in seen)
        assert sorted(kept) == [2, 5] and Image.open(io.BytesIO(kept[5])).size == (CROP, CROP)
    # 4b. claims are exclusive, stale claims are taken over, index merge is not lossy
    import tempfile
    global CLAIMS, INDEX
    _c, _i = CLAIMS, INDEX
    with tempfile.TemporaryDirectory() as td:
        CLAIMS, INDEX = os.path.join(td, "claims"), os.path.join(td, "index.json")
        assert claim_stem("s1", "w0") and claim_stem("s1", "w0")           # idempotent for self
        json.dump({"pid": 2 ** 22 + 7, "tag": "dead"}, open(os.path.join(CLAIMS, "s2.claim"), "w"))
        assert claim_stem("s2", "w0")                                     # stale -> taken over
        json.dump({"pid": os.getppid(), "tag": "live"}, open(os.path.join(CLAIMS, "s3.claim"), "w"))
        assert not claim_stem("s3", "w0")                                 # live peer -> refused
        release_claim("s1"); release_claim("s2"); release_claim("s3")
        save_index({"a": "/r1"})
        update_index("b", "/r2")
        assert load_index() == {"a": "/r1", "b": "/r2"}
    CLAIMS, INDEX = _c, _i
    # 5. resolution of real shards (no I/O beyond directory listing + rows.json)
    stems = cls_stems()
    assert len(stems) == 2028, len(stems)
    unres = [s for s in stems if resolve_tar(s) is None]
    assert unres == ["native_corrected__expansion-mapillary_expansion-001330"], unres
    log(f"selftest PASS (2,028 stems; unresolved tar only for {unres[0]} — 45 rows, recorded as missing)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest"); p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("bench"); p.set_defaults(fn=cmd_bench)
    p.add_argument("--n-frames", type=int, default=2048)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--bench-prefix", default="native_corrected__")
    p.add_argument("--candidates", default="bf16", help="precision candidates vs the fp32 reference, e.g. bf16,tf32")
    p.add_argument("--compile", action="store_true", help="candidates run on a torch.compile'd backbone (reference stays uncompiled)")
    p = sub.add_parser("run"); p.set_defaults(fn=cmd_run)
    p.add_argument("--precision", choices=["fp32", "bf16", "tf32"], default=None)
    p.add_argument("--compile", type=int, choices=[0, 1], default=None, help="override run_manifest compile_decision")
    p.add_argument("--sample-uids", default=os.path.join(CLS_DIR, "patch_fit_sample_uids_2026-09-02.txt"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--shards", default=None, help="slice lo:hi over the sorted stems")
    p.add_argument("--prefix", default=None)
    p.add_argument("--worker-tag", default=None, help="label for this worker in the log/claims")
    p.add_argument("--yield-to-unit", default=None,
                   help="before each shard: if this user systemd unit is active, exit rc=75 "
                        "(co-tenancy guard for the user's own GPU job)")
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
