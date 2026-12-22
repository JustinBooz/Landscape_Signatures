"""Quantized DINOv3 ViT-7B/16 upload encoders for hosted extraction (user-authorized handoff 2026-10-21; Codex owns website/API).

Weight-only candidates built from the production checkpoint with core-torch kernels only (no new library in the shared env):
  int8   per-output-channel symmetric int8 weights + bf16 scales; CPU kernel torch._weight_int8pack_mm (bf16 activations);
         CUDA path: on-the-fly dequantisation to bf16 (memory-only saving; measured, never assumed)
  int4   groupwise (group 128) asymmetric 4-bit weights in the torchao/tinygemm convention (dequant = (q - 8) * scale + zero,
         zero = min + 8 * scale; nibbles packed high = even column), bf16 (scale, zero) per group [k/g, n, 2];
         CPU kernel torch._weight_int4pack_mm_for_cpu; CUDA kernel torch._weight_int4pack_mm (tinygemm, bf16) after device packing
Exact production preprocessing (native7b_query.transform) and the L2-normalised CLS output are preserved; the archived reference
embeddings, index, flow weights and the live service are never touched.  Artifacts live in the bounded quantization workspace.

  national_quant.py panel [--per-source 5]                          panel manifest: development photographs (archive bytes +
                                                                     archived GPU descriptors) + previous candidate uploads
  national_quant.py export --kind int8|int4 [--group 128]          stream the float32 checkpoint (mmap) layer by layer -> artifact dir
  national_quant.py encode --kind bf16|int8|int4 --out NAME         encode the panel -> embeddings .npz + timings JSON (cold load,
                                                                     RSS, per-image forward); --device cuda only under gpu_admission
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native7b_query as N7  # noqa: E402

WS = Path("/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/quantization_20261021")
QUERIES = Path("/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/swiss_flow/queries")
UPLOAD_DIRS = [Path("/media/jubooz/EXTERNAL_2/geographic_predictor_20261020/candidate_cache/uploads"),
               Path("/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/candidate_cache/uploads")]
CONTRACTS = dict(bf16=N7.CONTRACT, int8="dinov3-vit7b16-518-int8wo-cls-l2-v1", int4="dinov3-vit7b16-518-int4wo-g128-cls-l2-v1")
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()          # bound at start: the code that ran
QUERY_CODE_SHA256 = hashlib.sha256((HERE / "native7b_query.py").read_bytes()).hexdigest()


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def rss():
    return dict(rss_gib=N7.rss_gib(), peak_rss_gib=N7.peak_rss_gib())


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def evict(path):
    """Drop the clean page-cache pages of one of OUR artifact files (a disk-cold load); never the shared production checkpoint."""
    path = Path(path).resolve()
    if WS.resolve() not in path.parents:
        raise SystemExit(f"refusing to evict a file outside the quantization workspace: {path}")
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


# ------------------------------------------------------------------------------------------------ quantisation of one weight
def quant_int8(w):
    """Per-output-channel symmetric int8: returns (int8 [n,k], bf16 scales [n])."""
    w = w.float()
    scale = w.abs().amax(1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.bfloat16)


def quant_int4(w, group):
    """Groupwise asymmetric 4-bit, torchao convention: returns (uint8 nibbles [n, k//2] high=even column, bf16 scale_zero [k//group, n, 2])."""
    w = w.float()
    n, k = w.shape
    wg = w.view(n, k // group, group)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15.0).clamp(min=1e-8)
    zero = lo + 8.0 * scale                                     # dequant = (q - 8) * scale + zero
    q = torch.round((wg - lo) / scale).clamp(0, 15).to(torch.uint8).view(n, k)
    packed = ((q[:, 0::2] << 4) | q[:, 1::2]).contiguous()
    sz = torch.stack([scale.squeeze(-1), zero.squeeze(-1)], -1).permute(1, 0, 2).contiguous().to(torch.bfloat16)
    return packed, sz


def unpack_int4(packed):
    """uint8 [n, k//2] (high nibble = even column) -> int32 codes [n, k]."""
    hi, lo = (packed >> 4).to(torch.int32), (packed & 0x0F).to(torch.int32)
    return torch.stack([hi, lo], -1).view(packed.shape[0], -1)


def dequant_int4(packed, sz, group):
    q = unpack_int4(packed).float()
    n, k = q.shape
    scale = sz[..., 0].t().float().unsqueeze(-1)                # [n, k//g, 1]
    zero = sz[..., 1].t().float().unsqueeze(-1)
    return ((q.view(n, k // group, group) - 8.0) * scale + zero).view(n, k)


# ------------------------------------------------------------------------------------------------ export (streams the fp32 mmap checkpoint)
def cmd_export(a):
    from safetensors.torch import save_file
    out = WS / "artifacts" / f"dinov3_vit7b16_{a.kind}{f'_g{a.group}' if a.kind == 'int4' else ''}"
    if out.exists():
        raise SystemExit(f"{out} exists (artifacts are immutable; use another name)")
    tmp = out.with_name(out.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    sys.path.insert(0, str(N7.REPO / "tools/dinov3"))
    from dinov3.hub.backbones import dinov3_vit7b16
    with torch.device("meta"):
        model = dinov3_vit7b16(pretrained=False)
    linear = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    sd = torch.load(N7.WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    tensors, layers, q_bytes, other_bytes, src_bytes = {}, {}, 0, 0, 0
    for name, t in sd.items():
        src_bytes += t.numel() * t.element_size()
        mod = name.rsplit(".", 1)[0]
        if a.kind != "bf16" and mod in linear and name.endswith(".weight") and t.ndim == 2 and t.shape[1] % (a.group if a.kind == "int4" else 1) == 0:
            if a.kind == "int8":
                q, s = quant_int8(t)
                tensors[name + ".q8"], tensors[name + ".scale"] = q, s
                layers[mod] = dict(kind="int8", shape=list(t.shape))
                q_bytes += q.numel() + s.numel() * 2
            else:
                p, sz = quant_int4(t, a.group)
                tensors[name + ".q4"], tensors[name + ".scale_zero"] = p, sz
                layers[mod] = dict(kind="int4", group=a.group, shape=list(t.shape))
                q_bytes += p.numel() + sz.numel() * 2
        else:
            tb = t.to(torch.bfloat16) if t.is_floating_point() else t.clone()
            tensors[name] = tb
            other_bytes += tb.numel() * tb.element_size()
        if len(tensors) % 40 == 0:
            print(json.dumps(dict(progress=len(tensors), seconds=round(time.time() - t0, 1), **rss())), flush=True)
    del sd
    f = tmp / "weights.safetensors"
    save_file(tensors, str(f), metadata=dict(contract=CONTRACTS[a.kind], kind=a.kind, group=str(a.group)))
    manifest = dict(schema="national-quantized-encoder-v1", kind=a.kind, group=a.group if a.kind == "int4" else None, contract=CONTRACTS[a.kind],
                    created_at=utcnow(), source_weights=dict(path=str(N7.WEIGHTS), size=os.stat(N7.WEIGHTS).st_size, mtime_ns=os.stat(N7.WEIGHTS).st_mtime_ns,
                                                            tensor_bytes_fp32=src_bytes),
                    quantized_layers=len(layers), layers=layers, quantized_param_bytes=q_bytes, other_param_bytes_bf16=other_bytes,
                    file=dict(path=str(out / "weights.safetensors"), bytes=f.stat().st_size, sha256=sha256_file(f)),
                    preprocessing="native7b_query.transform (518 px bicubic resize + centre crop, ImageNet mean/std); output = L2-normalised CLS",
                    convention=dict(int8="per-output-channel symmetric, scale = amax/127, bf16 scales",
                                    int4="torchao/tinygemm: codes 0..15, dequant = (q - 8) * scale + zero, zero = min + 8 * scale, high nibble = even column, "
                                         "scale_zero [k/g, n, 2] bf16"),
                    kernels=dict(int8=dict(cpu="torch._weight_int8pack_mm", cuda="on-the-fly dequantisation to bf16 (no int8 weight-only GEMM in core torch)"),
                                 int4=dict(cpu="torch._weight_int4pack_mm_for_cpu", cuda="torch._weight_int4pack_mm (tinygemm, bf16) after _convert_weight_to_int4pack")),
                    seconds=round(time.time() - t0, 1), **rss(), code_sha256=CODE_SHA256, query_code_sha256=QUERY_CODE_SHA256)
    (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, out)
    print(json.dumps({k: v for k, v in manifest.items() if k != "layers"}, indent=1))


# ------------------------------------------------------------------------------------------------ quantised modules
class Int8Linear(torch.nn.Module):
    mode = "dequant"                                           # "packed" (core kernel) | "dequant" (per-call bf16 dequantisation); set by load_quantized

    def __init__(self, q8, scale, bias, bias_mask=None):
        super().__init__()
        self.register_buffer("q8", q8)
        self.register_buffer("scale", scale)
        self.out_features, self.in_features = int(q8.shape[0]), int(q8.shape[1])     # read by SelfAttention.forward
        self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
        self.register_buffer("bias_mask", bias_mask)          # None allowed

    def forward(self, x):
        b = self.bias
        if b is not None and self.bias_mask is not None:
            b = b * self.bias_mask.to(b.dtype)
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).to(torch.bfloat16)
        if self.mode == "packed":                             # core kernel (CPU; on CUDA only where the build provides it)
            y = torch._weight_int8pack_mm(x2, self.q8, self.scale)
        else:                                                  # dequantise per call to bf16 (memory saving; bf16 GEMM speed)
            y = x2 @ (self.q8.to(torch.bfloat16) * self.scale[:, None]).t()
        y = y.view(*shp[:-1], -1)
        return y + b if b is not None else y


class Int4Linear(torch.nn.Module):
    mode = "dequant"

    def __init__(self, packed, scale_zero, bias, group, bias_mask=None):
        super().__init__()
        self.group = group
        self.register_buffer("packed", packed)                 # uint8 [n, k//2], torchao nibble layout
        self.out_features, self.in_features = int(packed.shape[0]), int(packed.shape[1]) * 2
        self.register_buffer("scale_zero", scale_zero)         # bf16 [k//g, n, 2]
        self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
        self.register_buffer("bias_mask", bias_mask)
        self.device_packed = None

    def pack_for(self, device):
        self.sz_dev = self.scale_zero.to(device)
        if self.mode == "dequant":                             # keep the generic nibbles; dequantise per call
            self.packed = self.packed.to(device)
            return
        if device.type == "cpu":
            self.device_packed = torch._convert_weight_to_int4pack_for_cpu(unpack_int4(self.packed), 1)
        else:
            self.device_packed = torch._convert_weight_to_int4pack(self.packed.to(device), 8)
        self.sz_dev = self.scale_zero.to(device)
        del self.packed                                        # the generic copy is not needed after device packing

    def forward(self, x):
        b = self.bias
        if b is not None and self.bias_mask is not None:
            b = b * self.bias_mask.to(b.dtype)
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).to(torch.bfloat16)
        if self.mode == "dequant":
            y = x2 @ dequant_int4(self.packed, self.sz_dev, self.group).to(torch.bfloat16).t()
        elif x2.device.type == "cpu":
            y = torch._weight_int4pack_mm_for_cpu(x2, self.device_packed, self.group, self.sz_dev)
        else:
            y = torch._weight_int4pack_mm(x2, self.device_packed, self.group, self.sz_dev)
        y = y.view(*shp[:-1], -1)
        return y + b if b is not None else y


def load_quantized(artifact_dir, device="cpu", threads=4, mode="dequant"):
    """The ViT-7B with every Linear replaced by its quantised module; the artifact hash verified; returns (model, info)."""
    from safetensors.torch import load_file
    torch.set_num_threads(threads)
    Int8Linear.mode = Int4Linear.mode = mode
    t0 = time.time()
    man = json.loads((Path(artifact_dir) / "MANIFEST.json").read_text())
    f = Path(artifact_dir) / "weights.safetensors"
    if sha256_file(f) != man["file"]["sha256"]:
        raise SystemExit("quantised weights differ from their manifest")
    t_hash = time.time() - t0
    sys.path.insert(0, str(N7.REPO / "tools/dinov3"))
    from dinov3.hub.backbones import dinov3_vit7b16
    from dinov3.layers.attention import LinearKMaskedBias
    with torch.device("meta"):
        model = dinov3_vit7b16(pretrained=False)
    sd = load_file(str(f))
    qsuffix = (".q8", ".scale", ".q4", ".scale_zero")
    plain = {k: v for k, v in sd.items() if not k.endswith(qsuffix)}
    for mod_name, spec in man["layers"].items():
        parent_name, attr = mod_name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        old = getattr(parent, attr)
        bias = plain.pop(mod_name + ".bias", None)
        bias_mask = plain.pop(mod_name + ".bias_mask", None) if isinstance(old, LinearKMaskedBias) else None
        if bias is not None:
            bias = bias.to(torch.bfloat16)
        if bias_mask is not None:
            bias_mask = bias_mask.to(torch.bfloat16)
        if spec["kind"] == "int8":
            new = Int8Linear(sd[mod_name + ".weight.q8"], sd[mod_name + ".weight.scale"], bias, bias_mask)
        else:
            new = Int4Linear(sd[mod_name + ".weight.q4"], sd[mod_name + ".weight.scale_zero"], bias, spec["group"], bias_mask)
        setattr(parent, attr, new)
    missing, unexpected = model.load_state_dict(plain, strict=False, assign=True)
    missing = [m for m in missing if not any(m.startswith(q + ".") for q in man["layers"])]
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing {missing[:5]} unexpected {list(unexpected)[:5]}")
    model = model.to(dtype=torch.bfloat16).eval()              # floating tensors -> bf16; int8/uint8 buffers are untouched by dtype casts
    dev = torch.device(device)
    model = model.to(dev)
    for m in model.modules():
        if isinstance(m, Int4Linear):
            m.pack_for(dev)
    info = dict(load_seconds=time.time() - t0, hash_verify_seconds=t_hash, device=str(dev), kind=man["kind"], contract=man["contract"], mode=mode,
                artifact_bytes=man["file"]["bytes"], artifact_sha256=man["file"]["sha256"], **rss())
    if dev.type == "cuda":
        torch.cuda.synchronize()
        info.update(vram_allocated_gib=torch.cuda.memory_allocated() / 2 ** 30, device_name=torch.cuda.get_device_name(0))
    return model, info


# ------------------------------------------------------------------------------------------------ panel
def cmd_panel(a):
    """Development photographs (deterministic: first --per-source per source by global index) with their archive bytes and archived
    GPU descriptors, plus every previous candidate upload (deduplicated by content hash)."""
    import bound_inputs as BI
    import national_index as NI
    pdir = WS / "panel"
    (pdir / "dev").mkdir(parents=True, exist_ok=True)
    _, meta, ident = BI.load_panel(QUERIES, "dev", ())
    gids, src = np.asarray(meta["gid"], np.int64), np.asarray(meta["source"])
    order = np.argsort(gids, kind="stable")
    chosen, per = [], {}
    for i in order:
        s = int(src[i])
        if per.get(s, 0) < a.per_source:
            per[s] = per.get(s, 0) + 1
            chosen.append(int(i))
    chosen = np.array(chosen)
    sel_gids = gids[chosen]
    srt = np.argsort(sel_gids)
    sel_gids, chosen = sel_gids[srt], chosen[srt]
    arch = NI.read7(sel_gids)
    arch /= np.linalg.norm(arch, axis=1, keepdims=True)
    np.save(pdir / "dev_archived_n7b.npy", arch.astype(np.float32))
    # archive bytes via the corpus manifest (embedding_file + sample_key + image_type, never image_id)
    sys.path.insert(0, str(N7.REPO / "graph_pipeline"))
    import corpus_tars
    import pyarrow.parquet as pq
    man = pq.read_table(N7.REPO / "graph_pipeline/outputs_v2_vitl/manifest.parquet", columns=["global_index", "embedding_file", "sample_key", "image_type"],
                        filters=[("global_index", "in", sel_gids.tolist())]).to_pandas().set_index("global_index")
    blobs = {}
    for ef, grp in man.groupby("embedding_file"):
        wanted = {f"{r.sample_key}.{r.image_type}.jpg": int(g) for g, r in grp.iterrows()}
        archive, path, status = corpus_tars.open_tar(embedding_file=ef)
        with archive:
            for m in archive:
                g = wanted.pop(m.name, None)
                if g is not None:
                    blobs[g] = archive.extractfile(m).read()
                    if not wanted:
                        break
    items = []
    for j, (g, i) in enumerate(zip(sel_gids.tolist(), chosen.tolist())):
        if g not in blobs:
            raise SystemExit(f"no archive bytes for global index {g}")
        p = pdir / "dev" / f"{g}.jpg"
        p.write_bytes(blobs[g])
        items.append(dict(id=f"dev_{g}", kind="development", path=str(p), sha256=hashlib.sha256(blobs[g]).hexdigest(), bytes=len(blobs[g]), gid=g,
                          source=int(src[i]), archived_row=j, dev_row=int(i)))
    seen = {}
    for d in UPLOAD_DIRS:
        for u in sorted(d.glob("*/input.image")):
            b = u.read_bytes()
            h = hashlib.sha256(b).hexdigest()
            if h in seen:
                seen[h]["duplicates"].append(str(u))
                continue
            p = pdir / "uploads" / f"{d.parent.name}_{u.parent.name}.jpg"
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b)
            seen[h] = dict(id=f"upload_{u.parent.name[:8]}", kind="upload", path=str(p), sha256=h, bytes=len(b), source_path=str(u), duplicates=[])
    items += list(seen.values())
    doc = dict(schema="national-quant-panel-v1", written_at=utcnow(), queries_identity=ident, per_source=a.per_source, n_development=int(len(sel_gids)),
               n_uploads_unique=len(seen), archived_descriptors=str(pdir / "dev_archived_n7b.npy"), items=items,
               note="development split only (frozen final never read); archived descriptors are the GPU bf16+compile archive rows (fp16 memmap), L2-normalised")
    (pdir / "PANEL.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "items"}, indent=1))


# ------------------------------------------------------------------------------------------------ encode the panel
def cmd_encode(a):
    admission = None
    if a.device == "cuda":                                     # shared per-card UUID lock + ownership checks BEFORE any CUDA init
        import gpu_admission as G
        lock, admission = G.admit(f"quantization encode {a.out} ({a.kind}, {a.mode})", card=a.card)
        G.verify_torch_device(a.card)
    panel = json.loads((WS / "panel" / "PANEL.json").read_text())
    items = panel["items"] if a.limit is None else panel["items"][:a.limit]
    if a.cold:
        if not a.artifact:
            raise SystemExit("--cold needs --artifact (the shared production checkpoint is never evicted)")
        evict(Path(a.artifact) / "weights.safetensors")
    t_load = time.time()
    if a.artifact is None:                                     # the production path itself: fp32 checkpoint (mmap) -> bf16
        model, info = N7.load(threads=a.threads, device=a.device)
        info.update(artifact_bytes=os.stat(N7.WEIGHTS).st_size, contract=N7.CONTRACT, kind="bf16",
                    source="production fp32 checkpoint (page cache state not controlled)")
    else:
        model, info = load_quantized(a.artifact, device=a.device, threads=a.threads, mode=a.mode)
        info["cache"] = "disk-cold (artifact pages evicted)" if a.cold else "page cache not controlled"
    info["cold_load_seconds"] = time.time() - t_load
    vecs, recs = [], []
    for i, item in enumerate(items):
        blob = Path(item["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != item["sha256"]:
            raise SystemExit(f"panel item {item['id']} changed on disk")
        t = time.time()
        v, ti = N7.encode(model, blob)
        rec = dict(id=item["id"], kind=item["kind"], input_sha256=ti["input_sha256"], preprocess_s=ti["preprocess_s"], forward_s=ti["forward_s"],
                   total_s=time.time() - t, **rss())
        if a.device == "cuda":
            rec["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        vecs.append(v.astype(np.float32))
        recs.append(rec)
        print(json.dumps(dict(i=i, id=item["id"], forward_s=round(ti["forward_s"], 2), rss_gib=round(rec["rss_gib"], 2))), flush=True)
    warm = [r["forward_s"] for r in recs[1:]] or [recs[0]["forward_s"]]
    out = WS / "panel" / f"{a.out}.npz"
    np.savez(out, ids=np.array([r["id"] for r in recs]), vectors=np.stack(vecs), input_sha256=np.array([r["input_sha256"] for r in recs]))
    doc = dict(schema="national-quant-encode-v1", kind=a.kind, mode=a.mode if a.kind != "bf16" else None, device=a.device, threads=a.threads, artifact=a.artifact,
               load=info, n=len(recs), per_image=recs,
               warm_forward_mean_s=float(np.mean(warm)), warm_forward_median_s=float(np.median(warm)), warm_forward_p90_s=float(np.quantile(warm, 0.9)),
               first_forward_s=recs[0]["forward_s"], cold_load_plus_first_s=info["cold_load_seconds"] + recs[0]["total_s"],
               peak_rss_gib=N7.peak_rss_gib(), embeddings=dict(path=str(out), sha256=sha256_file(out)), panel_sha256=sha256_file(WS / "panel" / "PANEL.json"),
               code_sha256=CODE_SHA256, query_code_sha256=QUERY_CODE_SHA256, written_at=utcnow(), cold=a.cold,
               admission=None if admission is None else dict(at=admission["at"], card=admission["card"], uuid=admission["uuid"], lock=admission["lock"]),
               env=dict(torch=torch.__version__, omp=os.environ.get("OMP_NUM_THREADS"), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES")))
    if a.device == "cuda":
        doc["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    (WS / "panel" / f"{a.out}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "per_image"}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("panel")
    p.add_argument("--per-source", type=int, default=5)
    p = sub.add_parser("export")
    p.add_argument("--kind", choices=["bf16", "int8", "int4"], required=True)
    p.add_argument("--group", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("encode")
    p.add_argument("--kind", choices=["bf16", "int8", "int4"], required=True)
    p.add_argument("--artifact", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mode", choices=["dequant", "packed"], default="dequant")
    p.add_argument("--cold", action="store_true", help="evict the artifact's page cache before loading (disk-cold load)")
    p.add_argument("--card", choices=["5090", "4090"], default="5090", help="with --device cuda: the card admitted through gpu_admission")
    p = sub.add_parser("compare")
    p.add_argument("--runs", nargs="+", required=True, help="encode outputs (panel/<name>.npz) to compare; 'archived_gpu' is always added")
    p.add_argument("--baseline", required=True)
    p.add_argument("--bundle", default="/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/swiss_flow/serving/national-production-2026-10-21T1859")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", default="COMPARE")
    p.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "encode" and a.kind != "bf16" and not a.artifact:
        raise SystemExit("--artifact is required for a quantised encoder")
    if a.cmd == "compare":
        import national_quant_compare as QC
        return QC.compare(a, CODE_SHA256)
    dict(panel=cmd_panel, export=cmd_export, encode=cmd_encode)[a.cmd](a)


if __name__ == "__main__":
    main()
