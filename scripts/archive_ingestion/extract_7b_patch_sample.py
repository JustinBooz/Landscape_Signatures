#!/usr/bin/env python
"""7B fit-sample 8x8 patch pass — `v2/patch_stream_prereg.md` §4 ("7B 8x8 persisted for
the fit sample only") feeding certification arms A(i) and C-8x8.

Input: the ViT-L stream's per-shard sample sidecars (`<stem>.vitl.sample8x8_fp16.pt`),
which carry the RAW TAR BYTES of every fit-sample row (`jpeg`), so this pass never
re-scans the source tars. Model + preprocessing = the certified 7B extractor's own
(`extract_7b_embeddings`: hub dinov3_vit7b16 + the pinned weights, bf16 forward, the
`adaptive_transform` 518 path; tokens = `x_norm_patchtokens` 32x32, CLS/registers
excluded — the Layer-A token source verbatim). Pooling 32x32 -> 8x8 = exact block means
(`patch_token_layers.pool_grid_tokens`, the Layer-A operator at out_hw 8x8). Stored fp16
un-normalized, (n, 64, 4096), plus the L2-normed CLS cosine against the CLS shard row
(a per-row identity check of crop + model with the canonical stream).

Output: `<ssd root>/patch_sample_7b/<stem>.7b.sample8x8_fp16.pt`
  {uids, rows, tokens fp16 (n,64,4096), cls_cos (n,), n_jpeg_absent, grid_native [32,32],
   token_source, weights_sha1, contract}; index `outputs_v2_vitl/patch_sample_7b_index.json`.
Resumable (skips stems present in the index with matching contract). Env: baukultur_vpr
(the certified 7B instrument; nothing installed). GPU 0 only (weights ~13.4 GB bf16).
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(R, "scripts/archive_ingestion"))
import extract_vitl_patch_stream as X    # noqa: E402  (index/roots/uids; no torch at import)
import patch_token_layers as PTL         # noqa: E402

CONTRACT = "7b-sample-patch8x8-fp16-v1"
INDEX = os.path.join(X.OUT_META, "patch_sample_7b_index.json")
SUFFIX = ".7b.sample8x8_fp16.pt"
SUBDIR = "patch_sample_7b"


def log(m):
    print(f"[7b-sample {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def load_index():
    return json.load(open(INDEX)) if os.path.exists(INDEX) else {}


def save_index(idx):
    json.dump(idx, open(INDEX + ".tmp", "w"), indent=0)
    os.replace(INDEX + ".tmp", INDEX)


def update_index(stem, d):
    """Lock-safe merge (two GPU workers share the index; user 2026-09-04: both cards)."""
    with X._Locked(INDEX):
        idx = load_index()
        idx[stem] = d
        save_index(idx)
    return idx


def part_filter(stems, part):
    """--part "0,1/3": keep stems whose sorted position % 3 is in {0, 1} (static 2:1 split)."""
    if not part:
        return stems
    res, n = part.split("/")
    keep = {int(r) for r in res.split(",")}
    return [s for i, s in enumerate(stems) if i % int(n) in keep]


def sample_stems(vidx):
    return [s for s in sorted(vidx) if os.path.exists(os.path.join(vidx[s], s + X.SAMPLE_SUFFIX))]


def build_model():
    import torch
    import extract_7b_embeddings as E7
    model = torch.hub.load(E7.HUB_REPO, E7.HUB_MODEL, pretrained=False)
    sd = torch.load(E7.WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(dtype=torch.bfloat16, device="cuda").eval()
    sha = hashlib.sha1(open(E7.WEIGHTS_PATH, "rb").read(1 << 26)).hexdigest()  # first 64 MB
    return model, E7, {"weights": os.path.basename(E7.WEIGHTS_PATH), "weights_head64mb_sha1": sha}


def forward_tokens(model, x):
    import torch
    with torch.no_grad():
        ret = model.forward_features(x.to(device="cuda", dtype=torch.bfloat16))
    return ret["x_norm_clstoken"], ret["x_norm_patchtokens"]


def process_stem(stem, vidx, model, E7, batch):
    import torch
    from PIL import Image
    s = torch.load(os.path.join(vidx[stem], stem + X.SAMPLE_SUFFIX), map_location="cpu",
                   weights_only=False)
    uids, rows, jpeg = s["uids"], s["rows"], s.get("jpeg")
    n = len(rows)
    if jpeg is None:
        return None, "sample sidecar predates the jpeg capture"
    cls_shard = torch.load(os.path.join(X.CLS_DIR, stem + ".pt"), map_location="cpu",
                           weights_only=False)
    cls_ref = cls_shard["embeddings"][torch.as_tensor(rows)].float()
    tokens = np.zeros((n, 64, 4096), np.float16)
    cls_cos = np.full(n, np.nan, np.float32)
    absent = [i for i in range(n) if jpeg[i] is None]
    present = [i for i in range(n) if jpeg[i] is not None]
    for i0 in range(0, len(present), batch):
        ii = present[i0:i0 + batch]
        x = torch.stack([E7.adaptive_transform(Image.open(io.BytesIO(jpeg[i])).convert("RGB"))
                         for i in ii])
        cls, pt = forward_tokens(model, x)
        assert pt.shape[1] == 1024, pt.shape
        pooled = PTL.pool_grid_tokens(pt, grid_hw=(32, 32), out_hw=(8, 8))   # fp32 exact means
        tokens[ii] = pooled.cpu().numpy().astype(np.float16)
        c = torch.nn.functional.normalize(cls.float(), dim=-1).cpu()
        cls_cos[ii] = (c * torch.nn.functional.normalize(cls_ref[ii], dim=-1)).sum(-1).numpy()
    return {"uids": uids, "rows": rows, "tokens": torch.from_numpy(tokens),
            "cls_cos": torch.from_numpy(cls_cos), "n_jpeg_absent": len(absent),
            "grid_native": [32, 32], "lattice": "8x8",
            "token_source": "dinov3_vit7b16 x_norm_patchtokens @518 (CLS/registers excluded), "
                            "32x32 -> 8x8 exact block means, fp16 un-normalized",
            "contract": CONTRACT, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, None


def cmd_run(a):
    import torch
    vidx = X.load_index()
    stems = part_filter(sample_stems(vidx), a.part)
    idx = load_index()
    todo = [s for s in stems if not (s in idx and os.path.exists(os.path.join(idx[s], s + SUFFIX)))]
    if a.reverse:
        todo = todo[::-1]          # a helper worker eats the same list from the other end
    log(f"{len(stems)} shards with sample sidecars in part {a.part or 'all'}; {len(todo)} to do{' (reverse)' if a.reverse else ''}")
    if not todo:
        return
    model, E7, prov = build_model()
    log(f"model ready: {prov}")
    t0, n_rows, n_bad = time.time(), 0, 0
    for k, stem in enumerate(todo):
        root = X.pick_root()
        d = os.path.join(root, SUBDIR)
        os.makedirs(d, exist_ok=True)
        idx = load_index()
        if stem in idx and os.path.exists(os.path.join(idx[stem], stem + SUFFIX)):
            continue               # done by the other worker meanwhile
        rec, why = process_stem(stem, vidx, model, E7, a.batch)
        if rec is None:
            log(f"[{k + 1}/{len(todo)}] {stem}: SKIP ({why})")
            continue
        rec["provenance"] = prov
        p = os.path.join(d, stem + SUFFIX)
        torch.save(rec, p + ".tmp"); os.replace(p + ".tmp", p)
        idx = update_index(stem, d)          # lock-safe merge (the 14:16 patch had hit the wrong lines)
        cc = rec["cls_cos"].numpy()
        cc = cc[np.isfinite(cc)]
        n_rows += len(rec["rows"]); n_bad += int((cc < 0.999).sum()) if cc.size else 0
        log(f"[{k + 1}/{len(todo)}] {stem}: {len(rec['rows'])} rows, cls_cos min {cc.min() if cc.size else float('nan'):.5f}, "
            f"absent {rec['n_jpeg_absent']}; cum {n_rows:,} rows, {n_bad} rows cls_cos<0.999, "
            f"{n_rows / (time.time() - t0):.1f} img/s -> {root}")
    log("DONE")


def cmd_selftest(a):
    import torch
    t = torch.randn(2, 1024, 8)
    p8 = PTL.pool_grid_tokens(t, grid_hw=(32, 32), out_hw=(8, 8))
    g = t.reshape(2, 32, 32, 8)
    assert torch.allclose(p8[0, 9], g[0, 4:8, 4:8].reshape(-1, 8).mean(0), atol=1e-5)
    p4 = PTL.pool_grid_tokens(t, grid_hw=(32, 32), out_hw=(4, 4))
    p4b = p8.reshape(2, 4, 2, 4, 2, 8).mean((2, 4)).reshape(2, 16, 8)
    assert torch.allclose(p4, p4b, atol=1e-5)          # 8x8 -> 4x4 == Layer-A pooling exactly
    vidx = X.load_index()
    log(f"selftest PASS (pooling exact; {len(sample_stems(vidx))} sample sidecars on disk)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--batch", type=int, default=16)
    r.add_argument("--part", default=None, help='static split "residues/N", e.g. "0,1/3"')
    r.add_argument("--reverse", action="store_true", help="process the todo list from the end (helper worker)")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
