"""Offline CPU integration check: patch-token glue inside the AIM and V-JEPA2
finalize_chunk_shards paths, with stub embeddings/tokens (no model, no GPU)."""
import os
import sys
import tempfile

import torch

sys.path.insert(0, "/home/jubooz/landscape_signatures/scripts/archive_ingestion")
import patch_token_layers as ptl                    # noqa: E402
import extract_vjepa2_embeddings as ev              # noqa: E402
import extract_aim_embeddings as ea                 # noqa: E402

fails = []


def check(name, ok):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    if not ok:
        fails.append(name)


def run_case(mod, dim, label):
    td = tempfile.mkdtemp()
    uid_file = os.path.join(td, "uids.txt")
    with open(uid_file, "w") as f:
        f.write("a::img2\n")
    cfg = ptl.PatchConfig(True, "integration-test", uid_file, out_dim=16)
    rt = ptl.build_runtime(cfg, dim_in=32, output_dir=td, backbone=label,
                           token_source="stub", log=lambda *_: None)
    # one fake pair shard: 2 samples -> 4 rows, 8x8 token grid, D=32
    keys = ["a", "a", "b", "b"]
    types = ["img1", "img2", "img1", "img2"]
    tok = torch.randn(4, 64, 32)
    pa, pfull = rt.batch_products(tok, keys, types)
    d = {"embs": [torch.randn(1, dim, dtype=torch.float32) for _ in range(4)],
         "coords": [torch.zeros(1, 2) for _ in range(4)],
         "keys": list(keys), "types": list(types),
         "patch_a": [pa[r].unsqueeze(0) for r in range(4)],
         "patch_full": [(u, k, t, tk) for (_r, u, k, t, tk) in pfull]}
    url = os.path.join(td, "corrected-x.tar")
    saved, failed = mod.finalize_chunk_shards(
        {url: d}, [("corrected-x.tar", url)], td,
        {"corrected-x.tar": 4}, None, True, patch_rt=rt)
    check(f"{label}: shard saved cleanly", saved == 1 and failed == 0)
    a = torch.load(ptl.layer_a_path(td, "corrected-x"), map_location="cpu")
    check(f"{label}: layer A rows aligned with embedding rows",
          a["tokens"].shape == (4, 16, 16) and a["sample_keys"] == keys
          and a["image_type"] == types)
    b = torch.load(ptl.layer_b_path(td, "corrected-x"), map_location="cpu")
    check(f"{label}: layer B holds exactly the sampled uid",
          b["uids"] == ["a::img2"] and b["tokens"].shape == (1, 64, 16))
    # a failed shard (row mismatch -> .pt.partial) must get NO sidecars
    url2 = os.path.join(td, "corrected-y.tar")
    d2 = {k: (v[:2] if isinstance(v, list) else v) for k, v in d.items()}
    saved2, failed2 = mod.finalize_chunk_shards(
        {url2: d2}, [("corrected-y.tar", url2)], td,
        {"corrected-y.tar": 4}, None, True, patch_rt=rt)
    check(f"{label}: partial shard -> failed, no patch sidecar",
          failed2 == 1 and not os.path.exists(ptl.layer_a_path(td, "corrected-y")))
    # legacy signature (no patch_rt) still works byte-compatibly
    url3 = os.path.join(td, "corrected-z.tar")
    saved3, failed3 = mod.finalize_chunk_shards(
        {url3: {"embs": d["embs"], "coords": d["coords"],
                "keys": d["keys"], "types": d["types"]}},
        [("corrected-z.tar", url3)], td, {"corrected-z.tar": 4}, None, True)
    check(f"{label}: legacy call path (no patch_rt) unchanged",
          saved3 == 1 and failed3 == 0
          and not os.path.exists(ptl.layer_a_path(td, "corrected-z")))


run_case(ev, ev.EXPECTED_DIM, "vjepa2")
run_case(ea, 4096, "aim")

# 7B collector path: _write_patch_sidecars never raises out
td = tempfile.mkdtemp()
import extract_7b_embeddings as e7                  # noqa: E402
cfg = ptl.PatchConfig(True, "integration-test", None, out_dim=16)
rt = ptl.build_runtime(cfg, dim_in=32, output_dir=td, backbone="7b",
                       token_source="stub", log=lambda *_: None)
ctx = rt.new_collector()
pa, pfull = rt.batch_products(torch.randn(2, 64, 32), ["k", "k"], ["img1", "img2"])
ctx.add(pa, ["k", "k"], ["img1", "img2"], pfull)
e7._write_patch_sidecars(ctx, td, "corrected-w")
check("7b: collector sidecar written via _write_patch_sidecars",
      ptl.sidecar_rows(ptl.layer_a_path(td, "corrected-w"))[0] == 2)


class Boom:
    def write(self, *a, **k):
        raise RuntimeError("boom")


try:
    e7._write_patch_sidecars(Boom(), td, "corrected-w")
    check("7b: sidecar failure swallowed (shard must not fail)", True)
except Exception:
    check("7b: sidecar failure swallowed (shard must not fail)", False)

print("PASS" if not fails else f"FAIL: {fails}")
sys.exit(1 if fails else 0)
