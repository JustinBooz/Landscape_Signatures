"""Offline unit test for extract_aim_embeddings.py — the v2/D16 contract.

Builds synthetic mini-tars and drives the REAL enumeration / scan / chunk /
finalize code paths with a STUB embed fn (no AIM weights, no GPU, CPU only).
Never touches v2_data/ or any production shard.

  conda run -n baukultur_vpr python scripts/archive_ingestion/_test_extract_aim_v2.py
"""
import io
import json
import os
import shutil
import sys
import tarfile
import importlib.util

os.environ["AIM_WORKERS"] = "0"      # in-process decode: no spawn, no pin_memory
os.environ["AIM_BATCH"] = "2"
os.environ["AIM_CHUNK"] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from PIL import Image

SRC = "/home/jubooz/landscape_signatures/scripts/archive_ingestion/extract_aim_embeddings.py"
ROOT = os.environ.get("AIM_TEST_ROOT", "/tmp/aim_v2_contract_test/work")
STUB_DIM = 7          # deliberately NOT a real AIM width — proves nothing is hardcoded


def load_mod():
    spec = importlib.util.spec_from_file_location("aimx", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def jpg(w=518, h=518, seed=0):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(
        buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_pair_tar(path, n_pairs, meta=True, extra_orphan=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tarfile.open(path, "w") as tf:
        for i in range(n_pairs):
            key = f"s{i:03d}"
            for suf, b in ((f"{key}.img1.jpg", jpg(seed=i)),
                           (f"{key}.img2.jpg", jpg(seed=100 + i))):
                ti = tarfile.TarInfo(suf); ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
            if meta:
                mb = json.dumps({"lat": 46.8 + i * 0.01, "lon": 8.2 + i * 0.01}).encode()
                ti = tarfile.TarInfo(f"{key}.meta.json"); ti.size = len(mb)
                tf.addfile(ti, io.BytesIO(mb))
        if extra_orphan:                      # img1 with no img2 -> not a complete pair
            b = jpg(seed=999)
            ti = tarfile.TarInfo("orphan.img1.jpg"); ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def make_single_frame_tar(path, n=3, meta=True, dup_key=False, also_pair=False,
                          bare_jpg=False):
    """The WS-C expansion schema: one '<key>.img.jpg' member per sample.

    dup_key   repeat a key -> n_img != n_img_keys (a writer defect)
    also_pair add an .img1.jpg member -> AMBIGUOUS tar
    bare_jpg  emit '<key>.jpg' instead -> UNRECOGNIZED schema
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    suffix = "jpg" if bare_jpg else "img.jpg"
    with tarfile.open(path, "w") as tf:
        for i in range(n):
            key = f"e{i:03d}"
            b = jpg(seed=i)
            ti = tarfile.TarInfo(f"{key}.{suffix}"); ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
            if meta:
                mb = json.dumps({"lat": 46.8 + i * 0.01, "lon": 8.2 + i * 0.01}).encode()
                ti = tarfile.TarInfo(f"{key}.meta.json"); ti.size = len(mb)
                tf.addfile(ti, io.BytesIO(mb))
        if dup_key:                          # same key twice -> ambiguous row count
            b = jpg(seed=77)
            ti = tarfile.TarInfo(f"e000.{suffix}"); ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        if also_pair:                        # pair AND single members in one tar
            b = jpg(seed=88)
            ti = tarfile.TarInfo("p000.img1.jpg"); ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{(' — ' + detail) if detail and not cond else ''}")


def expect_exit(name, fn, needle):
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        check(name, needle in msg, f"message lacked {needle!r}: {msg[:160]}")
        return
    except Exception as e:
        check(name, False, f"raised {type(e).__name__}: {e}")
        return
    check(name, False, "no SystemExit raised")


def main():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    m = load_mod()

    # ---- fixtures --------------------------------------------------------
    fov90 = f"{ROOT}/crops/fov90/corrected-000.tar"
    fov72 = f"{ROOT}/crops/fov72/corrected-000.tar"       # SAME basename: dual-FOV twin
    make_pair_tar(fov90, 3)
    make_pair_tar(fov72, 3, extra_orphan=True)            # orphan img1 must not count
    make_pair_tar(f"{ROOT}/v1/dataset-000.tar", 2)
    make_single_frame_tar(f"{ROOT}/exp/expansion-000.tar")
    make_pair_tar(f"{ROOT}/nometa/corrected-001.tar", 2, meta=False)
    out = f"{ROOT}/out"

    print("\n[1] v2 refusal rules")
    expect_exit("dataset-* basename REFUSED in --v2",
                lambda: m.discover_shards([f"{ROOT}/v1"], True), "dataset-")
    expect_exit("canonical v1 output dir REFUSED in --v2",
                lambda: m.v2_check_output_dir(
                    "/home/jubooz/landscape_signatures/training_data_vith16plus"),
                "REFUSED --output-dir")
    check("non-canonical output dir accepted", bool(m.v2_check_output_dir(out)))
    expect_exit("corrected-* REFUSED in legacy (--shard-dir without --v2)",
                lambda: m.discover_shards([f"{ROOT}/crops/fov90"], False), "[legacy] REFUSED")
    expect_exit("no --shard-dir REFUSED (no auto-scan exists)",
                lambda: m.discover_shards(None, True), "--shard-dir is REQUIRED")
    # C10: a single-frame tar in a run that did NOT declare --expansion is still
    # refused — the guard now names the flag instead of "not yet implemented".
    exp_tar = f"{ROOT}/exp/expansion-000.tar"
    expect_exit("expansion single-frame tar REFUSED without --expansion (C10)",
                lambda: m.v2_check_declared_schema(
                    exp_tar, m.scan_tar_complete_pairs(exp_tar), False),
                "SINGLE-frame (expansion) tar")

    print("\n[2] dual-FOV shard keys + tar scan")
    sm = m.discover_shards([f"{ROOT}/crops/fov90", f"{ROOT}/crops/fov72"], True)
    check("dual-FOV twins keyed distinctly (<parent>__<basename>)",
          sorted(sm) == ["fov72__corrected-000.tar", "fov90__corrected-000.tar"], str(sorted(sm)))
    s = m.scan_tar_complete_pairs(fov72)
    check("scan counts complete pairs only (orphan img1 excluded)",
          (s.complete, s.n_img1, s.n_jpg) == (3, 4, 7),
          f"got {(s.complete, s.n_img1, s.n_jpg)}")
    check("pair tar reports zero single-frame members", (s.n_img, s.n_img_keys) == (0, 0))
    s2 = m.scan_tar_complete_pairs(f"{ROOT}/nometa/corrected-001.tar")
    check("meta.json NOT required for a complete pair (C9 vith/vjepa2 convention)",
          s2.complete == 2)
    d = f"{ROOT}/collide"
    make_pair_tar(f"{d}/a/corrected-9.tar", 1)
    os.makedirs(f"{d}/b", exist_ok=True)
    shutil.copy(f"{d}/a/corrected-9.tar", f"{d}/b/corrected-9.tar")
    os.rename(f"{d}/b", f"{d}/a2"); os.rename(f"{d}/a2", f"{d}/b")   # keep dirs distinct
    check("distinct parent dirs -> no collision",
          len(m.discover_shards([f"{d}/a", f"{d}/b"], True)) == 2)

    print("\n[3] full-consumption run with a STUB embed (no model, no GPU)")
    calls = {"n": 0}

    def stub_embed(model, imgs, fixed_n=None):
        calls["n"] += imgs.shape[0]
        e = torch.arange(imgs.shape[0] * STUB_DIM, dtype=torch.float32).reshape(
            imgs.shape[0], STUB_DIM)
        return torch.nn.functional.normalize(e, p=2, dim=-1)

    m.embed_pooled = stub_embed
    m._RESOLVED_DIM = STUB_DIM
    dev = torch.device("cpu")
    shard_list = sorted(sm.items())
    saved, failed = m.process_chunk(None, dev, shard_list, 0, 1, 0.0,
                                    output_dir=out, v2_mode=True, dtype=torch.float32)
    check("both shards saved, zero failures", (saved, failed) == (2, 0), f"{(saved, failed)}")
    check("stub saw 12 images (2 shards x 3 pairs x 2)", calls["n"] == 12, str(calls["n"]))

    pts = sorted(os.path.basename(p) for p in
                 __import__("glob").glob(os.path.join(out, "*.pt")))
    check(".pt stems carry the FOV variant",
          pts == ["fov72__corrected-000.pt", "fov90__corrected-000.pt"], str(pts))
    blob = torch.load(os.path.join(out, "fov90__corrected-000.pt"), weights_only=False)
    check("schema == vith16plus (embeddings/coords/sample_keys/image_type)",
          sorted(blob) == ["coords", "embeddings", "image_type", "sample_keys"], str(sorted(blob)))
    check("embeddings bf16 [6, STUB_DIM]",
          blob["embeddings"].shape == (6, STUB_DIM) and blob["embeddings"].dtype == torch.bfloat16,
          f"{tuple(blob['embeddings'].shape)} {blob['embeddings'].dtype}")
    check("coords f32 [6,2]",
          blob["coords"].shape == (6, 2) and blob["coords"].dtype == torch.float32)
    check("rows are pair-interleaved (img1,img2,img1,...)",
          blob["image_type"] == ["img1", "img2"] * 3, str(blob["image_type"]))
    check("sample_keys paired per row",
          blob["sample_keys"] == ["s000", "s000", "s001", "s001", "s002", "s002"],
          str(blob["sample_keys"]))
    c = blob["coords"]
    check("coords L2-normalized into [-1,1] via the shared LV95 bounds",
          bool((c.abs() <= 1).all()) and torch.allclose(c[0], c[1]), str(c[0].tolist()))
    check("no failed_shards.txt on a clean run",
          not os.path.exists(os.path.join(out, m.FAILED_SHARDS_FILENAME)))

    print("\n[4] reconciliation ENFORCED in --v2 (rows != 2*complete_pairs)")
    out2 = f"{ROOT}/out2"
    real_scan = m.scan_tar_complete_pairs
    # inflate the pair count -> expected rows +2 -> reconciliation must fire
    m.scan_tar_complete_pairs = lambda p: real_scan(p)._replace(
        complete=real_scan(p).complete + 1)
    saved2, failed2 = m.process_chunk(None, dev, [shard_list[0]], 0, 1, 0.0,
                                      output_dir=out2, v2_mode=True, dtype=torch.float32)
    check("mismatch -> 0 saved, 1 failed", (saved2, failed2) == (0, 1), f"{(saved2, failed2)}")
    check("mismatch -> .pt.partial, no .pt",
          os.path.exists(os.path.join(out2, "fov72__corrected-000.pt.partial"))
          and not os.path.exists(os.path.join(out2, "fov72__corrected-000.pt")))
    txt = open(os.path.join(out2, m.FAILED_SHARDS_FILENAME)).read()
    check("mismatch recorded in failed_shards.txt", "reconciliation FAILED" in txt)

    print("\n[5] reconciliation is WARN-ONLY in legacy mode")
    out3 = f"{ROOT}/out3"
    saved3, failed3 = m.process_chunk(None, dev, [shard_list[0]], 0, 1, 0.0,
                                      output_dir=out3, v2_mode=False, dtype=torch.float32)
    check("legacy mismatch -> saved with a warning", (saved3, failed3) == (1, 0), f"{(saved3, failed3)}")
    check("legacy keeps the .pt", os.path.exists(os.path.join(out3, "fov72__corrected-000.pt")))
    check("legacy warning recorded",
          "WARN-ONLY row-count mismatch" in open(os.path.join(out3, m.FAILED_SHARDS_FILENAME)).read())
    m.scan_tar_complete_pairs = real_scan

    print("\n[6] mid-chunk exception -> NO partial .pt")
    out4 = f"{ROOT}/out4"

    def boom(model, imgs, fixed_n=None):
        raise RuntimeError("simulated CUDA fault")

    m.embed_pooled = boom
    saved4, failed4 = m.process_chunk(None, dev, shard_list, 0, 1, 0.0,
                                      output_dir=out4, v2_mode=True, dtype=torch.float32)
    check("exception -> 0 saved, 2 failed", (saved4, failed4) == (0, 2), f"{(saved4, failed4)}")
    check("exception -> no .pt written at all",
          __import__("glob").glob(os.path.join(out4, "*.pt")) == [])
    check("exception recorded as chunk aborted",
          "chunk aborted" in open(os.path.join(out4, m.FAILED_SHARDS_FILENAME)).read())
    m.embed_pooled = stub_embed

    print("\n[7] run manifest is written BEFORE any model load")
    out5 = f"{ROOT}/out5"

    class A:  # stand-in for the parsed argparse namespace
        pass
    a = A(); a.v2 = True; a.shard_dirs = [f"{ROOT}/crops/fov90"]; a.output_dir = out5
    p = m.write_run_manifest(out5, a, a.shard_dirs, ["corrected-000.tar"],
                             model_id="AIMv1 apple/aim-7B @224px native", weights_path="hf:apple/aim-7B",
                             dtype_policy="weights bf16; forward bf16; mean-pooled",
                             extra={"crop": m.CROP, "decode": "full-no-draft"})
    man = json.load(open(p))
    check("manifest names script/args/shard_dirs/model/dtype/torch/cuda",
          all(k in man for k in ("script", "args", "shard_dirs", "model_id", "dtype_policy",
                                "torch_version", "cuda_version", "n_tars_discovered")))
    check("manifest records the 224 native crop + no-draft decode",
          man["crop"] == 224 and man["decode"] == "full-no-draft")

    print("\n[8] transform geometry (224 native, framing == the other backbones)")
    t = m.aim_transform(jpg(518, 518, seed=3))
    check("518^2 crop -> uint8 CHW 3x224x224",
          tuple(t.shape) == (3, 224, 224) and t.dtype == torch.uint8, str(tuple(t.shape)))
    t2 = m.aim_transform(jpg(1024, 768, seed=4))
    check("non-square frame -> center square -> 224", tuple(t2.shape) == (3, 224, 224))
    check("CROP is AIM-native 224 (no 518, no pos-embed interpolation)", m.CROP == 224)
    # NB: ratio 1.0 is a DELIBERATE deviation from ml-aim's own val_transforms,
    # which uses ratio 0.875 (Resize(256)+CenterCrop(224), verified in
    # aim/v1/torch/data.py). The framing contract — every backbone sees the SAME
    # center square — outranks matching upstream's zoom. An earlier version of
    # this check was named "val_transforms geometry", which was factually wrong.
    check("resize ratio 1.0 = same center square as 7b/vjepa2 (NOT val_transforms' 0.875)",
          m.RESIZE_SHORT == m.CROP)
    n = m.gpu_normalize(t.unsqueeze(0), torch.device("cpu"), torch.float32)
    check("GPU-normalize = /255 then ImageNet mean/std, f32",
          n.dtype == torch.float32 and bool(n.abs().max() < 3.0))
    # f32 tensors vs Python doubles: compare with a tolerance, never ==
    check("normalize consts are ImageNet (verified vs aim.v1.torch.data 2026-07-15)",
          torch.allclose(m.IMAGENET_MEAN.flatten(), torch.tensor([0.485, 0.456, 0.406]))
          and torch.allclose(m.IMAGENET_STD.flatten(), torch.tensor([0.229, 0.224, 0.225])))

    print("\n[9] registered readout — pinned from the aim-setup lane (2026-07-15)")
    check("pool blocks default = LAYERS_BEST 14-19 ('meanpool_best')",
          m.POOL_BLOCKS_DEFAULT == (14, 15, 16, 17, 18, 19), str(m.POOL_BLOCKS_DEFAULT))
    check("stop-at-block default = 19 = max(pool blocks) (blocks 20-31 never run)",
          m.STOP_AT_BLOCK_DEFAULT == 19 == max(m.POOL_BLOCKS_DEFAULT))
    check("parse_pool_blocks('14-19') -> the registered set",
          m.parse_pool_blocks("14-19") == m.POOL_BLOCKS_DEFAULT)
    check("parse_pool_blocks accepts a csv list and 'last'",
          m.parse_pool_blocks("14,15,16") == (14, 15, 16)
          and m.parse_pool_blocks("LAST") == "last")
    expect_exit("parse_pool_blocks rejects an inverted range",
                lambda: m.parse_pool_blocks("19-14"), "inverted")
    expect_exit("parse_pool_blocks rejects negative block ids",
                lambda: m.parse_pool_blocks("-3"), "0-indexed")

    ap = m.build_arg_parser()
    d = ap.parse_args(["--v2", "--shard-dir", f"{ROOT}/crops/fov90", "--output-dir", out])
    check("CLI default pooling = mean (attentive is diagnostic-only)", d.pooling == "mean")
    check("CLI default pool-blocks = 14-19", d.pool_blocks == "14-19")
    check("CLI default stop-at-block = 19", d.stop_at_block == 19)
    check("CLI default dtype = bf16 (bf16 weights + the REQUIRED sincos patch)",
          d.dtype == "bf16")
    check("CLI default arch = aim-7B-5B-imgs (not an HF hub id)",
          d.arch == "aim-7B-5B-imgs" and m.DEFAULT_ARCH == "aim-7B-5B-imgs")
    check("expect-dim defaults to None (width is READ from the checkpoint, never assumed)",
          d.expect_dim is None)

    print("\n[10] tag is variant-qualified (native4096 collides with DINOv3-7B's tag)")
    check("qualified_tag(4096) names the backbone",
          m.qualified_tag(4096) == "aim_v2/native4096", m.qualified_tag(4096))
    check("qualified_tag distinguishes AIM from 7b at the SAME width",
          m.qualified_tag(4096) != m.qualified_tag(4096, variant="7b_v2"))

    print("\n[11] readout guards refuse an incoherent forward BEFORE any weights load")
    def _main_with(argv):
        return m.main(ap.parse_args(argv))
    base = ["--v2", "--output-dir", f"{ROOT}/out9"]
    expect_exit("stop-at-block that cuts before a pooled block is REFUSED",
                lambda: _main_with(base + ["--stop-at-block", "13"]),
                "cuts the forward before pooled block 19")
    expect_exit("--pool-blocks last without --stop-at-block -1 is REFUSED",
                lambda: _main_with(base + ["--pool-blocks", "last"]),
                "needs the FULL forward")

    # the attentive path must SHOUT about IN-1k label contamination. Guards pass,
    # so main() proceeds to discover_shards and exits there (no --shard-dir).
    import logging as _lg
    recs = []

    class _Cap(_lg.Handler):
        def emit(self, r): recs.append(r.getMessage())

    h = _Cap(); m.logger.addHandler(h)
    try:
        _main_with(base + ["--pooling", "attentive"])
    except SystemExit:
        pass
    finally:
        m.logger.removeHandler(h)
    check("--pooling attentive warns it is IN-1k LABEL-TRAINED / diagnostic only",
          any("LABEL-TRAINED" in r and "DIAGNOSTIC ONLY" in r for r in recs),
          f"warnings seen: {recs[:3]}")

    # =====================================================================
    # [E] --expansion: the WS-C single-frame mode (v2/WSC_SCRAPE_SPEC.md).
    # ~6.6M single frames = >50% of the v2 corpus; the pair invariant
    # (rows == 2*complete_pairs) is WRONG for them and must never be applied.
    # =====================================================================
    print("\n[E1] single-frame tar scan + schema classification (namelist = the classifier)")
    edir = f"{ROOT}/expansion"
    make_single_frame_tar(f"{edir}/expansion-000.tar", n=3)
    make_single_frame_tar(f"{edir}/expansion-001.tar", n=2, meta=False)   # C9: no meta
    e0 = f"{edir}/expansion-000.tar"
    se = m.scan_tar_complete_pairs(e0)
    check("scan counts .img.jpg members + unique keys",
          (se.n_img, se.n_img_keys) == (3, 3), f"got {(se.n_img, se.n_img_keys)}")
    check("single-frame tar has ZERO pairs (pair fields are 0, not guessed)",
          (se.complete, se.n_img1) == (0, 0), f"got {(se.complete, se.n_img1)}")
    check("classify_tar_schema reads 'single' off the namelist alone",
          m.classify_tar_schema(e0, se) == m.SCHEMA_SINGLE)
    check("classify_tar_schema reads 'pair' off a pair tar",
          m.classify_tar_schema(fov90, m.scan_tar_complete_pairs(fov90)) == m.SCHEMA_PAIR)

    print("\n[E2] THE INVARIANT: rows == n_img for single, rows == 2*complete_pairs for pair")
    check("expansion expected rows == n_img members (NOT 2*n_img, NOT 2*complete_pairs)",
          m.expected_rows_for(e0, se, m.SCHEMA_SINGLE) == 3 == se.n_img,
          f"got {m.expected_rows_for(e0, se, m.SCHEMA_SINGLE)}")
    sp = m.scan_tar_complete_pairs(fov90)
    check("pair expected rows == 2 * complete_pairs (unchanged)",
          m.expected_rows_for(fov90, sp, m.SCHEMA_PAIR) == 6 == 2 * sp.complete,
          f"got {m.expected_rows_for(fov90, sp, m.SCHEMA_PAIR)}")

    print("\n[E3] a MIS-INFERRED schema is a hard error in BOTH directions")
    check("declared single + measured single -> agrees, returns 'single'",
          m.v2_check_declared_schema(e0, se, True) == m.SCHEMA_SINGLE)
    check("declared pair + measured pair -> agrees, returns 'pair'",
          m.v2_check_declared_schema(fov90, sp, False) == m.SCHEMA_PAIR)
    expect_exit("pair tar WITH --expansion is REFUSED (C10-inverse)",
                lambda: m.v2_check_declared_schema(fov90, sp, True), "this is a PAIR tar")
    make_single_frame_tar(f"{ROOT}/amb/expansion-amb.tar", n=2, also_pair=True)
    expect_exit("tar with BOTH .img1.jpg and .img.jpg is AMBIGUOUS -> hard error",
                lambda: m.classify_tar_schema(
                    f"{ROOT}/amb/expansion-amb.tar",
                    m.scan_tar_complete_pairs(f"{ROOT}/amb/expansion-amb.tar")),
                "AMBIGUOUS")
    make_single_frame_tar(f"{ROOT}/bare/expansion-bare.tar", n=2, bare_jpg=True)
    expect_exit("bare '<key>.jpg' (neither schema) -> UNRECOGNIZED hard error",
                lambda: m.classify_tar_schema(
                    f"{ROOT}/bare/expansion-bare.tar",
                    m.scan_tar_complete_pairs(f"{ROOT}/bare/expansion-bare.tar")),
                "UNRECOGNIZED")
    make_single_frame_tar(f"{ROOT}/dup/expansion-dup.tar", n=2, dup_key=True)
    sd = m.scan_tar_complete_pairs(f"{ROOT}/dup/expansion-dup.tar")
    check("duplicate-key tar: n_img > n_img_keys is DETECTED",
          (sd.n_img, sd.n_img_keys) == (3, 2), f"got {(sd.n_img, sd.n_img_keys)}")
    expect_exit("duplicate sample keys -> expected rows ambiguous -> hard error",
                lambda: m.expected_rows_for(f"{ROOT}/dup/expansion-dup.tar", sd,
                                            m.SCHEMA_SINGLE),
                "duplicate keys")

    print("\n[E4] the loader binds decode/collate BY IDENTITY (spawn workers re-import)")
    ld_p = m.make_loader([fov90], m.SCHEMA_PAIR)
    ld_s = m.make_loader([e0], m.SCHEMA_SINGLE)
    check("pair loader uses the pair collate; single loader uses the single collate",
          ld_p.collate_fn is m.collate_fn and ld_s.collate_fn is m.collate_single_fn)
    check("both decoders are distinct module-level fns (picklable by name, not a global)",
          m.decode_sample_single is not m.decode_sample_raw
          and m.decode_sample_single.__module__ == m.decode_sample_raw.__module__)
    check("batch is scaled so BOTH schemas forward the same 2*BATCH images/step",
          ld_p.batch_size * m.ROWS_PER_SAMPLE[m.SCHEMA_PAIR]
          == ld_s.batch_size * m.ROWS_PER_SAMPLE[m.SCHEMA_SINGLE] == 2 * m.BATCH,
          f"pair bs={ld_p.batch_size} single bs={ld_s.batch_size} BATCH={m.BATCH}")

    print("\n[E5] full single-frame run with the STUB embed (no model, no GPU)")
    oute = f"{ROOT}/out_exp"
    esm = m.discover_shards([edir], True)
    check("expansion tars enumerate under the v2 allow-list (expansion-* accepted)",
          sorted(esm) == ["expansion__expansion-000.tar", "expansion__expansion-001.tar"],
          str(sorted(esm)))
    calls["n"] = 0
    saved_e, failed_e = m.process_chunk(None, dev, sorted(esm.items()), 0, 1, 0.0,
                                        output_dir=oute, v2_mode=True,
                                        dtype=torch.float32, expansion=True)
    check("both expansion shards saved, zero failures", (saved_e, failed_e) == (2, 0),
          f"{(saved_e, failed_e)}")
    check("stub saw 5 images = 3 + 2 frames (ONE per sample, NOT doubled)",
          calls["n"] == 5, str(calls["n"]))
    be = torch.load(os.path.join(oute, "expansion__expansion-000.pt"), weights_only=False)
    check("expansion .pt schema == the pair schema (consumers join the same way)",
          sorted(be) == ["coords", "embeddings", "image_type", "sample_keys"], str(sorted(be)))
    check("ROWS == n_img members (3), not 2*n_img",
          be["embeddings"].shape == (3, STUB_DIM), str(tuple(be["embeddings"].shape)))
    check("image_type is the single literal 'img' (never img1/img2)",
          be["image_type"] == ["img", "img", "img"], str(be["image_type"]))
    check("one row per sample key, in tar order",
          be["sample_keys"] == ["e000", "e001", "e002"], str(be["sample_keys"]))
    check("coords f32 [3,2], normalized in range", be["coords"].shape == (3, 2)
          and be["coords"].dtype == torch.float32 and bool((be["coords"].abs() <= 1).all()))
    check("embeddings bf16", be["embeddings"].dtype == torch.bfloat16)
    b1 = torch.load(os.path.join(oute, "expansion__expansion-001.pt"), weights_only=False)
    check("meta-less expansion tar still yields rows (C9 — sample KEPT, coords 0)",
          b1["embeddings"].shape == (2, STUB_DIM) and b1["sample_keys"] == ["e000", "e001"],
          str(b1["sample_keys"]))
    check("no failed_shards.txt on a clean expansion run",
          not os.path.exists(os.path.join(oute, m.FAILED_SHARDS_FILENAME)))

    print("\n[E6] reconciliation is ENFORCED for single-frame tars too")
    oute2 = f"{ROOT}/out_exp2"
    real_scan2 = m.scan_tar_complete_pairs
    m.scan_tar_complete_pairs = lambda p: real_scan2(p)._replace(
        n_img=real_scan2(p).n_img + 1, n_img_keys=real_scan2(p).n_img_keys + 1)
    se2, fe2 = m.process_chunk(None, dev, [sorted(esm.items())[0]], 0, 1, 0.0,
                               output_dir=oute2, v2_mode=True, dtype=torch.float32,
                               expansion=True)
    check("single-frame mismatch -> 0 saved, 1 failed", (se2, fe2) == (0, 1), f"{(se2, fe2)}")
    check("single-frame mismatch -> .pt.partial, no .pt",
          os.path.exists(os.path.join(oute2, "expansion__expansion-000.pt.partial"))
          and not os.path.exists(os.path.join(oute2, "expansion__expansion-000.pt")))
    txte = open(os.path.join(oute2, m.FAILED_SHARDS_FILENAME)).read()
    check("failure names the SINGLE schema + its counts (not complete_pairs)",
          "reconciliation FAILED" in txte and "schema=single" in txte and "n_img=" in txte,
          txte[:200])
    m.scan_tar_complete_pairs = real_scan2

    print("\n[E7] a MIXED allow-list cannot be half-decoded — it is refused")
    expect_exit("pair tar inside an --expansion chunk -> hard error naming the tar",
                lambda: m.process_chunk(None, dev, [("fov90__corrected-000.tar", fov90)],
                                        0, 1, 0.0, output_dir=f"{ROOT}/out_mix",
                                        v2_mode=True, dtype=torch.float32, expansion=True),
                "this is a PAIR tar")
    expect_exit("single tar inside a PAIR chunk -> hard error naming the tar",
                lambda: m.process_chunk(None, dev, [("expansion__expansion-000.tar", e0)],
                                        0, 1, 0.0, output_dir=f"{ROOT}/out_mix",
                                        v2_mode=True, dtype=torch.float32, expansion=False),
                "SINGLE-frame (expansion) tar")

    print("\n[E8] CLI: --expansion is a declaration, and it requires --v2")
    import contextlib

    def expect_parser_error(name, argv, needle):
        _ap = m.build_arg_parser()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(buf):
                m.validate_cli(_ap.parse_args(argv), _ap)
        except SystemExit:
            check(name, needle in buf.getvalue(),
                  f"stderr lacked {needle!r}: {buf.getvalue()[-200:]}")
            return
        check(name, False, "no SystemExit raised")

    expect_parser_error("--expansion without --v2 is REFUSED",
                        ["--expansion", "--shard-dir", edir, "--output-dir", oute],
                        "--expansion requires --v2")
    dv2 = m.validate_cli(m.build_arg_parser().parse_args(
        ["--v2", "--expansion", "--shard-dir", edir, "--output-dir", oute]),
        m.build_arg_parser())
    check("--v2 --expansion parses and validates", dv2.expansion is True and dv2.v2 is True)
    check("CLI default is PAIR mode (expansion is opt-in, never inferred silently)",
          m.build_arg_parser().parse_args(
              ["--v2", "--shard-dir", edir, "--output-dir", oute]).expansion is False)

    print("\n[E9] the run manifest records the schema it actually ran")
    oute3 = f"{ROOT}/out_exp3"
    ae = A(); ae.v2 = True; ae.expansion = True; ae.shard_dirs = [edir]; ae.output_dir = oute3
    pe = m.write_run_manifest(oute3, ae, ae.shard_dirs, ["expansion-000.tar"],
                              model_id="AIMv1 @224", weights_path="url:x",
                              dtype_policy="bf16",
                              extra={"schema_mode": m.SCHEMA_SINGLE,
                                     "rows_per_sample": m.ROWS_PER_SAMPLE[m.SCHEMA_SINGLE],
                                     "reconciliation_invariant": "rows == n_img_members"})
    mane = json.load(open(pe))
    check("manifest names schema_mode=single, rows_per_sample=1, the invariant",
          mane["schema_mode"] == "single" and mane["rows_per_sample"] == 1
          and mane["reconciliation_invariant"] == "rows == n_img_members"
          and mane["args"]["expansion"] is True)

    print("\n[12] readout path on a TINY random-init AIM (real ml-aim classes, CPU, no weights)")
    try:
        from aim.v1.torch import models
    except ImportError as e:
        print(f"  SKIP  ml-aim not importable ({e}) — install per the extractor docstring")
        return 1 if FAIL else 0
    # Same classes/plumbing as the 7B (Transformer + AverageLayers + SinCosPosEmbed),
    # 6 blocks x width 32 instead of 32 x 4096. A fresh module: section [3] above
    # monkeypatched embed_pooled with the stub.
    r = load_mod()
    pre, trunk, head = models._aim(img_size=224, patch_size=14, embed_dim=32,
                                   num_blocks=6, num_heads=2, probe_layers=(2, 3, 4))
    tiny = models.AIM(pre, trunk, head).eval()
    x = torch.randn(2, 3, 224, 224)
    r._POOLING, r._POOL_BLOCKS = "mean", (2, 3, 4)     # stands in for 14-19 of 32

    got = []
    for stop in (-1, 4, 2):
        r._STOP_AT_BLOCK = stop
        got.append(len(r._forward_block_features(tiny, x)))
    check("--stop-at-block N computes exactly blocks 0..N (-1 = all)", got == [6, 5, 3], str(got))

    r._STOP_AT_BLOCK = 4
    e_stop = r.embed_pooled(tiny, x)
    r._STOP_AT_BLOCK = -1
    e_full = r.embed_pooled(tiny, x)
    check("stop-at-block readout is BIT-IDENTICAL to the full forward "
          "(blocks past the pool set are dead compute — the 37% saving is free)",
          torch.equal(e_stop, e_full), f"max|diff| = {(e_stop - e_full).abs().max()}")

    r._STOP_AT_BLOCK = 4
    feats = r._forward_block_features(tiny, x)
    ref = torch.stack([feats[i].float() for i in (2, 3, 4)], dim=-1).mean(dim=-1).mean(dim=1)
    ref = torch.nn.functional.normalize(ref, p=2, dim=-1)
    check("f32 commuted pooling == the lane's stack-then-pool (aim_common.readouts)",
          torch.allclose(e_stop, ref, atol=1e-6), f"max|diff| = {(e_stop - ref).abs().max()}")
    check("readout is f32 and L2-normalized",
          e_stop.dtype == torch.float32
          and torch.allclose(e_stop.norm(dim=-1), torch.ones(2), atol=1e-5))

    dim, ntok, nblk = r.resolve_dim(tiny, torch.device("cpu"), torch.float32)
    check("resolve_dim READS width/tokens/blocks off the live model (nothing hardcoded)",
          (dim, ntok, nblk) == (32, 256, 5), f"got {(dim, ntok, nblk)}")
    check("256 tokens @224 with patch-14 -> zero pos-embed interpolation", ntok == 256)

    r._POOL_BLOCKS, r._STOP_AT_BLOCK = "last", -1
    check("'last' (post_trunk_norm'd final block) differs from the mid-block readout",
          not torch.allclose(r.embed_pooled(tiny, x), e_full, atol=1e-4))

    r._POOL_BLOCKS, r._STOP_AT_BLOCK = (2, 3, 4), 2
    expect_exit("a forward too short for the pool set is REFUSED at warmup",
                lambda: r.resolve_dim(tiny, torch.device("cpu"), torch.float32),
                "cuts the forward before the pooled blocks")

    print(f"\n{'='*64}\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
