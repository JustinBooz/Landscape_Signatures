"""Offline cross-extractor test for the --expansion (WS-C single-frame) mode.

The v2/D16 schema helpers are DUPLICATED VERBATIM across the extractors (the
established convention in this directory — no shared import module, so a LIVE
extractor never gains a new import dependency). Duplication drifts. This test
drives the SAME synthetic tars through EVERY extractor's real helpers and
asserts they agree, so a fix applied to one and forgotten in another fails here.

  extract_aim_embeddings.py      owned, PATCHED
  extract_vjepa2_embeddings.py   owned, PATCHED
  extract_7b_embeddings.py       PATCHED (2026-07-17) — the mode is now REQUIRED
                                 here too. The file is LIVE under v2stream-7b;
                                 edits land in the FILE only and the running
                                 unit picks them up on relaunch.

No model, no GPU, no weights, no network. Never touches v2_data/ or any
production shard.

  conda run -n baukultur_vpr python scripts/archive_ingestion/_test_expansion_mode.py
"""
import io
import json
import os
import shutil
import sys
import tarfile
import importlib.util

# In-process decode, tiny batches, no GPU. MUST be set BEFORE the extractors are
# loaded — each reads these at import. Workers=0 is not just speed: these modules
# are loaded via importlib under a synthetic name, which a spawned DataLoader
# worker cannot re-import.
os.environ["AIM_WORKERS"] = "0"
os.environ["AIM_BATCH"] = "2"
os.environ["VJEPA_WORKERS"] = "0"
os.environ["VJEPA_BATCH"] = "2"
os.environ["EXTRACT_NUM_WORKERS"] = "0"      # the 7B's knob
os.environ["EXTRACT_BATCH_SIZE"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_TEST_ROOT", "/tmp/expansion_mode_test/work")

# (module alias, path, is_owned) — owned modules MUST have the mode. ALL THREE
# are owned since the 7B port landed (2026-07-17): a missing mode is a FAILURE
# everywhere, never a skip.
#
# EXP_TEST_7B overrides the 7B path. It existed so the PATCH could be verified
# against a scratch copy BEFORE it was applied to the live file; kept for
# verifying future edits the same way. Unset = the in-repo file.
EXTRACTORS = [
    ("aim", os.path.join(HERE, "extract_aim_embeddings.py"), True),
    ("vjepa2", os.path.join(HERE, "extract_vjepa2_embeddings.py"), True),
    ("s7b", os.environ.get("EXP_TEST_7B",
                           os.path.join(HERE, "extract_7b_embeddings.py")), True),
]

PASS, FAIL, SKIP = [], [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          f"{(' — ' + detail) if detail and not cond else ''}")


def expect_exit(name, fn, needle):
    try:
        fn()
    except SystemExit as e:
        check(name, needle in str(e), f"message lacked {needle!r}: {str(e)[:160]}")
        return
    except Exception as e:
        check(name, False, f"raised {type(e).__name__}: {e}")
        return
    check(name, False, "no SystemExit raised")


def load_mod(alias, path):
    spec = importlib.util.spec_from_file_location(alias, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def jpg(w=518, h=518, seed=0):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(
        buf, format="JPEG", quality=90)
    return buf.getvalue()


def _add(tf, name, b):
    ti = tarfile.TarInfo(name); ti.size = len(b)
    tf.addfile(ti, io.BytesIO(b))


def make_pair_tar(path, n_pairs=3, meta=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tarfile.open(path, "w") as tf:
        for i in range(n_pairs):
            k = f"s{i:03d}"
            _add(tf, f"{k}.img1.jpg", jpg(seed=i))
            _add(tf, f"{k}.img2.jpg", jpg(seed=100 + i))
            if meta:
                _add(tf, f"{k}.meta.json",
                     json.dumps({"lat": 46.8 + i * 0.01, "lon": 8.2 + i * 0.01}).encode())


def make_single_tar(path, n=3, meta=True, dup_key=False, also_pair=False, bare=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    suf = "jpg" if bare else "img.jpg"
    with tarfile.open(path, "w") as tf:
        for i in range(n):
            k = f"e{i:03d}"
            _add(tf, f"{k}.{suf}", jpg(seed=i))
            if meta:
                _add(tf, f"{k}.meta.json",
                     json.dumps({"lat": 46.8 + i * 0.01, "lon": 8.2 + i * 0.01}).encode())
        if dup_key:
            _add(tf, f"e000.{suf}", jpg(seed=77))
        if also_pair:
            _add(tf, "p000.img1.jpg", jpg(seed=88))


def main():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    pair = f"{ROOT}/pair/corrected-000.tar"
    single = f"{ROOT}/exp/expansion-000.tar"
    nometa = f"{ROOT}/nometa/expansion-nometa.tar"
    amb = f"{ROOT}/amb/expansion-amb.tar"
    bare = f"{ROOT}/bare/expansion-bare.tar"
    dup = f"{ROOT}/dup/expansion-dup.tar"
    make_pair_tar(pair, 3)
    make_single_tar(single, 3)
    make_single_tar(nometa, 3, meta=False)     # pins the C9 divergence below
    make_single_tar(amb, 2, also_pair=True)
    make_single_tar(bare, 2, bare=True)
    make_single_tar(dup, 2, dup_key=True)

    # C9 is NOT uniform across the extractors, and that is deliberate + documented:
    #   aim / vjepa2  decode defaults a missing meta.json to b"{}" -> sample KEPT
    #   7B            to_tuple('img.jpg','meta.json','__key__')    -> sample DROPPED
    # So the single-frame expectation is n_img for the first two and n_img_meta
    # for the 7B. Applying "rows == n_img_members" literally to the 7B would
    # quarantine every shard containing a meta-less frame. Pinned here so the
    # divergence can never be "tidied up" into a silent bug.
    C9_KEEPS_METALESS = {"aim": True, "vjepa2": True, "s7b": False}

    results = {}
    for alias, path, owned in EXTRACTORS:
        print(f"\n[{alias}] {path}")
        try:
            m = load_mod(alias, path)
        except Exception as e:
            check(f"{alias}: module imports offline", False, f"{type(e).__name__}: {e}")
            continue
        has_mode = all(hasattr(m, a) for a in
                       ("classify_tar_schema", "v2_check_declared_schema",
                        "expected_rows_for", "decode_sample_single", "collate_single_fn"))
        if not owned and not has_mode:
            msg = (f"{alias}: --expansion mode NOT APPLIED — expected: "
                   f"{os.path.basename(path)} is LIVE under v2stream-7b and is patched only "
                   f"during a restart window. Re-run this test after applying the diff.")
            print(f"  SKIP  {msg}")
            SKIP.append(msg)
            continue
        check(f"{alias}: exposes the expansion-mode API", has_mode)
        if not has_mode:
            continue

        # --- schema classification (namelist is the classifier) --------------
        sp = m.scan_tar_complete_pairs(pair)
        ss = m.scan_tar_complete_pairs(single)
        check(f"{alias}: pair tar -> complete=3, n_img=0",
              (sp.complete, sp.n_img1, sp.n_img) == (3, 3, 0),
              f"got {(sp.complete, sp.n_img1, sp.n_img)}")
        check(f"{alias}: single tar -> n_img=3, n_img_keys=3, zero pairs",
              (ss.n_img, ss.n_img_keys, ss.complete, ss.n_img1) == (3, 3, 0, 0),
              f"got {(ss.n_img, ss.n_img_keys, ss.complete, ss.n_img1)}")
        check(f"{alias}: classify pair -> 'pair'",
              m.classify_tar_schema(pair, sp) == m.SCHEMA_PAIR)
        check(f"{alias}: classify single -> 'single'",
              m.classify_tar_schema(single, ss) == m.SCHEMA_SINGLE)

        # --- THE invariant ---------------------------------------------------
        check(f"{alias}: expected rows, pair == 2 * complete_pairs == 6",
              m.expected_rows_for(pair, sp, m.SCHEMA_PAIR) == 6)
        check(f"{alias}: expected rows, single == n_img == 3 (NOT 2*n_img)",
              m.expected_rows_for(single, ss, m.SCHEMA_SINGLE) == 3)

        # --- mis-inference is a hard error, both directions -------------------
        expect_exit(f"{alias}: single tar without --expansion REFUSED (C10)",
                    lambda: m.v2_check_declared_schema(single, ss, False),
                    "SINGLE-frame (expansion) tar")
        expect_exit(f"{alias}: pair tar WITH --expansion REFUSED (C10-inverse)",
                    lambda: m.v2_check_declared_schema(pair, sp, True),
                    "this is a PAIR tar")
        check(f"{alias}: declared==measured passes (single)",
              m.v2_check_declared_schema(single, ss, True) == m.SCHEMA_SINGLE)
        check(f"{alias}: declared==measured passes (pair)",
              m.v2_check_declared_schema(pair, sp, False) == m.SCHEMA_PAIR)
        expect_exit(f"{alias}: ambiguous tar (img1 + img) REFUSED",
                    lambda: m.classify_tar_schema(amb, m.scan_tar_complete_pairs(amb)),
                    "AMBIGUOUS")
        expect_exit(f"{alias}: unrecognized bare '<key>.jpg' REFUSED",
                    lambda: m.classify_tar_schema(bare, m.scan_tar_complete_pairs(bare)),
                    "UNRECOGNIZED")
        sd = m.scan_tar_complete_pairs(dup)
        expect_exit(f"{alias}: duplicate expansion keys REFUSED",
                    lambda: m.expected_rows_for(dup, sd, m.SCHEMA_SINGLE),
                    "duplicate keys")

        # --- decode/collate bound by identity (spawn-worker safety) ----------
        # The pair decoder's NAME differs by extractor (7B: decode_sample;
        # aim/vjepa2: decode_sample_raw) — resolve it rather than assume.
        pair_decode = getattr(m, "decode_sample_raw", None) or getattr(m, "decode_sample")
        check(f"{alias}: single/pair decoders are distinct module-level fns",
              m.decode_sample_single is not pair_decode
              and m.decode_sample_single.__module__ == pair_decode.__module__)
        # collate arity also differs: aim/vjepa2 carry __url__ per sample (chunked
        # multi-shard loaders); the 7B runs one tar per loader and does not.
        torch = __import__("torch")
        with_url = alias != "s7b"
        b = [((torch.zeros(3, 4, 4, dtype=torch.uint8), 0.1, 0.2, f"k{i}", "u")
              if with_url else
              (torch.zeros(3, 4, 4, dtype=torch.uint8), 0.1, 0.2, f"k{i}"))
             for i in range(3)]
        out = m.collate_single_fn(b)
        imgs, coords, keys, types = out[0], out[1], out[2], out[3]
        check(f"{alias}: collate_single_fn -> 1 row/sample, image_type all 'img'",
              imgs.shape[0] == 3 and list(types) == ["img"] * 3
              and list(keys) == ["k0", "k1", "k2"] and coords.shape == (3, 2),
              f"{imgs.shape} {list(types)}")

        # --- CLI -------------------------------------------------------------
        check(f"{alias}: constants pinned (member/type/rows-per-sample)",
              m.SINGLE_MEMBER == "img.jpg" and m.SINGLE_IMAGE_TYPE == "img"
              and m.ROWS_PER_SAMPLE[m.SCHEMA_SINGLE] == 1
              and m.ROWS_PER_SAMPLE[m.SCHEMA_PAIR] == 2)
        check(f"{alias}: TarScan field set is the shared 6-field one",
              m.TarScan._FIELDS == ("complete", "n_img1", "n_jpg", "n_img",
                                    "n_img_keys", "n_img_meta"),
              str(m.TarScan._FIELDS))

        # --- C9 divergence: the expectation follows THIS extractor's decode ---
        sn = m.scan_tar_complete_pairs(nometa)
        check(f"{alias}: meta-less single tar scans n_img=3, n_img_meta=0",
              (sn.n_img, sn.n_img_meta) == (3, 0), f"got {(sn.n_img, sn.n_img_meta)}")
        want = 3 if C9_KEEPS_METALESS[alias] else 0
        got = m.expected_rows_for(nometa, sn, m.SCHEMA_SINGLE)
        check(f"{alias}: meta-less expansion rows == {want} "
              f"({'C9 KEEPS the sample' if C9_KEEPS_METALESS[alias] else 'C9 DROPS it'})",
              got == want, f"expected {want}, got {got}")

        # --- END-TO-END through the REAL shard-processing entry point --------
        # STUB embed: no model, no GPU, no weights. Proves the row count the
        # extractor actually WRITES, not just the one it predicts.
        torch = __import__("torch")
        STUB_DIM = 7                      # deliberately not any real backbone width
        out_s = f"{ROOT}/out/{alias}/single"
        out_p = f"{ROOT}/out/{alias}/pair"
        os.makedirs(out_s, exist_ok=True)
        os.makedirs(out_p, exist_ok=True)
        seen = {"n": 0}

        def stub(imgs, *a, **k):
            n = imgs.shape[0]
            seen["n"] += n
            return torch.nn.functional.normalize(
                torch.arange(n * STUB_DIM, dtype=torch.float32).reshape(n, STUB_DIM),
                p=2, dim=-1)

        # Point every width guard at the stub width, so the guards stay ARMED
        # (a real dim mismatch still asserts) instead of being bypassed.
        if hasattr(m, "EXPECTED_DIM"):
            m.EXPECTED_DIM = STUB_DIM          # vjepa2 finalize asserts this
        if hasattr(m, "_RESOLVED_DIM"):
            m._RESOLVED_DIM = STUB_DIM         # aim finalize asserts this

        if hasattr(m, "process_shard"):        # the 7B: one tar per call
            saved, failed, rows = m.process_shard(
                stub, single, out_s, m.expected_rows_for(single, ss, m.SCHEMA_SINGLE),
                True, batch_size=2, num_workers=0, shard_name="expansion-000",
                schema=m.SCHEMA_SINGLE, reconcile_detail="schema=single")
            blob = (torch.load(os.path.join(out_s, "expansion-000.pt"), weights_only=False)
                    if saved else None)
            seen_single = seen["n"]
            seen["n"] = 0
            saved_p, failed_p, rows_p = m.process_shard(
                stub, pair, out_p, m.expected_rows_for(pair, sp, m.SCHEMA_PAIR),
                True, batch_size=2, num_workers=0, shard_name="corrected-000",
                schema=m.SCHEMA_PAIR, reconcile_detail="schema=pair")
            blob_p = (torch.load(os.path.join(out_p, "corrected-000.pt"), weights_only=False)
                      if saved_p else None)
        else:                                   # aim / vjepa2: chunked
            m.embed_pooled = (lambda model, imgs, fixed_n=None: stub(imgs))
            m.embed_image_path = (lambda model, imgs, fixed_n=None: stub(imgs))
            m._RESOLVED_DIM = STUB_DIM
            dev = torch.device("cpu")
            saved, failed = m.process_chunk(
                None, dev, [("expansion-000.tar", single)], 0, 1, 0.0,
                output_dir=out_s, v2_mode=True, expansion=True,
                **({"dtype": torch.float32} if alias == "aim" else {}))
            blob = (torch.load(os.path.join(out_s, "expansion-000.pt"), weights_only=False)
                    if saved else None)
            seen_single = seen["n"]
            seen["n"] = 0
            saved_p, failed_p = m.process_chunk(
                None, dev, [("corrected-000.tar", pair)], 0, 1, 0.0,
                output_dir=out_p, v2_mode=True, expansion=False,
                **({"dtype": torch.float32} if alias == "aim" else {}))
            blob_p = (torch.load(os.path.join(out_p, "corrected-000.pt"), weights_only=False)
                      if saved_p else None)

        check(f"{alias}: E2E single tar SAVED with 3 rows == n_img (stub saw 3 frames)",
              blob is not None and blob["embeddings"].shape[0] == 3 and seen_single == 3,
              f"saved={saved} rows={None if blob is None else blob['embeddings'].shape[0]} "
              f"stub_saw={seen_single}")
        check(f"{alias}: E2E single image_type is all 'img'",
              blob is not None and list(blob["image_type"]) == ["img"] * 3,
              str(None if blob is None else list(blob["image_type"])))
        check(f"{alias}: E2E single sample_keys are one-per-frame",
              blob is not None and sorted(blob["sample_keys"]) == ["e000", "e001", "e002"],
              str(None if blob is None else blob["sample_keys"]))
        check(f"{alias}: E2E PAIR tar STILL WORKS unchanged (6 rows, img1/img2)",
              blob_p is not None and blob_p["embeddings"].shape[0] == 6
              and sorted(set(blob_p["image_type"])) == ["img1", "img2"],
              f"saved={saved_p} "
              f"rows={None if blob_p is None else blob_p['embeddings'].shape[0]}")

        results[alias] = {
            "pair_rows": m.expected_rows_for(pair, sp, m.SCHEMA_PAIR),
            "single_rows": m.expected_rows_for(single, ss, m.SCHEMA_SINGLE),
            "single_member": m.SINGLE_MEMBER,
            "single_type": m.SINGLE_IMAGE_TYPE,
            "rows_per_sample": dict(m.ROWS_PER_SAMPLE),
            "tarscan_fields": m.TarScan._FIELDS,
        }

    # --- PARITY: the duplicated helpers must not drift ----------------------
    print("\n[parity] duplicated helpers agree across every patched extractor")
    if len(results) >= 2:
        ref_alias, ref = sorted(results.items())[0]
        for alias, r in sorted(results.items())[1:]:
            check(f"parity {ref_alias} vs {alias}: identical schema verdicts", r == ref,
                  f"{ref} != {r}")
    else:
        check("parity needs >=2 patched extractors", False,
              f"only {sorted(results)} exposed the mode")

    print(f"\n{'=' * 64}\n{len(PASS)} passed, {len(FAIL)} failed, {len(SKIP)} skipped")
    for s in SKIP:
        print(f"SKIPPED: {s}")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
