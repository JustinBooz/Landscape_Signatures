#!/usr/bin/env python
"""build_vitl_variant — materialise the FOURTH backbone variant `vitl_v2`
(user 2026-09-06 ~21:30, completeness pass) from the certified patch-stream CLS
gather, in the s02 data contract every downstream step reads:

  outputs_v2_vitl/manifest.parquet            byte copy of the 7B manifest (rows by 7B row)
  outputs_v2_vitl/geodata_enriched.parquet    hard link to the 7B sidecar (positional, 1:1)
  outputs_v2_vitl/labes/labes_enriched.parquet hard link to the 7B sidecar
  outputs_v2_vitl/embeddings_normed.mmap      float16 (N, 1024), L2-normed raw CLS
  outputs_v2_vitl/embeddings_normed_shape.json {"shape": [N, 1024], "dtype": "float16", "complete": true}
  outputs_v2_vitl/V2_ALIGNMENT_ATTESTED.marker  attestation (schema v2_alignment_attestation/v1)

Why rows are by 7B row: the gather (outputs_v2_vitl/cls_gather/cls_raw_by_7b_row.f16.mmap)
was written per shard with the sample keys verified against the 7B manifest
(gather_report.json: missing_shards [], key_mismatch_shards [], complete true).
The dedup selector, content gates and every image-level sidecar are therefore
inherited 1:1 (sae_fitpath.train_selector inherits by uid join anyway).

Self-check before the marker: 2,000 random rows — unit norms (|1 - n| < 2e-3) and
cos(normed, raw) > 0.999; zero-norm rows are counted and kept zero (the manifest's
is_zero_vector convention). Resumable: every artefact is skipped when present.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

R = "/home/jubooz/landscape_signatures"
GP = f"{R}/graph_pipeline"
SRC = f"{GP}/outputs_v2_7b"
OUT = f"{GP}/outputs_v2_vitl"
GATHER = f"{OUT}/cls_gather"
D = 1024
CHUNK = 200_000


def log(m):
    print(f"[vitl-build {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha1(path, limit=None):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        n = 0
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b); n += len(b)
            if limit and n >= limit:
                break
    return h.hexdigest()


def main():
    rep = json.load(open(f"{GATHER}/gather_report.json"))
    assert rep["complete"] and not rep["missing_shards"] and not rep["key_mismatch_shards"], rep
    N = int(rep["n_rows"])
    pres = np.load(f"{GATHER}/present.npy")
    assert len(pres) == N and bool(pres.all()), f"present rows {int(pres.sum())}/{N}"
    n7 = json.load(open(f"{SRC}/embeddings_normed_shape.json"))["shape"][0]
    assert n7 == N, (n7, N)
    os.makedirs(f"{OUT}/labes", exist_ok=True)

    # manifest: byte copy; sidecars: hard links (same filesystem; never edited in place)
    if not os.path.exists(f"{OUT}/manifest.parquet"):
        log("copying the 7B manifest")
        shutil.copyfile(f"{SRC}/manifest.parquet", f"{OUT}/manifest.parquet.tmp")
        os.replace(f"{OUT}/manifest.parquet.tmp", f"{OUT}/manifest.parquet")
    for rel in ("geodata_enriched.parquet", "labes/labes_enriched.parquet"):
        dst = f"{OUT}/{rel}"
        if not os.path.exists(dst):
            os.link(f"{SRC}/{rel}", dst)
            log(f"linked {rel}")

    src = np.memmap(f"{GATHER}/cls_raw_by_7b_row.f16.mmap", dtype=np.float16, mode="r", shape=(N, D))
    mm_path = f"{OUT}/embeddings_normed.mmap"
    shape_path = f"{OUT}/embeddings_normed_shape.json"
    done = os.path.exists(shape_path) and json.load(open(shape_path)).get("complete")
    n_zero = None
    if not done:
        log(f"normalising {N:,} x {D} rows -> {mm_path}")
        dst = np.memmap(mm_path + ".tmp", dtype=np.float16, mode="w+", shape=(N, D))
        n_zero = 0
        for s in range(0, N, CHUNK):
            X = np.asarray(src[s:s + CHUNK], dtype=np.float32)
            nrm = np.linalg.norm(X, axis=1)
            z = nrm == 0
            n_zero += int(z.sum())
            X /= np.maximum(nrm, 1e-12)[:, None]
            dst[s:s + CHUNK] = X.astype(np.float16)
            if (s // CHUNK) % 10 == 0:
                log(f"  {min(s + CHUNK, N):,}/{N:,}  zero-norm so far {n_zero}")
        dst.flush(); del dst
        os.replace(mm_path + ".tmp", mm_path)
        with open(shape_path, "w") as f:
            json.dump({"shape": [N, D], "dtype": "float16", "complete": True,
                       "source": "outputs_v2_vitl/cls_gather/cls_raw_by_7b_row.f16.mmap (L2-normed)",
                       "n_zero_norm_rows": n_zero}, f)
        log(f"wrote shape sidecar; zero-norm rows {n_zero}")

    # self-check
    mm = np.memmap(mm_path, dtype=np.float16, mode="r", shape=(N, D))
    assert os.path.getsize(mm_path) == N * D * 2, "mmap size != n*d*2"
    rng = np.random.default_rng(20260906)
    idx = np.sort(rng.choice(N, 2000, replace=False))
    A = np.asarray(mm[idx], np.float32); B = np.asarray(src[idx], np.float32)
    nrm = np.linalg.norm(A, axis=1); bn = np.linalg.norm(B, axis=1)
    ok = bn > 0
    cos = (A[ok] * B[ok]).sum(1) / (nrm[ok] * bn[ok])
    chk = {"n_checked": int(len(idx)), "norm_dev_max": float(np.abs(nrm[ok] - 1).max()),
           "cos_min": float(cos.min()), "zero_in_check": int((~ok).sum())}
    assert chk["norm_dev_max"] < 2e-3 and chk["cos_min"] > 0.999, chk
    log(f"self-check {chk}")

    marker = f"{OUT}/V2_ALIGNMENT_ATTESTED.marker"
    if not os.path.exists(marker):
        st = os.stat(f"{OUT}/manifest.parquet")
        att = {"schema": "v2_alignment_attestation/v1", "marker": "V2_ALIGNMENT_ATTESTED.marker",
               "generation": "v2", "variant": "vitl_v2",
               "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "manifest_path": "graph_pipeline/outputs_v2_vitl/manifest.parquet",
               "manifest_size": st.st_size, "manifest_mtime_ns": st.st_mtime_ns, "n_rows": N,
               "attests": "rows == 7B manifest rows by construction: the ViT-L CLS gather is keyed by "
                          "7B row with per-shard sample-key verification (cls_gather/gather_report.json); "
                          "manifest is a byte copy of outputs_v2_7b/manifest.parquet; geodata/labes "
                          "sidecars are hard links to the 7B positional sidecars; embeddings_normed.mmap "
                          "= L2(raw CLS) in 7B row order.",
               "manifest_sha1": sha1(f"{OUT}/manifest.parquet"),
               "manifest_sha1_7b": sha1(f"{SRC}/manifest.parquet"),
               "gather_report": rep, "self_check": chk, "n_zero_norm_rows": n_zero,
               "built_by": "scripts/one_off/build_vitl_variant.py",
               "ruling": "DECISIONS 2026-09-06 ~21:30 (ViT-L as the fourth backbone)"}
        assert att["manifest_sha1"] == att["manifest_sha1_7b"], "manifest copy differs from the 7B manifest"
        with open(marker, "w") as f:
            json.dump(att, f, indent=1)
        log(f"marker written: {marker}")
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
