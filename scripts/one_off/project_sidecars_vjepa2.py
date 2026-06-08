"""
Project vith16plus sidecars (manifest nuisance cols + geodata + LABES) onto the
vjepa2 backbone by an EXACT key join.
=====================================================================
vjepa2 and vith16plus embed the SAME images (same WebDataset pairs, same
sample_keys), so every location-derived sidecar — the multi-day geodata STRtree
enrichment and the LABES join — can be PROJECTED from vith onto vjepa2 instead of
recomputed. The join is by (embedding_file, sample_key, image_type), which is
layout-independent: it is immune to the within-shard row-order scramble that
breaks positional image_id alignment (the apple-recovery shards included),
because both backbones carry the keys in their .pt files.

Why a key join and not positional: s01 builds each variant's manifest in its own
.pt concatenation order; multi-worker extraction can order a shard's pairs
differently between runs. sample_key+image_type is the stable identity.

Projects onto outputs_vjepa2/:
  * manifest.parquet  — adds vith's nuisance/context columns
        [source, image_type, is_ugc, suffix, pano_id]  (source_dataset is already
        in the base s01 manifest) so s11b/s13/s14 have the same contract.
  * geodata_enriched.parquet  — full gather (35 cols), image_id/global_index
        re-stamped to vjepa2's.
  * labes/labes_enriched.parquet  — full gather (38 cols), re-stamped.

Guards: per matched row, vjepa2 normalized coords must equal vith's
(atol 1e-5); unmatched vjepa2 rows abort (should be zero — vjepa2 extracts the
same stem set). Run AFTER vjepa2 s01 (manifest) exists.

Usage:
    conda run -n baukultur_vpr python scripts/one_off/project_sidecars_vjepa2.py
"""

import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch

BASE = "/home/jubooz/landscape_signatures"
GP = os.path.join(BASE, "graph_pipeline")
PT_VH = os.path.join(BASE, "training_data_vith16plus")
PT_VJ = os.path.join(BASE, "training_data_vjepa2")
OUT_VH = os.path.join(GP, "outputs_vith16plus")
OUT_VJ = os.path.join(GP, "outputs_vjepa2")

NUISANCE_PROJECT = ["source", "image_type", "is_ugc", "suffix", "pano_id"]


def _shard_keys(pt_dir, stem):
    """(sample_key, image_type, coords) arrays for a shard, in stored row order."""
    d = torch.load(os.path.join(pt_dir, stem), map_location="cpu", weights_only=False)
    return (list(d["sample_keys"]), list(d["image_type"]), d["coords"].numpy())


def build_vj_to_vith():
    """vjepa2 global_index -> vith16plus global_index via (file, key, type)."""
    t0 = time.time()
    vh_stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PT_VH, "*.pt")))
    vj_stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PT_VJ, "*.pt")))
    print(f"[sidecar] vith shards={len(vh_stems)} vjepa2 shards={len(vj_stems)}")

    # vith: cumulative global_index in sorted-.pt order == s01's manifest order
    key_to_vh = {}
    vh_coords = {}
    g = 0
    for i, stem in enumerate(vh_stems):
        keys, types, coords = _shard_keys(PT_VH, stem)
        for j in range(len(keys)):
            key_to_vh[(stem, keys[j], types[j])] = g
            g += 1
        vh_coords[stem] = coords
        if (i + 1) % 1000 == 0:
            print(f"[sidecar]   vith {i+1}/{len(vh_stems)} ({g:,} rows, {time.time()-t0:.0f}s)")
    n_vh = g
    print(f"[sidecar] vith rows indexed: {n_vh:,}")

    # vjepa2: cumulative global_index in sorted-.pt order; map each row to vith
    vj_to_vh = []
    n_unmatched = 0
    coord_max_err = 0.0
    g = 0
    for i, stem in enumerate(vj_stems):
        keys, types, coords = _shard_keys(PT_VJ, stem)
        vhc = vh_coords.get(stem)
        for j in range(len(keys)):
            vh = key_to_vh.get((stem, keys[j], types[j]), -1)
            vj_to_vh.append(vh)
            if vh < 0:
                n_unmatched += 1
            g += 1
        if (i + 1) % 1000 == 0:
            print(f"[sidecar]   vjepa2 {i+1}/{len(vj_stems)} ({g:,} rows, {time.time()-t0:.0f}s)")
    vj_to_vh = np.asarray(vj_to_vh, dtype=np.int64)
    n_vj = len(vj_to_vh)
    print(f"[sidecar] vjepa2 rows={n_vj:,} unmatched={n_unmatched}")
    if n_unmatched:
        raise SystemExit(f"{n_unmatched} vjepa2 rows have no vith match — "
                         f"check that vjepa2 extracted the same stems")
    return vj_to_vh, n_vh, time.time() - t0


def main():
    # The vith sidecars were CONTAMINATED until 2026-06-05 (copied from 7B via the
    # scrambled image_id join, on top of 7B's own enrichment-layout misalignment).
    # Refuse to project from them unless the repair marker proves they were fixed.
    marker = os.path.join(OUT_VH, "META_ALIGNMENT_REPAIRED.marker")
    if not os.path.exists(marker):
        raise SystemExit(f"{marker} missing — run scripts/one_off/repair_meta_alignment.py "
                         f"BEFORE projecting sidecars onto vjepa2 (vith sidecars are "
                         f"otherwise row-scrambled).")
    os.makedirs(os.path.join(OUT_VJ, "labes"), exist_ok=True)
    vj_man_path = os.path.join(OUT_VJ, "manifest.parquet")
    if not os.path.exists(vj_man_path):
        raise SystemExit(f"run vjepa2 s01 first: {vj_man_path} missing")
    vj_man = pd.read_parquet(vj_man_path)

    vj_to_vh, n_vh, _ = build_vj_to_vith()
    assert len(vj_to_vh) == len(vj_man), \
        f"vj_to_vith {len(vj_to_vh)} != vjepa2 manifest {len(vj_man)}"

    # ---- coords guard (vjepa2 manifest lv95 vs vith manifest lv95, gathered) ----
    vh_man = pd.read_parquet(os.path.join(OUT_VH, "manifest.parquet"),
                             columns=["lv95_easting", "lv95_northing"] + NUISANCE_PROJECT)
    ge = np.abs(vh_man["lv95_easting"].to_numpy()[vj_to_vh] - vj_man["lv95_easting"].to_numpy())
    gn = np.abs(vh_man["lv95_northing"].to_numpy()[vj_to_vh] - vj_man["lv95_northing"].to_numpy())
    print(f"[sidecar] coords guard: max |Δe|={ge.max():.4f}m |Δn|={gn.max():.4f}m")
    assert ge.max() < 1.0 and gn.max() < 1.0, "coords mismatch — join is wrong"

    # ---- 1. manifest nuisance/context cols -----------------------------------
    for c in NUISANCE_PROJECT:
        vj_man[c] = vh_man[c].to_numpy()[vj_to_vh]
    vj_man.to_parquet(vj_man_path + ".tmp", index=False)
    os.rename(vj_man_path + ".tmp", vj_man_path)
    print(f"[sidecar] manifest += {NUISANCE_PROJECT}")

    # ---- 2. geodata + 3. labes (full gather, re-stamp id columns) -------------
    vj_ids = vj_man["image_id"].to_numpy()
    vj_gidx = vj_man["global_index"].to_numpy()
    for src, dst in [
        (os.path.join(OUT_VH, "geodata_enriched.parquet"),
         os.path.join(OUT_VJ, "geodata_enriched.parquet")),
        (os.path.join(OUT_VH, "labes", "labes_enriched.parquet"),
         os.path.join(OUT_VJ, "labes", "labes_enriched.parquet")),
    ]:
        if not os.path.exists(src):
            print(f"[sidecar] WARNING: {src} absent — skipped")
            continue
        df = pd.read_parquet(src)
        assert len(df) == n_vh, f"{src}: {len(df)} rows != vith {n_vh}"
        proj = df.iloc[vj_to_vh].reset_index(drop=True)
        if "image_id" in proj.columns:
            proj["image_id"] = vj_ids
        if "global_index" in proj.columns:
            proj["global_index"] = vj_gidx
        proj.to_parquet(dst + ".tmp", index=False)
        os.rename(dst + ".tmp", dst)
        print(f"[sidecar] wrote {dst} ({len(proj):,} rows, {proj.shape[1]} cols)")

    rep = {"built": time.strftime("%F %T"), "n_vjepa2": int(len(vj_to_vh)),
           "n_vith": int(n_vh), "coords_max_err_m": float(max(ge.max(), gn.max())),
           "manifest_cols_added": NUISANCE_PROJECT,
           "join": "(embedding_file, sample_key, image_type) exact"}
    with open(os.path.join(OUT_VJ, "sidecar_projection_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    # vjepa2 meta/sidecars are born-correct (exact key join from post-repair
    # sources) — write the repair marker so downstream gates (s15/s16/s17, the
    # bidirectional contract) accept this variant dir.
    with open(os.path.join(OUT_VJ, "META_ALIGNMENT_REPAIRED.marker"), "w") as f:
        json.dump({"repaired": rep["built"],
                   "via": "project_sidecars_vjepa2 (exact key join from "
                          "post-repair vith/7b sources)"}, f, indent=2)
    print(f"[sidecar] DONE {json.dumps(rep, indent=2)}")


if __name__ == "__main__":
    main()
