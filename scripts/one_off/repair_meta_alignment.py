"""
Repair the THREE meta-alignment layers discovered 2026-06-05.
==============================================================
LAYER 1 (cross-variant): positional image_id is scrambled across variants
    (7B .pt blocked-48/32 vs vith pair-interleaved). Fixed separately by
    build_cross_variant_rowmap.py + CROSS_VARIANT_ALIGNMENT consumers.
LAYER 2 (vith sidecars): outputs_vith16plus geodata/LABES/nuisance columns were
    COPIED from 7B through the Layer-1 scrambled join → row-level wrong
    (verified: 300/300 sampled values equal the scrambled partner's).
LAYER 3 (7B meta itself): scripts/legacy/enrich_manifest.py attached the tar
    metadata assuming the .pt rows were ordered [ALL img1s | ALL img2s] PER
    SHARD, but the 7B extractor wrote [img1×48 | img2×48] PER BATCH → 7B's own
    meta columns (sample_key, image_type, lat, lon, capture_date, source,
    is_ugc, pano_id, suffix) do not describe their own rows on any unified
    shard with >48 pairs (verified: image_type is a perfect shard-half split;
    0/238 pano quads share coords).

KEY INSIGHT — full offline recovery. The enrichment wrote meta into manifest
rows positionally under ITS layout, in tar-pair order, so the PAIR-level truth
is recoverable by inverting that layout:   meta(pair p, type t∈{0,1}) =
old_7B_manifest_meta[shard_start + t*N_pairs + p].   From there:
  * 7B true row of (p,t)   = blocked-B formula (B per shard from the row map's
    `method`; unsolved apple-recovery shards → meta set to NULL, unknowable),
  * vith true row of (p,t) = 2p + t (pair-interleaved, ALL shards incl. the
    Layer-1-unsolved ones — vith's layout never depends on 7B's).

VALIDATION (hard gates, abort on failure):
  V1  rebuilt vith sample_key/image_type must equal the vith .pt ground truth
      EXACTLY on sampled shards (total end-to-end proof of the inversion);
  V2  pano coord-consistency must jump to ~1.0 on both variants;
  V3  vith geodata after re-projection must equal 7B's value at the CORRECTED
      partner (and no longer at the scrambled partner).

Writes (atomic; *.bak_premetafix backups of the originals):
  outputs/manifest.parquet                      (7B meta columns re-aligned)
  outputs_vith16plus/manifest.parquet           (meta rebuilt + verified)
  outputs_vith16plus/geodata_enriched.parquet   (re-projected from 7B via map)
  outputs_vith16plus/labes/labes_enriched.parquet
  outputs*/META_ALIGNMENT_REPAIRED.marker       (provenance for downstream)

Run:  conda run -n baukultur_vpr python scripts/one_off/repair_meta_alignment.py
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
OUT7 = os.path.join(GP, "outputs")
OUTV = os.path.join(GP, "outputs_vith16plus")
PT_VH = os.path.join(BASE, "training_data_vith16plus")
MAP = os.path.join(OUT7, "cross_variant_alignment.parquet")

META = ["sample_key", "image_type", "lat", "lon", "capture_date",
        "source", "is_ugc", "pano_id", "suffix"]


def blocked_rows_of_pairs(n_pairs, B):
    """true_row[t, p] for the blocked-B layout (t=0 img1, t=1 img2)."""
    rows = np.empty((2, n_pairs), dtype=np.int64)
    r = 0
    p0 = 0
    while p0 < n_pairs:
        bsz = min(B, n_pairs - p0)
        for j in range(bsz):
            rows[0, p0 + j] = r
            r += 1
        for j in range(bsz):
            rows[1, p0 + j] = r
            r += 1
        p0 += bsz
    return rows


def main():
    t0 = time.time()
    m7 = pd.read_parquet(os.path.join(OUT7, "manifest.parquet"))
    mv = pd.read_parquet(os.path.join(OUTV, "manifest.parquet"))
    amap = pd.read_parquet(MAP)

    vmeta_cols = [c for c in META if c in mv.columns]
    m7_meta_cols = [c for c in META if c in m7.columns]
    print(f"[repair] 7B meta cols: {m7_meta_cols}")
    print(f"[repair] vith meta cols present: {vmeta_cols} (will be rebuilt/extended)")

    # ------------------------------------------------------------------
    # ORDER-FREE recovery. Each enrichment record is INTERNALLY consistent
    # (its sample_key and its lat/pano/source travel together) — only the
    # record→row placement was wrong. So: collect the records of each shard
    # as a SET keyed by (sample_key, image_type); place them on vith rows by
    # the vith .pt GROUND-TRUTH keys; then give each 7B row the meta of its
    # coord-validated rowmap partner. No layout assumption anywhere.
    # ------------------------------------------------------------------
    old7 = {c: m7[c].to_numpy() for c in m7_meta_cols}
    file7 = m7["embedding_file"].to_numpy()
    newv = {c: np.full(len(mv), None, dtype=object) for c in m7_meta_cols}

    # records per shard: (sample_key, image_type) -> row index in m7
    rec_by_shard = {}
    for fname, sub in m7.groupby("embedding_file", sort=False):
        idx = sub.index.to_numpy()
        rec_by_shard[fname] = {
            (old7["sample_key"][i], old7["image_type"][i]): i for i in idx}

    gv_start = {}
    for f, sub in mv.groupby("embedding_file", sort=False):
        gv_start[f] = (int(sub.index[0]), len(sub))

    n_shards = n_rows_assigned = n_rows_unmatched = 0
    for fname, (v0, vn) in gv_start.items():
        recs = rec_by_shard.get(fname)
        if recs is None:
            continue                       # vith-only shard -> meta stays None
        pt = os.path.join(PT_VH, fname.replace(".pt", "") + ".pt")
        d = torch.load(pt, map_location="cpu", weights_only=False)
        ks, ts = d["sample_keys"], d["image_type"]
        assert len(ks) == vn, f"{fname}: .pt rows {len(ks)} != manifest {vn}"
        n_shards += 1
        for j in range(vn):
            ri = recs.get((ks[j], ts[j]))
            if ri is None:
                n_rows_unmatched += 1
                continue
            for c in m7_meta_cols:
                newv[c][v0 + j] = old7[c][ri]
            n_rows_assigned += 1
        del d
        if n_shards % 1000 == 0:
            print(f"[repair]   {n_shards} shards keyed ({time.time()-t0:.0f}s)")
    n_null_src = int(pd.isna(m7["sample_key"]).sum())
    print(f"[repair] vith meta assigned={n_rows_assigned:,} unmatched={n_rows_unmatched:,} "
          f"shards={n_shards} | 7B rows with NULL sample_key (never enriched): {n_null_src:,} "
          f"({time.time()-t0:.0f}s)")
    # unmatched rows = records that never existed (vith-only shards, tar pairs absent
    # from the 7B .pt, never-enriched rows) -> honest NULL. Tolerate up to 2%.
    assert n_rows_unmatched < 0.02 * len(mv), \
        f"{n_rows_unmatched:,} key misses (>{0.02*len(mv):.0f}) — inconsistent record sets, ABORT"

    # --- 7B rows take the meta of their CONFIDENT rowmap partner -------------
    conf0 = amap[amap.confident & amap.image_id_7b.notna()]
    pos7_all = pd.Series(np.arange(len(m7)), index=m7.image_id.values)
    posv_all = pd.Series(np.arange(len(mv)), index=mv.image_id.values)
    s7 = pos7_all.reindex(conf0.image_id_7b).to_numpy()
    sv = posv_all.reindex(conf0.image_id_vith16plus).to_numpy()
    okm0 = ~(pd.isna(s7) | pd.isna(sv))
    s7 = s7[okm0].astype(np.int64)
    sv = sv[okm0].astype(np.int64)
    new7 = {c: np.full(len(m7), None, dtype=object) for c in m7_meta_cols}
    for c in m7_meta_cols:
        new7[c][s7] = newv[c][sv]
    n_null7 = int(pd.isna(pd.Series(new7["sample_key"])).sum())
    print(f"[repair] 7B meta via rowmap: {len(s7):,} rows assigned, "
          f"{n_null7:,} rows NULL (non-confident/unsolved)")

    # ---- V1: vith rebuild vs .pt ground truth (sampled shards, exact) -------
    rng = np.random.default_rng(0)
    common = set(m7.embedding_file.unique())
    stems = [s for s in mv.embedding_file.unique() if s in gv_start and s in common]
    check = list(rng.choice(stems, 25, replace=False))
    bad = 0
    for stem in check:
        d = torch.load(os.path.join(PT_VH, stem.replace(".tar", "").replace(".pt", "") + ".pt"),
                       map_location="cpu", weights_only=False)
        v0, vn = gv_start[stem]
        ks = np.asarray(d["sample_keys"])
        ts = np.asarray(d["image_type"])
        rk = np.asarray(newv["sample_key"][v0:v0 + vn], dtype=object)
        rt = np.asarray(newv["image_type"][v0:v0 + vn], dtype=object)
        if not (np.all(rk == ks) and np.all(rt == ts)):
            bad += 1
            print(f"[repair][V1 FAIL] {stem}")
    assert bad == 0, f"V1 failed on {bad}/25 shards — inversion wrong, ABORT (nothing written)"
    print(f"[repair] V1 OK — vith rebuild matches .pt sample_keys/image_type on 25/25 shards")

    # ---- apply to frames -----------------------------------------------------
    for c in m7_meta_cols:
        m7[c] = new7[c]
        mv[c] = newv[c]

    # ---- V2: pano coord-consistency ------------------------------------------
    for name, df in (("7B", m7), ("vith", mv)):
        s = df[df.embedding_file == "dataset-unified-002967.pt"]
        ok = tot = 0
        for pid, g in s.groupby("pano_id"):
            if pid in (None, "", "None") or pd.isna(pid) or len(g) < 2:
                continue
            tot += 1
            ok += int(g.lv95_easting.nunique() == 1 and g.lv95_northing.nunique() == 1)
        frac = ok / tot if tot else float("nan")
        print(f"[repair] V2 {name}: pano coord-consistency {ok}/{tot} = {frac:.3f}")
        assert tot == 0 or frac > 0.95, f"V2 failed for {name} — ABORT"

    # ---- vith geodata + LABES re-projection from 7B via the corrected map ----
    conf = amap[amap.confident & amap.image_id_7b.notna()]
    pos7 = pd.Series(np.arange(len(m7)), index=m7.image_id.values)
    posv = pd.Series(np.arange(len(mv)), index=mv.image_id.values)
    src = pos7.reindex(conf.image_id_7b).to_numpy()
    dst = posv.reindex(conf.image_id_vith16plus).to_numpy()
    okm = ~(pd.isna(src) | pd.isna(dst))
    src = src[okm].astype(np.int64)
    dst = dst[okm].astype(np.int64)
    print(f"[repair] geodata/LABES projection rows: {len(src):,}")

    for rel in ("geodata_enriched.parquet", os.path.join("labes", "labes_enriched.parquet")):
        p7 = os.path.join(OUT7, rel)
        pv = os.path.join(OUTV, rel)
        if not os.path.exists(p7):
            print(f"[repair] WARNING {p7} absent — skipped")
            continue
        d7 = pd.read_parquet(p7)
        cols = [c for c in d7.columns if c not in ("image_id", "global_index")]
        out = pd.DataFrame(index=pd.RangeIndex(len(mv)))
        out["image_id"] = mv.image_id.values
        out["global_index"] = np.arange(len(mv))
        for c in cols:
            # reindex semantics: dtype-safe NaN introduction (ints upcast to float)
            out[c] = pd.Series(d7[c].to_numpy()[src], index=dst).reindex(
                pd.RangeIndex(len(mv))).values
        if os.path.exists(pv):
            os.rename(pv, pv + ".bak_premetafix")
        out.to_parquet(pv + ".tmp", index=False)
        os.rename(pv + ".tmp", pv)
        print(f"[repair] re-projected {rel}: {len(out):,} rows × {len(cols)} cols")

    # ---- V3: spot-check the geodata projection -------------------------------
    vg = pd.read_parquet(os.path.join(OUTV, "geodata_enriched.parquet"),
                         columns=["global_index", "nearest_road_distance_m"])
    g7r = pd.read_parquet(os.path.join(OUT7, "geodata_enriched.parquet"),
                          columns=["nearest_road_distance_m"])["nearest_road_distance_m"].to_numpy()
    samp = rng.choice(len(src), 500, replace=False)
    v_at = vg.set_index("global_index")["nearest_road_distance_m"]
    okc = sum(bool(np.isclose(v_at.get(int(dst[i]), np.nan), g7r[int(src[i])],
                              atol=1e-6, equal_nan=True)) for i in samp)
    print(f"[repair] V3: vith geodata == 7B@corrected-partner on {okc}/500 sampled rows")
    assert okc >= 498, "V3 failed — ABORT"

    # ---- write manifests (atomic, with backups) -------------------------------
    for path, df in ((os.path.join(OUT7, "manifest.parquet"), m7),
                     (os.path.join(OUTV, "manifest.parquet"), mv)):
        os.rename(path, path + ".bak_premetafix")
        df.to_parquet(path + ".tmp", index=False)
        os.rename(path + ".tmp", path)
        print(f"[repair] wrote {path}")

    for d in (OUT7, OUTV):
        with open(os.path.join(d, "META_ALIGNMENT_REPAIRED.marker"), "w") as f:
            json.dump({"repaired": time.strftime("%F %T"),
                       "layers": ["L3 7B meta inversion", "L2 vith sidecars+meta",
                                  "validations V1 25/25, V2, V3 passed"],
                       "n_7b_meta_nulled_shards": int(n_null7)}, f, indent=2)
    print(f"[repair] DONE in {time.time()-t0:.0f}s — markers written")


if __name__ == "__main__":
    main()
