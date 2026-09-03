#!/usr/bin/env python3
"""Let the ARCHITECTURAL-STYLE clusters define their own regions and characterize
each for what it IS — with street frames (project_semantic_subspaces.md;
feedback_characterize_dont_gate: describe the structure, no pass/fail, no
imposed administrative unit).

- Project all 7.2M z_img onto the saved arch subspace (B_arch_perp), cluster with
  k-means → data-defined architectural style groups (saved for #reorg + #model).
- Per cluster: its OWN region (spatial footprint), and a building-character
  profile (era, density, elevation) — descriptive, not graded.
- Prototypical + reachable street frames per cluster → montages so the style is
  visible (is that southern pocket really Ticinese stone? is the timber belt real?).

CPU-only. Reads embeddings + tars read-only; writes outputs/subspaces/arch_regions/.
"""
import argparse
import io
import json
import os
import tarfile
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np
import pandas as pd

from . import data as _data
from .extract_varch import DRIVES, index_drives

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"
OUT = f"{SUB}/arch_regions"


def _sidecars():
    import pyarrow.parquet as pq
    man = pq.read_table(_data.gp_config.manifest_path(),
                        columns=["global_index", "lv95_easting", "lv95_northing",
                                 "embedding_file", "sample_key", "image_type"])
    assert np.array_equal(man.column("global_index").to_numpy(zero_copy_only=False),
                          np.arange(man.num_rows))
    geo = pq.read_table(f"{GP}/geodata_enriched.parquet",
                        columns=["global_index", "elevation_m", "building_density_100m",
                                 "nearest_building_year", "nearest_building_category"])
    return man, geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--sample-n", type=int, default=300000)
    ap.add_argument("--chunk", type=int, default=200000)
    ap.add_argument("--frames-per-cluster", type=int, default=9)
    ap.add_argument("--cand-per-cluster", type=int, default=1500,
                    help="nearest-to-centroid candidates kept for reachability filtering")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from sklearn.cluster import MiniBatchKMeans
    t0 = time.time()

    B = np.load(f"{SUB}/B_arch_perp.npy").astype(np.float32)
    zmean = np.load(f"{SUB}/z_mean.npy").astype(np.float32)
    mm = _data.open_embedding_memmap()
    N = mm.shape[0]

    # fit k-means on a projected sample
    samp = np.sort(np.random.default_rng(args.seed).choice(N, args.sample_n, replace=False))
    zs = np.ascontiguousarray(mm[samp]).astype(np.float32)
    zs /= np.clip(np.linalg.norm(zs, axis=1, keepdims=True), 1e-8, None)
    km = MiniBatchKMeans(n_clusters=args.k, random_state=args.seed, n_init=10,
                         batch_size=4096).fit((zs - zmean) @ B)
    C = km.cluster_centers_.astype(np.float32)                     # (k, 48)
    print(f"[arch-char] k-means fit ({time.time()-t0:.0f}s)", flush=True)

    man, geo = _sidecars()
    E = man.column("lv95_easting").to_numpy(zero_copy_only=False).astype(np.float64)
    Nn = man.column("lv95_northing").to_numpy(zero_copy_only=False).astype(np.float64)
    year = geo.column("nearest_building_year").to_numpy(zero_copy_only=False).astype(np.float64)
    dens = geo.column("building_density_100m").to_numpy(zero_copy_only=False).astype(np.float64)
    elev = geo.column("elevation_m").to_numpy(zero_copy_only=False).astype(np.float64)

    labels = np.empty(N, dtype=np.int16)
    # per-cluster nearest-to-centroid candidate pools (dist, gid)
    cand = [(np.full(args.cand_per_cluster, np.inf, np.float32),
             np.full(args.cand_per_cluster, -1, np.int64)) for _ in range(args.k)]
    for s in range(0, N, args.chunk):
        e = min(s + args.chunk, N)
        z = np.ascontiguousarray(mm[s:e]).astype(np.float32)
        z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-8, None)
        p = (z - zmean) @ B
        d2 = ((p[:, None, :] - C[None]) ** 2).sum(-1)              # (chunk, k)
        lab = d2.argmin(1)
        labels[s:e] = lab.astype(np.int16)
        own = d2[np.arange(len(lab)), lab]
        gid = np.arange(s, e)
        for c in range(args.k):
            m = lab == c
            if not m.any():
                continue
            dd = np.concatenate([cand[c][0], own[m]])
            gg = np.concatenate([cand[c][1], gid[m]])
            keep = np.argsort(dd)[:args.cand_per_cluster]
            cand[c] = (dd[keep], gg[keep])
        if s % (args.chunk * 5) == 0:
            print(f"[arch-char] assigned {e:,}/{N:,} ({time.time()-t0:.0f}s)", flush=True)
    np.save(f"{SUB}/arch_style_labels_k{args.k}.npy", labels)

    # per-cluster descriptive profiles (over ALL members)
    prof = []
    for c in range(args.k):
        m = labels == c
        n = int(m.sum())
        yv = year[m]; yv = yv[np.isfinite(yv) & (yv >= 1850) & (yv <= 2025)]
        prof.append(dict(
            cluster=c, n=n, frac=round(n / N, 4),
            centroid_E_km=round(float(np.nanmean(E[m])) / 1000, 1),
            centroid_N_km=round(float(np.nanmean(Nn[m])) / 1000, 1),
            spatial_spread_km=round(float(np.hypot(np.nanstd(E[m]), np.nanstd(Nn[m]))) / 1000, 1),
            median_year=round(float(np.median(yv)), 0) if len(yv) else None,
            year_iqr=[round(float(np.percentile(yv, 25)), 0),
                      round(float(np.percentile(yv, 75)), 0)] if len(yv) else None,
            median_density=round(float(np.nanmedian(dens[m])), 1),
            median_elev_m=round(float(np.nanmedian(elev[m])), 0),
        ))
    print(f"[arch-char] profiles done ({time.time()-t0:.0f}s) — fetching frames", flush=True)

    # prototypical + reachable street frames per cluster -> montages
    drives = index_drives()
    embf = np.asarray(man.column("embedding_file").to_pandas().astype(str))
    skey = np.asarray(man.column("sample_key").to_pandas().astype(str))
    itype = np.asarray(man.column("image_type").to_pandas().astype(str))
    montage_paths = {}
    for c in range(args.k):
        _, gids = cand[c]
        gids = gids[gids >= 0]
        picked = _fetch_prototype_frames(gids, embf, skey, itype, drives,
                                         args.frames_per_cluster)
        if picked:
            montage_paths[c] = _montage(picked, prof[c], f"{OUT}/arch_cluster_{c:02d}.png")
        prof[c]["n_frames_shown"] = len(picked)

    json.dump(prof, open(f"{OUT}/arch_regions.json", "w"), indent=2)
    _write_md(prof, montage_paths, args.k)
    print(f"[arch-char] done in {time.time()-t0:.0f}s -> {OUT}/", flush=True)


def _fetch_prototype_frames(gids, embf, skey, itype, drives, want):
    """Resolve the corrected tar path per gid, group by tar, fetch up to `want`."""
    rows = []
    for g in gids:
        ef = embf[g]
        if not ef.endswith(".pt"):
            continue
        tar = os.path.basename(ef[:-3] + ".tar")
        if tar in drives:
            rows.append((g, drives[tar], skey[g],
                         "img1" if itype[g] in ("nan", "None", "") else itype[g]))
        if len(rows) >= want * 6:
            break
    out = []
    by_tar = {}
    for g, tpath, sk, it in rows:
        by_tar.setdefault(tpath, []).append((g, sk, it))
    from PIL import Image
    for tpath, items in by_tar.items():
        if len(out) >= want:
            break
        try:
            with tarfile.open(tpath, "r") as tf:
                members = {}
                for mem in tf.getmembers():
                    bn = os.path.basename(mem.name)
                    if "." in bn:
                        st, su = bn.split(".", 1)
                        members.setdefault(st, {})[su] = mem
                for g, sk, it in items:
                    if len(out) >= want:
                        break
                    md = members.get(sk)
                    mem = (md or {}).get(f"{it}.jpg") or (md or {}).get("img1.jpg")
                    if mem is None:
                        continue
                    try:
                        img = Image.open(io.BytesIO(tf.extractfile(mem).read())).convert("RGB")
                        out.append(img)
                    except Exception:
                        continue
        except Exception:
            continue
    return out


def _montage(images, prof, path):
    from PIL import Image, ImageDraw
    cols = 3
    rows = (len(images) + cols - 1) // cols
    cell = 320
    canvas = Image.new("RGB", (cols * cell, rows * cell + 40), (255, 255, 255))
    for i, im in enumerate(images):
        im = im.copy(); im.thumbnail((cell, cell))
        canvas.paste(im, ((i % cols) * cell, (i // cols) * cell + 40))
    d = ImageDraw.Draw(canvas)
    yr = f"{prof['year_iqr'][0]:.0f}-{prof['year_iqr'][1]:.0f}" if prof.get("year_iqr") else "n/a"
    d.text((6, 12), f"arch cluster {prof['cluster']}  |  n={prof['n']:,} ({prof['frac']*100:.1f}%)  "
                    f"|  era {yr}  dens {prof['median_density']}  elev {prof['median_elev_m']:.0f}m  "
                    f"|  center ({prof['centroid_E_km']:.0f},{prof['centroid_N_km']:.0f}) km "
                    f"spread {prof['spatial_spread_km']:.0f} km", fill=(0, 0, 0))
    canvas.save(path)
    return path


def _write_md(prof, montages, k):
    L = ["# Architectural-style clusters — data-defined regions & character\n",
         f"_k={k} on the arch subspace (⊥veg); descriptive, no imposed unit. "
         "'region' = the cluster's own spatial footprint._\n",
         "| cluster | n | % | era (IQR) | median dens | median elev | center (km) | spread km | frames |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in prof:
        yr = f"{p['year_iqr'][0]:.0f}–{p['year_iqr'][1]:.0f}" if p.get("year_iqr") else "n/a"
        L.append(f"| {p['cluster']} | {p['n']:,} | {p['frac']*100:.1f} | {yr} | "
                 f"{p['median_density']} | {p['median_elev_m']:.0f} m | "
                 f"({p['centroid_E_km']:.0f}, {p['centroid_N_km']:.0f}) | {p['spatial_spread_km']:.0f} | "
                 f"{p.get('n_frames_shown', 0)} |")
    L.append("\nMontages: " + ", ".join(f"`arch_cluster_{c:02d}.png`" for c in sorted(montages)))
    open(f"{OUT}/arch_regions.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
