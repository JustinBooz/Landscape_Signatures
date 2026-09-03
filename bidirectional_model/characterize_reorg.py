#!/usr/bin/env python3
"""What did amplifying architecture REORGANIZE? (project_semantic_subspaces.md;
feedback_characterize_dont_gate — describe what moved, no pass/fail.)

Compares the archfused4096 Leiden partition against canonical native4096: finds
the frames whose community membership changed, and characterizes them — which
arch-STYLE cluster they belong to, their built-ness, source, elevation, region —
so we can say what emphasizing architecture actually pulled apart. Shows example
frames for the largest canonical->fused splits.

CPU-only, read-only; writes outputs/subspaces/reorg/.
"""
import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np
import pandas as pd

from . import data as _data
from .characterize_arch_regions import _fetch_prototype_frames, _montage
from .extract_varch import index_drives

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"
OUT = f"{SUB}/reorg"


def _leiden(tag):
    gp = _data.gp_config
    return np.asarray(np.load(gp.leiden_labels_path_tag(tag, gp.REF_K, gp.REF_GRAPH,
                                                        gp.REF_RES, gp.REF_SEED), mmap_mode="r"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch-k", type=int, default=12)
    ap.add_argument("--top-splits", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    fused = _leiden("archfused4096")
    canon = _leiden("native4096")
    astyle = np.load(f"{SUB}/arch_style_labels_k{args.arch_k}.npy")
    import pyarrow.parquet as pq
    man = pq.read_table(_data.gp_config.manifest_path(),
                        columns=["global_index", "lv95_easting", "lv95_northing", "source",
                                 "embedding_file", "sample_key", "image_type"])
    geo = pq.read_table(f"{GP}/geodata_enriched.parquet",
                        columns=["global_index", "building_density_100m", "elevation_m"])
    dens = geo.column("building_density_100m").to_numpy(zero_copy_only=False).astype(np.float64)
    elev = geo.column("elevation_m").to_numpy(zero_copy_only=False).astype(np.float64)
    source = np.asarray(man.column("source").to_pandas().astype(str))
    N = len(fused)

    # Better: characterize by how canonical communities SPLIT in fused.
    df = pd.DataFrame({"canon": canon, "fused": fused, "astyle": astyle,
                       "dens": dens, "elev": elev, "src": source})
    # For each canonical community, its fused-partition entropy (how much it split)
    split_rows = []
    for cc, g in df.groupby("canon"):
        if len(g) < 5000:
            continue
        vc = g["fused"].value_counts(normalize=True)
        entropy = float(-(vc * np.log(vc + 1e-12)).sum())
        split_rows.append((cc, len(g), entropy, vc.index[0], float(vc.iloc[0])))
    sr = pd.DataFrame(split_rows, columns=["canon", "n", "split_entropy", "top_fused", "top_frac"])
    sr = sr.sort_values("split_entropy", ascending=False)

    # global: what distinguishes frames that moved to a DIFFERENT dominant community?
    # characterize the most-split canonical communities by arch-style / built-ness / source
    report = {"most_split_canonical_communities": []}
    montages = {}
    drives = index_drives()
    embf = np.asarray(man.column("embedding_file").to_pandas().astype(str))
    skey = np.asarray(man.column("sample_key").to_pandas().astype(str))
    itype = np.asarray(man.column("image_type").to_pandas().astype(str))
    E = man.column("lv95_easting").to_numpy(zero_copy_only=False).astype(np.float64)
    Nn = man.column("lv95_northing").to_numpy(zero_copy_only=False).astype(np.float64)

    for _, row in sr.head(args.top_splits).iterrows():
        cc = int(row.canon)
        g = df[df.canon == cc]
        # the two biggest fused pieces this canonical community split into
        pieces = g["fused"].value_counts().head(2).index.tolist()
        piece_desc = []
        for pf in pieces:
            gp_ = g[g.fused == pf]
            astyle_top = gp_["astyle"].value_counts(normalize=True).head(2).round(2).to_dict()
            src_top = gp_["src"].value_counts(normalize=True).head(2).round(2).to_dict()
            piece_desc.append(dict(
                fused_community=int(pf), n=int(len(gp_)),
                arch_style_mix={int(k): float(v) for k, v in astyle_top.items()},
                source_mix={str(k): float(v) for k, v in src_top.items()},
                median_density=round(float(gp_["dens"].median()), 1),
                median_elev=round(float(gp_["elev"].median()), 0),
            ))
            # frames for the larger piece
            if len(montages) < args.top_splits * 2:
                gids = gp_.index.values[np.argsort(np.random.default_rng(0).random(len(gp_)))][:1500]
                imgs = _fetch_prototype_frames(gids, embf, skey, itype, drives, 6)
                if imgs:
                    gi_ = gp_.index.values
                    prof = dict(cluster=f"canon{cc}->fused{pf}", n=len(gp_), frac=len(gp_)/N,
                                year_iqr=None, median_density=piece_desc[-1]["median_density"],
                                median_elev_m=piece_desc[-1]["median_elev"],
                                centroid_E_km=float(np.median(E[gi_]))/1000,
                                centroid_N_km=float(np.median(Nn[gi_]))/1000,
                                spatial_spread_km=0)
                    montages[f"{cc}_{pf}"] = _montage(
                        imgs, prof, f"{OUT}/split_canon{cc:03d}_fused{pf:03d}.png")
        report["most_split_canonical_communities"].append(dict(
            canonical_community=cc, n=int(row.n), split_entropy=round(float(row.split_entropy), 3),
            split_into=piece_desc))
        print(f"[reorg] canon {cc} (n={int(row.n):,}) split_entropy {row.split_entropy:.2f} "
              f"-> pieces {pieces}", flush=True)

    json.dump(report, open(f"{OUT}/reorg.json", "w"), indent=2)
    _write_md(report, montages)
    print(f"[reorg] done in {time.time()-t0:.0f}s -> {OUT}/", flush=True)


def _match_relabel(a, b):
    """placeholder: identity (we characterize splits directly, not row-changes)."""
    return b


def _write_md(report, montages):
    L = ["# What amplifying architecture reorganized (archfused4096 vs native4096)\n",
         "_The canonical communities that split most under arch-amplification, and what "
         "distinguishes the pieces (arch-style mix, source, built-ness). Descriptive._\n"]
    for c in report["most_split_canonical_communities"]:
        L.append(f"\n## canonical community {c['canonical_community']} "
                 f"(n={c['n']:,}, split entropy {c['split_entropy']})")
        for p in c["split_into"]:
            L.append(f"- → fused {p['fused_community']} (n={p['n']:,}): "
                     f"arch-styles {p['arch_style_mix']}, sources {p['source_mix']}, "
                     f"dens {p['median_density']}, elev {p['median_elev']:.0f} m")
    if montages:
        L.append("\nMontages: " + ", ".join(f"`{os.path.basename(v)}`" for v in montages.values()))
    open(f"{OUT}/reorg.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
