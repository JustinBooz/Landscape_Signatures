#!/usr/bin/env python3
"""Within-density-band ARCHITECTURE recoverability probe — read-only, CPU-only.

The buildings mirror of eval_texture_within_band. QUESTION: does a descriptor
(whole-scene z_img, or the v_arch building-pixels crop embedding) predict
BUILDING AGE within narrow building-density bands, where urbanization level is
~constant and cannot be the shortcut?
  - if R² collapses within band -> the apparent "architecture" recovery was an
    urban/rural scene-type proxy;
  - if it survives -> the frame (or the isolated built fabric, for v_arch)
    carries sub-density architectural signal — the license to make architecture
    a load-bearing signature channel.

Reuses the AUDITED gate machinery (spatial-block CV + buffer, kNN predictors,
fair same-subset scoring) via eval_texture_arch_gate + eval_texture_within_band.
Support = the gate's support_arch (frames <=50 m from a building, year 1850-2025).
Target = nearest_building_year (the gate's strongest beyond-geography signal).
Control predictor = kNN in 1-D log-density (mirrors the elevation control).

Output -> outputs/flora_arch_gate/arch_within_band_{results,report}<tag>.{csv,md}.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from bidirectional_model import eval_texture_arch_gate as G
from bidirectional_model import eval_texture_within_band as WB

OUT = G.OUT
TARGET_COL = "nearest_building_year"


def eval_subset(ds, dd, dim, nrows, args, scope):
    coords = ds[["E", "N"]].values.astype(np.float64)
    nblk = len(np.unique(G.block_id(coords[:, 0], coords[:, 1], args.block_km * 1000)))
    if nblk < args.folds:
        print(f"  [{scope}] only {nblk} {args.block_km}km blocks (<{args.folds}) — skip", flush=True)
        return []
    X = (WB._gather_descriptor(ds.global_index.values) if WB._DESC["X"] is not None
         else G.load_emb(dd, dim, nrows, ds.global_index.values))
    logdens = np.log1p(ds.building_density_100m.values.astype(np.float64))
    t0 = time.time()
    Ns = {"img": G.knn_faiss(X, args.K),
          "geo": G.knn_kd(coords, args.K),
          "dens": WB.knn_1d(logdens, args.K)}
    print(f"  [{scope}] n={len(ds)} blocks={nblk} kNN {time.time()-t0:.0f}s", flush=True)
    y = ds[TARGET_COL].values.astype(np.float64)
    r = WB.cv_r2(Ns, y, coords, args)
    m = np.isfinite(y) & np.isfinite(logdens)
    dc = np.corrcoef(y[m], logdens[m])[0, 1] if m.sum() > 2 else np.nan
    row = dict(scope=scope, target=TARGET_COL, n_test=r["n_test"],
               r2_img=r["img"], r2_geo=r["geo"], r2_dens=r["dens"],
               skill_img_vs_geo=round(float(G.skill(r["img"], r["geo"])), 4),
               dens_corr2_in_scope=round(float(dc ** 2), 4) if np.isfinite(dc) else float("nan"))
    print(f"    {TARGET_COL}: img={r['img']:+.3f} geo={r['geo']:+.3f} dens={r['dens']:+.3f} "
          f"skill={row['skill_img_vs_geo']:+.3f} (dens_r2_in_scope={row['dens_corr2_in_scope']:.3f})",
          flush=True)
    return [row]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["7b"])
    ap.add_argument("--density-edges", type=float, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 1000],
                    help="building_density_100m band edges (urbanization bands)")
    ap.add_argument("--n-global", type=int, default=80000)
    ap.add_argument("--n-band", type=int, default=25000)
    ap.add_argument("--min-n", type=int, default=8000)
    ap.add_argument("--K", type=int, default=305)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--block-km", type=int, default=20)
    ap.add_argument("--buffer-km", type=int, default=5)
    ap.add_argument("--strat-km", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--descriptor", default=None,
                    help="npy (Nd,M) per-frame descriptor (e.g. v_arch) instead of z_img")
    ap.add_argument("--descriptor-gi", default=None)
    ap.add_argument("--no-l2-desc", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. varch)")
    args = ap.parse_args()
    if args.smoke:
        args.n_global, args.n_band, args.density_edges, args.K = 6000, 6000, [1, 8], 120
    os.makedirs(OUT, exist_ok=True)
    if args.descriptor:
        assert args.descriptor_gi, "--descriptor requires --descriptor-gi"
        WB._load_descriptor(args.descriptor, args.descriptor_gi, not args.no_l2_desc)

    rows = []
    for name in args.backbones:
        sub, dim = G.VARIANTS[name]
        dd = f"{G.GP}/{sub}"
        nrows = os.path.getsize(f"{dd}/embeddings_normed.mmap") // (dim * 2)
        print(f"\n=== {name} (dim={dim}, rows={nrows:,}) ===", flush=True)
        d, _targets, _ = G.support_arch(dd)
        if WB._DESC["X"] is not None:
            d = d[d.global_index.isin(set(WB._DESC["gi"].tolist()))].reset_index(drop=True)
            print(f"  [desc] restricted support to {len(d):,} frames with a descriptor", flush=True)
        dens = d.building_density_100m.values
        print(f"  arch support n={len(d):,}; density_100m {np.nanmin(dens):.0f}-{np.nanmax(dens):.0f}",
              flush=True)

        dg = G.stratified_subsample(d, args.n_global, args.strat_km, args.seed)
        for r in eval_subset(dg, dd, dim, nrows, args, "GLOBAL"):
            r["backbone"] = name
            rows.append(r)

        for lo, hi in zip(args.density_edges[:-1], args.density_edges[1:]):
            band = d[(dens >= lo) & (dens < hi)]
            if len(band) < args.min_n:
                print(f"  [dens {lo:g}-{hi:g}] n={len(band)} < {args.min_n} — skip", flush=True)
                continue
            ds = G.stratified_subsample(band, args.n_band, args.strat_km, args.seed)
            for r in eval_subset(ds, dd, dim, nrows, args, f"dens {lo:g}-{hi:g}"):
                r["backbone"] = name
                rows.append(r)

    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else ""
    csv = f"{OUT}/arch_within_band_results{suffix}.csv"
    df.to_csv(csv, index=False)
    write_report(df, args, suffix)
    print(f"\n[done] -> {csv} + arch_within_band_report{suffix}.md")


def write_report(df, args, suffix=""):
    src = f"descriptor='{args.descriptor}'" if args.descriptor else "z_img (whole-scene)"
    L = [f"# Within-density-band ARCHITECTURE recoverability probe — {src}\n",
         f"_target={TARGET_COL} · kNN k={args.k} · {args.block_km}km blocks · "
         f"{args.buffer_km}km buffer · {args.folds}-fold · CPU-only · {time.strftime('%Y-%m-%d %H:%M')}_\n",
         "**Read:** within a narrow building-density band, urbanization is ~constant so it cannot "
         "be the shortcut. If `r2_img` stays well above `r2_geo`/`r2_dens` inside bands, the frame "
         "(or the isolated built fabric for v_arch) carries architectural-AGE signal beyond "
         "urbanization — the license for a load-bearing architecture channel.\n"]
    if not len(df):
        L.append("\n_No rows produced._")
    else:
        cols = ["backbone", "scope", "n_test", "r2_img", "r2_geo", "r2_dens",
                "skill_img_vs_geo", "dens_corr2_in_scope"]
        L += ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in df.iterrows():
            L.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    with open(f"{OUT}/arch_within_band_report{suffix}.md", "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
