#!/usr/bin/env python3
"""Within-elevation-band texture recoverability probe — read-only, CPU-only.

QUESTION: does whole-scene z_img predict texture composition composition WITHIN narrow
elevation bands, where elevation is ~constant and therefore cannot be the shortcut?
  - if the image's texture R^2 COLLAPSES within band -> the apparent recovery was an
    elevation / altitude-scene-type proxy (the model "cheating" on elevation);
  - if it SURVIVES within band -> the image carries sub-elevation texture signal.

This is a NECESSARY go/no-go BASELINE the texture channel (L3 teacher) must beat. It does
NOT by itself prove texture-reading: within-band non-texture scene cues (land use,
building style) could also contribute — only the teacher + pixel ablation can isolate
*texture*. What it answers: is there ANY within-elevation texture signal in the frame.

Reuses the AUDITED gate machinery (eval_texture_arch_gate): same coord-deduped support set,
spatial-block CV + buffer (no spatial-autocorrelation leakage), kNN-in-z_img vs kNN-in-coords.
z_img = the raw L2-normed embedding (native4096/1280/1664). Output -> outputs/flora_arch_gate/.
NON-DESTRUCTIVE: memmap mode='r', parquets read-only, only writes within_band_*.{md,csv}.
"""
import os, sys, time, argparse
import numpy as np
import pandas as pd
from bidirectional_model import eval_texture_arch_gate as G

OUT = G.OUT

# optional external per-frame descriptor (e.g. v_texture) in place of the whole-scene z_img.
_DESC = {"gi": None, "X": None}


def _load_descriptor(path, gi_path, l2):
    gi = np.load(gi_path).astype(np.int64)
    X = np.load(path).astype(np.float32)
    assert len(gi) == len(X), (len(gi), len(X))
    order = np.argsort(gi)
    _DESC["gi"] = gi[order]
    Xs = X[order]
    if l2:
        Xs /= np.clip(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-8, None)
    _DESC["X"] = Xs
    print(f"[desc] loaded {X.shape} descriptor for {len(gi):,} frames (l2={l2})", flush=True)


def _gather_descriptor(gi_query):
    """Positional gather by global_index with a hard alignment guard (no silent misalign)."""
    pos = np.searchsorted(_DESC["gi"], gi_query)
    if pos.max(initial=0) >= len(_DESC["gi"]) or not np.array_equal(_DESC["gi"][pos], gi_query):
        raise ValueError("descriptor is missing some requested global_index rows")
    return _DESC["X"][pos]


def knn_1d(v, K):
    """nearest-in-elevation neighbours (the elevation-only control predictor)."""
    return G.knn_kd(np.asarray(v, np.float64).reshape(-1, 1), K)


def cv_r2(Ns, y, coords, args):
    """Out-of-block R^2 for each neighbour set in Ns, scored on the SAME held-out rows
    (intersection where every predictor has >=1 in-buffer neighbour) so the comparison is fair.
    Spatial-block CV with a buffer, identical to the gate."""
    folds = G.make_folds(G.block_id(coords[:, 0], coords[:, 1], args.block_km * 1000),
                         args.folds, args.seed)
    names = list(Ns)
    yt_all, yp_all = [], {nm: [] for nm in names}
    for f in range(args.folds):
        test = folds == f
        tr = G.train_mask(coords, test, folds != f, args.buffer_km * 1000)
        preds, cnts = {}, {}
        for nm in names:
            preds[nm], cnts[nm] = G.pred_cont(Ns[nm], y, tr, args.k)
        sel = test & np.isfinite(y)
        for nm in names:
            sel = sel & (cnts[nm] > 0)
        yt_all.append(y[sel])
        for nm in names:
            yp_all[nm].append(preds[nm][sel])
    yt = np.concatenate(yt_all)
    res = {"n_test": int(len(yt))}
    for nm in names:
        yp = np.concatenate(yp_all[nm])
        res[nm] = round(float(G.score("continuous", yt, yp)), 4) if len(yt) >= 20 else float("nan")
    return res


def eval_subset(ds, dd, dim, nrows, axiscols, args, scope):
    """Build kNN (z_img / coords / elevation) on a subset and score every axis out-of-block."""
    coords = ds[["E", "N"]].values.astype(np.float64)
    nblk = len(np.unique(G.block_id(coords[:, 0], coords[:, 1], args.block_km * 1000)))
    if nblk < args.folds:
        print(f"  [{scope}] only {nblk} {args.block_km}km blocks (<{args.folds}) — skip", flush=True)
        return []
    X = (_gather_descriptor(ds.global_index.values) if _DESC["X"] is not None
         else G.load_emb(dd, dim, nrows, ds.global_index.values))
    t0 = time.time()
    Ns = {"img": G.knn_faiss(X, args.K),
          "geo": G.knn_kd(coords, args.K),
          "elev": knn_1d(ds.elevation_m.values, args.K)}
    print(f"  [{scope}] n={len(ds)} blocks={nblk} kNN {time.time()-t0:.0f}s", flush=True)
    out = []
    for axis in axiscols:
        y = ds[axis].values.astype(np.float64)
        r = cv_r2(Ns, y, coords, args)
        # descriptive: how much linear elevation signal remains *inside* this scope
        m = np.isfinite(y) & np.isfinite(ds.elevation_m.values)
        ec = np.corrcoef(y[m], ds.elevation_m.values[m])[0, 1] if m.sum() > 2 else np.nan
        row = dict(scope=scope, axis=axis, n_test=r["n_test"],
                   r2_img=r["img"], r2_geo=r["geo"], r2_elev=r["elev"],
                   skill_img_vs_geo=round(float(G.skill(r["img"], r["geo"])), 4),
                   elev_corr2_in_scope=round(float(ec ** 2), 4) if np.isfinite(ec) else float("nan"))
        out.append(row)
        print(f"    {axis:8s} img={r['img']:+.3f} geo={r['geo']:+.3f} elev={r['elev']:+.3f} "
              f"skill={row['skill_img_vs_geo']:+.3f} (elev_r2_in_scope={row['elev_corr2_in_scope']:.3f})",
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["7b"])
    ap.add_argument("--band-edges", type=int, nargs="+",
                    default=[200, 400, 600, 800, 1000, 1200, 1500, 2000])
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
    ap.add_argument("--smoke", action="store_true", help="tiny 1-band run to validate plumbing")
    ap.add_argument("--descriptor", default=None,
                    help="npy (Nd,M) external per-frame descriptor (e.g. v_texture) to probe instead of z_img")
    ap.add_argument("--descriptor-gi", default=None, help="npy (Nd,) global_index for --descriptor rows")
    ap.add_argument("--no-l2-desc", action="store_true", help="do not L2-normalize the descriptor")
    ap.add_argument("--tag", default="", help="suffix for output files + report title (e.g. vtexture)")
    args = ap.parse_args()
    if args.smoke:
        args.n_global, args.n_band, args.band_edges, args.K = 6000, 6000, [400, 600], 120
    os.makedirs(OUT, exist_ok=True)
    if args.descriptor:
        assert args.descriptor_gi, "--descriptor requires --descriptor-gi"
        _load_descriptor(args.descriptor, args.descriptor_gi, not args.no_l2_desc)

    rows = []
    for name in args.backbones:
        sub, dim = G.VARIANTS[name]
        dd = f"{G.GP}/{sub}"
        nrows = os.path.getsize(f"{dd}/embeddings_normed.mmap") // (dim * 2)
        print(f"\n=== {name} (dim={dim}, rows={nrows:,}) ===", flush=True)
        d, targets, _ = G.support_texture(dd)
        axiscols = [c for c, _ in targets]
        if _DESC["X"] is not None:
            d = d[d.global_index.isin(set(_DESC["gi"].tolist()))].reset_index(drop=True)
            print(f"  [desc] restricted support to {len(d):,} frames with a descriptor", flush=True)
        elev = d.elevation_m.values
        print(f"  texture support n={len(d):,}; elevation {np.nanmin(elev):.0f}-{np.nanmax(elev):.0f} m", flush=True)

        # GLOBAL (all elevations) reference — same machinery, for the contrast
        dg = G.stratified_subsample(d, args.n_global, args.strat_km, args.seed)
        for r in eval_subset(dg, dd, dim, nrows, axiscols, args, "GLOBAL"):
            r["backbone"] = name
            rows.append(r)

        # per elevation band
        for lo, hi in zip(args.band_edges[:-1], args.band_edges[1:]):
            band = d[(elev >= lo) & (elev < hi)]
            if len(band) < args.min_n:
                print(f"  [{lo}-{hi}m] n={len(band)} < {args.min_n} — skip", flush=True)
                continue
            ds = G.stratified_subsample(band, args.n_band, args.strat_km, args.seed)
            for r in eval_subset(ds, dd, dim, nrows, axiscols, args, f"{lo}-{hi}m"):
                r["backbone"] = name
                rows.append(r)

    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else ""
    csv = f"{OUT}/within_band_results{suffix}.csv"
    df.to_csv(csv, index=False)
    write_report(df, args, suffix)
    print(f"\n[done] -> {csv} + within_band_report{suffix}.md")


def write_report(df, args, suffix=""):
    src = f"descriptor='{args.descriptor}'" if args.descriptor else "z_img (whole-scene)"
    L = [f"# Within-elevation-band texture recoverability probe — {src}\n",
         f"_kNN k={args.k} · {args.block_km}km spatial blocks · {args.buffer_km}km buffer · "
         f"{args.folds}-fold · CPU-only · {time.strftime('%Y-%m-%d %H:%M')}_\n",
         "**Read:** within a narrow elevation band, elevation is ~constant so it cannot be the "
         "shortcut. If `r2_img` stays well above 0 (and above `r2_geo`/`r2_elev`) inside bands, the "
         "frame carries texture signal beyond elevation. If `r2_img` collapses toward `r2_geo` or 0 "
         "inside bands while being high GLOBAL, the global texture 'recovery' was an elevation/scene "
         "proxy. `elev_corr2_in_scope` shows how much linear elevation signal remains inside the scope "
         "(should be small within bands — confirms the control). This is a go/no-go BASELINE; it does "
         "NOT isolate *texture* from other within-band scene cues (that needs the L3 teacher + ablation).\n"]
    if not len(df):
        L.append("\n_No rows produced._")
    else:
        cols = ["backbone", "scope", "axis", "n_test", "r2_img", "r2_geo", "r2_elev",
                "skill_img_vs_geo", "elev_corr2_in_scope"]
        L += ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in df.iterrows():
            L.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        # headline per axis: GLOBAL vs population-mean within-band r2_img
        L.append("\n## Headline: GLOBAL vs within-band z_img R² (the elevation share)\n")
        for name in df.backbone.unique():
            sub = df[df.backbone == name]
            L.append(f"\n**{name}**\n")
            L += ["| axis | r2_img GLOBAL | r2_img within-band (mean) | drop |",
                  "| --- | --- | --- | --- |"]
            for axis in sorted(sub.axis.unique()):
                g = sub[(sub.scope == "GLOBAL") & (sub.axis == axis)]["r2_img"]
                b = sub[(sub.scope != "GLOBAL") & (sub.axis == axis)]["r2_img"]
                if len(g) and len(b):
                    gv, bv = float(g.iloc[0]), float(b.mean())
                    L.append(f"| {axis} | {gv:+.3f} | {bv:+.3f} | {gv-bv:+.3f} |")
    with open(f"{OUT}/within_band_report{suffix}.md", "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
