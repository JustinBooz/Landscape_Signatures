#!/usr/bin/env python3
"""Texture & Architecture recoverability GATE — read-only, CPU-only.

Implements config/texture_arch_gate_preregistration.yaml (spec
texture_architecture_signatures_spec.md §4): per axis (texture, architecture) x backbone,
decide regime {already_dominant / recoverable_but_buried / not_resolvable} by testing
whether frozen z_img predicts an EXTERNAL location-derived target BEYOND geography
(texture also beyond NDVI+elevation), on held-out SPATIAL blocks.

NON-DESTRUCTIVE: embeddings opened np.memmap(mode='r'); all parquets read-only; the ONLY
writes are under outputs/flora_arch_gate/. No deletes, no --force, no input mutation.
CPU-ONLY (faiss CPU flat index + numpy) so it can never contend with GPU workflows.

Probe = kNN-in-z_img (no training); baseline = kNN-in-coords (spatial interpolation).
Targets are validation targets ONLY (leakage contract) — never inputs to any channel.
"""
import os, sys, time, json, argparse
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "8")
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score, balanced_accuracy_score
from sklearn.linear_model import Ridge

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
OUT = f"{GP}/outputs/flora_arch_gate"
FIELD = f"{GP}/outputs/floristic/floristic_field.parquet"   # universal per-cell field
VARIANTS = {"7b": ("outputs", 4096), "vith16plus": ("outputs_vith16plus", 1280),
            "vjepa2": ("outputs_vjepa2", 1664)}
GRID_M = 1000          # must match floristic_field grid
NDVI = "labes_ind_neu14_ndvi_input_2020"


# ---------- support sets (per variant) ----------
def _master(dd):
    # NB: is_duplicate_coord is all-True in this dataset (useless) — dedup via coords instead.
    m = pd.read_parquet(f"{dd}/landscape_embedding_analysis_master.parquet",
                        columns=["global_index", "lv95_easting", "lv95_northing"])
    assert (m.global_index.values == np.arange(len(m))).all(), "global_index not positional"
    return m


def support_arch(dd):
    m = _master(dd)
    g = pd.read_parquet(f"{dd}/geodata_enriched.parquet",
                        columns=["global_index", "nearest_building_year",
                                 "nearest_building_category", "nearest_building_class",
                                 "nearest_gwr_distance_m", "building_density_100m",
                                 "elevation_m"])
    d = m.merge(g, on="global_index", how="left")
    keep = (d.nearest_gwr_distance_m.le(50) & d.building_density_100m.ge(1)
            & d.nearest_building_year.between(1850, 2025))
    d = (d[keep].drop_duplicates(subset=["lv95_easting", "lv95_northing"])
         .rename(columns={"lv95_easting": "E", "lv95_northing": "N"}))
    targets = [("nearest_building_year", "continuous"),
               ("nearest_building_category", "categorical"),
               ("nearest_building_class", "categorical")]
    return d.reset_index(drop=True), targets, None  # no stringent baseline for arch


def support_texture(dd):
    m = _master(dd)
    g = pd.read_parquet(f"{dd}/geodata_enriched.parquet",
                        columns=["global_index", "elevation_m"])
    lb = pd.read_parquet(f"{dd}/labes/labes_enriched.parquet", columns=["global_index", NDVI])
    field = pd.read_parquet(FIELD)
    axis_cols = [c for c in field.columns if c.startswith("axis_")]
    d = m.merge(g, on="global_index", how="left").merge(lb, on="global_index", how="left")
    cell = (np.floor(d.lv95_easting / GRID_M).astype("int64") * 100000
            + np.floor(d.lv95_northing / GRID_M).astype("int64"))
    d["cell_id"] = cell
    d = d.merge(field[["cell_id"] + axis_cols], on="cell_id", how="left")
    keep = (d["axis_1"].notna() & d.elevation_m.notna() & d[NDVI].notna())
    d = (d[keep].drop_duplicates(subset=["lv95_easting", "lv95_northing"])
         .rename(columns={"lv95_easting": "E", "lv95_northing": "N"}))
    targets = [(c, "continuous") for c in axis_cols]
    return d.reset_index(drop=True), targets, ("E", "N", NDVI, "elevation_m")


# ---------- sampling / embeddings ----------
def block_id(E, N, m):
    return np.floor(E / m).astype(np.int64) * 1000000 + np.floor(N / m).astype(np.int64)


def stratified_subsample(d, n, strat_km, seed):
    if len(d) <= n:
        return d.reset_index(drop=True)
    blk = block_id(d.E.values, d.N.values, strat_km * 1000)
    rng = np.random.default_rng(seed)
    cap = max(1, int(np.ceil(n / max(1, len(np.unique(blk))))))
    idx = []
    for b in np.unique(blk):
        rows = np.where(blk == b)[0]
        idx.extend(rows if len(rows) <= cap else rng.choice(rows, cap, replace=False))
    idx = np.array(idx)
    if len(idx) > n:
        idx = rng.choice(idx, n, replace=False)
    return d.iloc[np.sort(idx)].reset_index(drop=True)


def load_emb(dd, dim, nrows, gi):
    mm = np.memmap(f"{dd}/embeddings_normed.mmap", dtype=np.float16, mode="r",
                   shape=(nrows, dim))
    X = np.asarray(mm[gi], dtype=np.float32)
    del mm
    X /= np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
    return X


# ---------- kNN precompute ----------
def knn_faiss(X, K):
    import faiss
    faiss.omp_set_num_threads(8)
    idx = faiss.IndexFlatIP(X.shape[1]); idx.add(X)
    _, I = idx.search(X, K + 1)
    return I[:, 1:K + 1].astype(np.int64)            # drop self (col0)


def knn_kd(coords, K):
    t = cKDTree(coords)
    _, I = t.query(coords, k=K + 1, workers=8)
    return np.atleast_2d(I)[:, 1:K + 1].astype(np.int64)


# ---------- folds / buffer / prediction ----------
def make_folds(blk, nf, seed):
    ub = np.unique(blk); rng = np.random.default_rng(seed); rng.shuffle(ub)
    fob = {int(b): i % nf for i, b in enumerate(ub)}
    return pd.Series(blk).map(fob).values.astype(int)


def train_mask(coords, test, cand, buffer_m):
    if test.sum() == 0 or cand.sum() == 0:
        return cand
    d, _ = cKDTree(coords[test]).query(coords, k=1, workers=8)
    return cand & (d >= buffer_m)


def pred_cont(Nidx, y, trmask, k):
    valid = trmask[Nidx]
    take = valid & (np.cumsum(valid, axis=1) <= k)
    cnt = take.sum(1)
    s = (y[Nidx] * take).sum(1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan), cnt


def pred_cat(Nidx, y, trmask, k, classes):
    valid = trmask[Nidx]
    take = valid & (np.cumsum(valid, axis=1) <= k)
    yN = y[Nidx]
    votes = np.stack([((yN == c) & take).sum(1) for c in classes], axis=1)
    cnt = take.sum(1)
    return np.where(cnt > 0, classes[np.argmax(votes, 1)], -999), cnt


def score(kind, yt, yp):
    if len(yt) < 20:
        return np.nan
    return r2_score(yt, yp) if kind == "continuous" else balanced_accuracy_score(yt, yp)


def skill(si, sg):
    return (si - sg) / (1 - sg) if (np.isfinite(si) and np.isfinite(sg) and sg < 1) else np.nan


def regime(sr, p, s_img, kind):
    if not np.isfinite(sr) or not np.isfinite(p) or p >= 0.05 or sr <= 0.05:
        return "not_resolvable"
    dom = sr > 0.30 or (kind == "continuous" and s_img > 0.5 and sr > 0.10)
    return "already_dominant" if dom else "recoverable_but_buried"


def bootstrap_skill(kind, yt, pi, pg, blk, B, seed):
    ub = np.unique(blk); rng = np.random.default_rng(seed)
    by = {int(b): np.where(blk == b)[0] for b in ub}
    out = []
    for _ in range(B):
        sel = np.concatenate([by[int(b)] for b in rng.choice(ub, len(ub), replace=True)])
        out.append(skill(score(kind, yt[sel], pi[sel]), score(kind, yt[sel], pg[sel])))
    out = np.array(out, float); out = out[np.isfinite(out)]
    if len(out) == 0:
        return np.nan, np.nan, np.nan
    return float(np.nanmean(out)), float(np.nanpercentile(out, 2.5)), float((out <= 0).mean())


# ---------- per (variant, axis) ----------
def run_axis(name, axis, dd, dim, args, rows):
    if axis == "architecture":
        d, targets, strat_cols = support_arch(dd)
    else:
        d, targets, strat_cols = support_texture(dd)
    if len(d) < 5000:
        print(f"  [{name}/{axis}] support too small ({len(d)}) — skip"); return
    d = stratified_subsample(d, args.n, args.strat_km, args.seed)
    coords = d[["E", "N"]].values.astype(np.float64)
    print(f"  [{name}/{axis}] support sample n={len(d)}  loading z_img ...", flush=True)
    X = load_emb(dd, dim, args.nrows[name], d.global_index.values)

    t0 = time.time()
    Nimg = knn_faiss(X, args.K)
    Ngeo = knn_kd(coords, args.K)
    Nstr = None
    if strat_cols is not None:
        S = d[list(strat_cols)].values.astype(np.float64)
        S = (S - S.mean(0)) / np.clip(S.std(0), 1e-8, None)
        Nstr = knn_kd(S, args.K)
    print(f"  [{name}/{axis}] kNN precompute {time.time()-t0:.0f}s", flush=True)

    for col, kind in targets:
        y = d[col].values
        ok_t = np.isfinite(y) if kind == "continuous" else ~pd.isna(y)
        if kind == "categorical":
            y = pd.to_numeric(d[col], errors="coerce").values
            vc = pd.Series(y[ok_t]).value_counts(normalize=True)
            classes = np.array(sorted(vc[vc >= 0.01].index))
            if len(classes) < 2:
                continue
            ok_t = ok_t & np.isin(y, classes)
        else:
            classes = None
        for bk in args.block_km:
            folds = make_folds(block_id(coords[:, 0], coords[:, 1], bk * 1000), 5, args.seed)
            yt, pi, pg, ps, bl = [], [], [], [], []
            for f in range(5):
                test = folds == f
                tr = train_mask(coords, test, folds != f, args.buffer_km * 1000)
                if kind == "continuous":
                    pim, ci = pred_cont(Nimg, y, tr, args.k)
                    pge, cg = pred_cont(Ngeo, y, tr, args.k)
                    pstr = pred_cont(Nstr, y, tr, args.k)[0] if Nstr is not None else None
                else:
                    pim, ci = pred_cat(Nimg, y, tr, args.k, classes)
                    pge, cg = pred_cat(Ngeo, y, tr, args.k, classes)
                    pstr = None
                sel = test & ok_t & (ci > 0) & (cg > 0)
                yt.append(y[sel]); pi.append(pim[sel]); pg.append(pge[sel])
                bl.append(block_id(coords[sel, 0], coords[sel, 1], bk * 1000))
                if pstr is not None:
                    ps.append(pstr[sel])
            yt = np.concatenate(yt); pi = np.concatenate(pi); pg = np.concatenate(pg)
            bl = np.concatenate(bl)
            si, sg = score(kind, yt, pi), score(kind, yt, pg)
            sr = skill(si, sg)
            _, ci_lo, p = bootstrap_skill(kind, yt, pi, pg, bl, args.boot, args.seed)
            row = dict(backbone=name, axis=axis, target=col, kind=kind, block_km=bk,
                       n_test=int(len(yt)), score_img=round(float(si), 4),
                       score_geo=round(float(sg), 4), skill_ratio=round(float(sr), 4),
                       skill_ci_lo=round(float(ci_lo), 4), p_value=round(float(p), 4),
                       regime=regime(sr, p, si, kind))
            if ps:
                ps = np.concatenate(ps)
                mfin = np.isfinite(ps)                      # stringent kNN may have 0 nbrs after buffer
                if mfin.sum() >= 20:
                    sge = score(kind, yt[mfin], ps[mfin])
                    si_fair = score(kind, yt[mfin], pi[mfin])   # image on the SAME subset (fair)
                    row["score_geo_green_elev"] = round(float(sge), 4)
                    row["skill_ratio_stringent"] = round(float(skill(si_fair, sge)), 4)
            if bk == args.ref_block and kind == "continuous":
                rr = []
                folds = make_folds(block_id(coords[:, 0], coords[:, 1], bk * 1000), 5, args.seed)
                for f in range(5):
                    test = folds == f
                    tr = train_mask(coords, test, folds != f, args.buffer_km * 1000)
                    rg = Ridge(alpha=10.0).fit(X[tr], y[tr])
                    m2 = test & ok_t
                    rr.append((y[m2], rg.predict(X[m2])))
                yr = np.concatenate([a for a, _ in rr]); pr = np.concatenate([b for _, b in rr])
                row["ridge_r2_img"] = round(float(r2_score(yr, pr)), 4)
            rows.append(row)
            print(f"    {col:30s} blk={bk:>2}km  img={si:.3f} geo={sg:.3f} "
                  f"skill={sr:+.3f} p={p:.3f} -> {row['regime']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120000)
    ap.add_argument("--K", type=int, default=305)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--block-km", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--ref-block", type=int, default=20)
    ap.add_argument("--buffer-km", type=int, default=5)
    ap.add_argument("--strat-km", type=int, default=5)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backbones", nargs="+", default=list(VARIANTS))
    ap.add_argument("--axes", nargs="+", default=["architecture", "texture"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    args.nrows = {}
    rows = []
    for name in args.backbones:
        d, dim = VARIANTS[name]; dd = f"{GP}/{d}"
        args.nrows[name] = os.path.getsize(f"{dd}/embeddings_normed.mmap") // (dim * 2)
        print(f"\n=== backbone {name} (dim={dim}, rows={args.nrows[name]:,}) ===", flush=True)
        for axis in args.axes:
            try:
                run_axis(name, axis, dd, dim, args, rows)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  [{name}/{axis}] ERROR {e}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/gate_results.csv", index=False)
    write_report(df, args)
    print(f"\n[done] -> {OUT}/gate_results.csv + gate_report.md")


def write_report(df, args):
    lines = ["# Texture & Architecture recoverability gate\n",
             f"_n={args.n}/backbone · kNN k={args.k} · blocks {args.block_km} km · "
             f"buffer {args.buffer_km} km · CPU-only · {time.strftime('%Y-%m-%d %H:%M')}_\n",
             "skill_ratio = (score_img − score_geo)/(1 − score_geo); regime from prereg "
             "(≤0.05 not-resolvable / 0.05–0.30 buried / >0.30 dominant; p<0.05).\n"]
    if not len(df):
        lines.append("\n_No rows produced._")
    else:
        cols = ["backbone", "axis", "target", "block_km", "score_img", "score_geo",
                "skill_ratio", "p_value", "regime"]
        for extra in ("score_geo_green_elev", "skill_ratio_stringent", "ridge_r2_img"):
            if extra in df.columns:
                cols.append(extra)
        h = "| " + " | ".join(cols) + " |"
        lines += [h, "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in df.sort_values(["axis", "backbone", "target", "block_km"]).iterrows():
            lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    with open(f"{OUT}/gate_report.md", "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
