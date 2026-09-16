#!/usr/bin/env python
"""build_partition.py — the adaptive place partition of v2 (user rulings 2026-09-16: "get rid of the 1 km convention
entirely" · "go ahead, but keep the old 1 km squares on disk for comparison").

Quadtree over LV95 (root square 524,288 m from (2,480,000, 1,070,000)); a cell splits while it holds >= `split_at`
frames and its children are >= `floor_m`; a child below `min_n` is merged into its densest sibling (its frames go to
the nearest leaf of that sibling's subtree, its square joins that leaf's geometry). Cells are therefore grid-aligned
unions of quadtree squares with stable ids (id = the anchor square: level << 56 | ix << 28 | iy), counts >= min_n
except unsplit root-level squares (reported). Outputs in this directory:
  cells.parquet      one row per cell: cell_id, level, size_m (anchor), n_frames, n_squares, bbox, centroid, area_m2,
                     members (list of packed square ids)
  frame_cell.npy     int64 cell_id per frame in the canonical 7b_v2 row order (-1 = no finite position)
  meta.json          rule parameters, input identity, counts;  battery.json  the checks;  PARTITION_REGISTERED.marker
Battery: (1) every finite frame assigned exactly once; (2) counts: cells < min_n only at unsplit root squares;
(3) size distribution; (4) stability: partition rebuilt on a 50 % frame subsample — adjusted Rand index vs the full
partition on the shared frames, and the share of frames whose cell boundary set is unchanged (characterization).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
X0, Y0, ROOT = 2_480_000.0, 1_070_000.0, 524_288.0
def log(m): print(f"[partition {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)
def pack(level, ix, iy): return (np.int64(level) << 56) | (ix.astype(np.int64) << 28) | iy.astype(np.int64)
def unpack(pid): pid = np.asarray(pid, np.int64); return (pid >> 56).astype(int), ((pid >> 28) & ((1 << 28) - 1)), (pid & ((1 << 28) - 1))

def build(xy, min_n, split_at, floor_m):
    """returns leaf id per frame (anchor square id), and dict square_id -> cell_id (members incl. merged squares)."""
    sizes = [ROOT / 2 ** L for L in range(40) if ROOT / 2 ** L >= floor_m]; Lmax = len(sizes) - 1
    n = len(xy); cell = np.full(n, -1, np.int64); merged_sq = {}          # square id (sparse child) -> densest sibling square id
    active = np.ones(n, bool); root_unsplit = []
    keys = {}
    for L, s in enumerate(sizes):
        ix = np.floor((xy[:, 0] - X0) / s).astype(np.int64); iy = np.floor((xy[:, 1] - Y0) / s).astype(np.int64)
        keys[L] = (ix, iy)
        sq = pack(L, ix, iy)
        a = np.flatnonzero(active); u, inv, cnt = np.unique(sq[a], return_inverse=True, return_counts=True)
        c = cnt[inv]
        if L == 0:
            leaf = (c < split_at); root_unsplit = [int(v) for v in np.unique(sq[a][leaf])]
        else:
            # children of split parents: sparse ones (< min_n) merge into the densest sibling
            df = pd.DataFrame({"sq": u, "par": pack(L - 1, ((u >> 28) & ((1 << 28) - 1)) >> 1, (u & ((1 << 28) - 1)) >> 1), "cnt": cnt})
            dmax = df.loc[df.groupby("par").cnt.idxmax()].set_index("par"); dens = dmax.sq
            # parents whose densest child is itself below min_n: the split is undone — the parent square is the leaf
            undo = dmax.index[dmax.cnt < min_n].to_numpy()
            par_f = pack(L - 1, ix[a] >> 1, iy[a] >> 1); is_undo = np.isin(par_f, undo)
            cell[a[is_undo]] = par_f[is_undo]; active[a[is_undo]] = False
            sparse = df[(df.cnt < min_n) & ~df.par.isin(undo)]
            for r in sparse.itertuples():
                merged_sq[int(r.sq)] = int(dens[r.par])
            is_sparse = np.isin(sq[a], sparse.sq.to_numpy())
            leaf = ((c < split_at) | (L == Lmax)) & ~is_sparse & ~is_undo
            # sparse frames: leave active=False but cell = -2 marker with their square id kept for later reassignment
            sp = a[is_sparse]; cell[sp] = -2; active[sp] = False
        idx = a[leaf]; cell[idx] = sq[idx]; active[idx] = False
        if not active.any(): break
    # reassign merged (sparse) frames to the nearest leaf inside the densest sibling's subtree
    sp = np.flatnonzero(cell == -2)
    if len(sp):
        leaves = np.unique(cell[cell >= 0]); lL, lix, liy = unpack(leaves)
        lsize = ROOT / 2 ** lL; lcx = X0 + (lix + 0.5) * lsize; lcy = Y0 + (liy + 0.5) * lsize
        from scipy.spatial import cKDTree
        # group leaves by their ancestor square at each level for fast subtree lookup
        for L in sorted(set(int(v) for v in unpack(np.array(list(merged_sq.values())))[0])):
            sL = ROOT / 2 ** L
            anc = pack(L, np.floor((lcx - X0) / sL).astype(np.int64), np.floor((lcy - Y0) / sL).astype(np.int64))   # each leaf's ancestor square at level L
            targets = {k: v for k, v in merged_sq.items() if (k >> 56) == L}
            tsq = np.array(list(targets.keys())); tdst = np.array(list(targets.values()))
            fsq = pack(L, keys[L][0][sp], keys[L][1][sp]); m = np.isin(fsq, tsq)
            if not m.any(): continue
            dst_of = pd.Series(tdst, index=tsq)
            fdst = dst_of.reindex(fsq[m]).to_numpy(); fi = sp[m]
            for d in np.unique(fdst):
                cand = np.flatnonzero(anc == d)
                if len(cand) == 0:                      # densest sibling is itself a leaf of a parent... (cannot happen: it has >= min_n) — fall back to nearest leaf overall
                    cand = np.arange(len(leaves))
                sel = fi[fdst == d]
                _, j = cKDTree(np.c_[lcx[cand], lcy[cand]]).query(xy[sel]); cell[sel] = leaves[cand[j]]
    assert (cell >= 0).all(), f"unassigned frames remain: {(cell < 0).sum():,} (-1: {(cell == -1).sum():,}, -2: {(cell == -2).sum():,})"
    # members: each cell owns its anchor square + the sparse squares whose frames it received (by majority)
    members = {int(c): {int(c)} for c in np.unique(cell)}
    if len(sp):
        for L in sorted(set(int(v) for v in unpack(np.array(list(merged_sq.keys())))[0])):
            fsq = pack(L, keys[L][0][sp], keys[L][1][sp]); m = np.isin(fsq, np.array([k for k in merged_sq if (k >> 56) == L]))
            df = pd.DataFrame({"sq": fsq[m], "cell": cell[sp[m]]}); own = df.groupby("sq").cell.agg(lambda s: s.value_counts().index[0])
            for k, v in own.items(): members[int(v)].add(int(k))
    return cell, members, sizes, root_unsplit

def cells_table(cell, members, xy):
    ids = np.unique(cell); L, ix, iy = unpack(ids); size = ROOT / 2 ** L
    cnt = pd.Series(cell).value_counts().reindex(ids).to_numpy()
    rows = []
    for k, cid in enumerate(ids):
        mem = np.array(sorted(members[int(cid)])); mL, mix, miy = unpack(mem); ms = ROOT / 2 ** mL
        xmin = (X0 + mix * ms).min(); xmax = (X0 + (mix + 1) * ms).max(); ymin = (Y0 + miy * ms).min(); ymax = (Y0 + (miy + 1) * ms).max()
        rows.append(dict(cell_id=int(cid), level=int(L[k]), size_m=float(size[k]), n_frames=int(cnt[k]), n_squares=len(mem),
                         xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, area_m2=float((ms * ms).sum()), members=mem.tolist()))
    df = pd.DataFrame(rows)
    g = pd.DataFrame({"c": cell, "x": xy[:, 0], "y": xy[:, 1]}).groupby("c")[["x", "y"]].mean()
    df["cx"] = g.x.reindex(df.cell_id).to_numpy(); df["cy"] = g.y.reindex(df.cell_id).to_numpy()
    return df

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-n", type=int, default=200); ap.add_argument("--split-at", type=int, default=400)
    ap.add_argument("--floor-m", type=float, default=12.5); ap.add_argument("--variant", default="7b_v2"); ap.add_argument("--seed", type=int, default=20260916)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "graph_pipeline")); from interrogation import io as iio
    t0 = time.time(); xy_all = iio.lv95(a.variant); ok = np.isfinite(xy_all).all(1); xy = xy_all[ok]
    xy_sha = hashlib.sha1(np.ascontiguousarray(xy_all).tobytes()).hexdigest()
    log(f"frames {len(xy_all):,} ({ok.sum():,} with a finite position), coords sha {xy_sha[:12]}")
    cell, members, sizes, root_unsplit = build(xy, a.min_n, a.split_at, a.floor_m)
    log(f"built in {time.time()-t0:.0f}s: {len(members):,} cells")
    df = cells_table(cell, members, xy)
    fc = np.full(len(xy_all), -1, np.int64); fc[ok] = cell
    np.save(os.path.join(HERE, "frame_cell.npy"), fc); df.to_parquet(os.path.join(HERE, "cells.parquet"), index=False)
    # ---- battery
    b = {}
    b["assigned_once"] = {"finite_frames": int(ok.sum()), "assigned": int((fc >= 0).sum()), "pass": bool((fc[ok] >= 0).all() and (fc[~ok] == -1).all())}
    under = df[df.n_frames < a.min_n]; under_root = under[under.level == 0]
    b["counts"] = {"min_n": a.min_n, "cells_under_min": int(len(under)), "of_which_root_unsplit": int(len(under_root)),
                   "n_frames_median": int(df.n_frames.median()), "p10": int(df.n_frames.quantile(.1)), "p90": int(df.n_frames.quantile(.9)), "max": int(df.n_frames.max()),
                   "pass": bool(len(under) == len(under_root))}
    b["sizes"] = df.groupby("size_m").agg(cells=("cell_id", "size"), frames=("n_frames", "sum")).reset_index().assign(frames_pct=lambda d: 100 * d.frames / len(xy)).round(2).to_dict("records")
    rng = np.random.default_rng(a.seed); sub = rng.random(len(xy)) < 0.5
    cell_h, _, _, _ = build(xy[sub], a.min_n, a.split_at, a.floor_m)
    from sklearn.metrics import adjusted_rand_score
    same = (cell_h == cell[sub])
    b["stability_half"] = {"ari_vs_full": float(adjusted_rand_score(cell[sub], cell_h)), "frac_same_cell_id": float(same.mean()),
                           "n_cells_half": int(len(np.unique(cell_h))), "note": "a 50 % subsample coarsens dense cells by one level — identical ids only where the leaf did not change depth"}
    b["verdict"] = "PASS" if b["assigned_once"]["pass"] and b["counts"]["pass"] else "FAIL"
    meta = dict(rule=dict(min_n=a.min_n, split_at=a.split_at, floor_m=a.floor_m, root=[X0, Y0, ROOT], merge="child < min_n -> densest sibling (frames to its nearest leaf)"),
                variant=a.variant, coords_sha1=xy_sha, n_frames=int(len(xy_all)), n_finite=int(ok.sum()), n_cells=int(len(df)), root_unsplit=root_unsplit,
                levels=[dict(level=L, size_m=s) for L, s in enumerate(sizes)], code_sha1=hashlib.sha1(open(__file__, "rb").read()).hexdigest(), built=time.strftime("%FT%T"))
    json.dump(meta, open(os.path.join(HERE, "meta.json"), "w"), indent=1); json.dump(b, open(os.path.join(HERE, "battery.json"), "w"), indent=1)
    if b["verdict"] == "PASS":
        json.dump({"verdict": "PASS", "code_sha1": meta["code_sha1"], "coords_sha1": xy_sha, "at": meta["built"]}, open(os.path.join(HERE, "PARTITION_REGISTERED.marker"), "w"))
    log(f"{b['verdict']}: cells {len(df):,}; frames/cell median {b['counts']['n_frames_median']} (p10 {b['counts']['p10']}, p90 {b['counts']['p90']}, max {b['counts']['max']}); "
        f"under-min {b['counts']['cells_under_min']} (root unsplit {b['counts']['of_which_root_unsplit']}); half-sample ARI {b['stability_half']['ari_vs_full']:.3f}, same id {b['stability_half']['frac_same_cell_id']:.3f}")
    for r in b["sizes"]: log(f"  {r['size_m']:9.1f} m  {r['cells']:8,d} cells  {r['frames_pct']:6.2f} % of frames")
    return 0 if b["verdict"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
