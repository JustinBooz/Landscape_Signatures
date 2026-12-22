#!/usr/bin/env python
"""Depth look on the 48 attention quick-look photos (user "yes", 2026-09-21). A LOOK, descriptive only, no cut-off.

Model: Depth Anything V2 Large (original depth_anything_v2_vitl.pth in ~/.cache/torch/hub/checkpoints) loaded into
transformers' DepthAnythingForDepthEstimation by a strict key remap (baukultur_vpr env; nothing installed). Output is
relative inverse depth (bigger = nearer); the head's final ReLU sets the farthest cells (mostly sky) to exactly 0. Built on
DINOv2, a sibling of the DINOv3 backbone read here, so some agreement is family resemblance (a non-DINO check model is a
later, separate decision). The remap was checked for a strict key match only; no reference-output comparison exists.

Per photo, on the backbone's 33x33 grid (the 518 crop the backbone saw; depth pooled to that grid), nothing named:
  1. how much of the depth order height in the frame explains (Spearman^2, row index vs nearness, cells with depth > 0);
  2. how much the backbone's own 8 last-layer parts explain of the depth order (R^2 of nearness rank on part labels),
     beside 8 horizontal stripes of the same sizes (raster order, parts ordered by mean row);
  3. of the depth order LEFT AFTER HEIGHT (nearness rank minus its row mean), how much the parts explain, beside a
     within-row shuffle of the part labels (keeps each row's part mix, destroys the arrangement across the row; 500 draws);
  4. where last-layer attention (head mean, registers excluded) sits in depth beyond height: its weighted mean of the
     height-removed nearness, beside a within-row shuffle of the attention (1,000 draws); negative = farther than other
     cells at the same height;
  5. attention mass by depth band (the exact-zero band, then far / middle / near thirds of the cells with depth > 0).
Outputs: graph_pipeline/outputs_v2_vitl/attention_lane/quicklook/depth_look/ (per-photo npz + json, sheets, summary.json).
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QL = os.path.join(os.path.dirname(HERE), "outputs_v2_vitl", "attention_lane", "quicklook")
OUT = os.path.join(QL, "depth_look")
G, SEED = 33, 20260921
sys.path.insert(0, os.path.join(QL, "depth_check"))


def log(*a):
    print(f"[depth-look {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def rank(a):
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def r2_on_labels(y, lab):
    y = y - y.mean()
    tot = (y ** 2).sum()
    if tot == 0:
        return float("nan")
    between = sum(((y[lab == g].mean()) ** 2) * (lab == g).sum() for g in np.unique(lab))
    return float(between / tot)


def main():
    import torch
    import torch.nn.functional as F
    from da2_cpu_check import build                     # the strict remap used in the 4-photo check (copied, unedited)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    os.makedirs(OUT, exist_ok=True)
    model, res, nparam = build()
    log(f"model loaded: strict={res} params={nparam/1e6:.1f}M")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rng = np.random.default_rng(SEED)
    rowix = np.repeat(np.arange(G), G)
    recs = []
    for mp in sorted(glob.glob(os.path.join(QL, "maps", "*.npz"))):
        n = os.path.basename(mp)[:2]
        dst = os.path.join(OUT, f"{n}.json")
        if os.path.exists(dst):
            recs.append(json.load(open(dst)))
            continue
        t0 = time.time()
        z = np.load(mp)
        meta = json.load(open(mp.replace(".npz", ".json")))
        x = (torch.from_numpy(z["crop518"]).permute(2, 0, 1)[None].float() / 255. - mean) / std
        with torch.inference_mode():
            d = model(pixel_values=x).predicted_depth[0].numpy().astype(np.float64)       # (518, 518), bigger = nearer
        dp = F.adaptive_avg_pool2d(torch.from_numpy(d)[None, None], (G, G))[0, 0].numpy().ravel()
        zero = F.adaptive_avg_pool2d(torch.from_numpy((d <= 0).astype(np.float64))[None, None], (G, G))[0, 0].numpy().ravel() > 0.5
        near = rank(dp)                                                                    # nearness rank, ties averaged
        fin = ~zero
        # 1. height
        h2 = float(np.corrcoef(rank(rowix[fin]), rank(dp[fin]))[0, 1] ** 2) if fin.sum() > 2 else float("nan")
        # 2. parts vs equal-size stripes
        grp = z["graph_groups"].astype(int).ravel()
        parts = np.unique(grp)
        order = sorted(parts, key=lambda g: rowix[grp == g].mean())
        stripes = np.empty_like(grp)
        pos = 0
        for s, g in enumerate(order):                                                     # raster order = row-major
            k = int((grp == g).sum())
            stripes[pos:pos + k] = s
            pos += k
        r2_parts, r2_stripes = r2_on_labels(near, grp), r2_on_labels(near, stripes)
        # 3. depth left after height
        rowmean = np.array([near[rowix == r].mean() for r in range(G)])
        resid = near - rowmean[rowix]
        r2_resid = r2_on_labels(resid, grp)
        null = []
        for _ in range(500):
            g2 = grp.copy()
            for r in range(G):
                idx = np.nonzero(rowix == r)[0]
                g2[idx] = g2[rng.permutation(idx)]
            null.append(r2_on_labels(resid, g2))
        null = np.array(null)
        # 4. attention in depth beyond height
        att = z["cls_L24"].astype(np.float64).mean(0).ravel()
        att = att / att.sum()
        a_real = float((att * resid).sum())
        a_null = []
        for _ in range(1000):
            a2 = att.copy()
            for r in range(G):
                idx = np.nonzero(rowix == r)[0]
                a2[idx] = a2[rng.permutation(idx)]
            a_null.append(float((a2 * resid).sum()))
        a_null = np.array(a_null)
        # 5. attention by band
        terc = np.quantile(dp[fin], [1 / 3, 2 / 3]) if fin.sum() else np.array([0.0, 0.0])
        bands = {"zero": zero, "far": fin & (dp <= terc[0]), "middle": fin & (dp > terc[0]) & (dp <= terc[1]),
                 "near": fin & (dp > terc[1])}
        rec = {"n": n, "uid": meta["uid"], "source": meta["source"],
               "zero_share": round(float(zero.mean()), 3),
               "height_explains_depth_order": round(h2, 3),
               "parts_explain_depth_order": round(r2_parts, 3), "stripes_explain_depth_order": round(r2_stripes, 3),
               "parts_explain_depth_after_height": round(r2_resid, 3),
               "within_row_shuffle_null_median": round(float(np.median(null)), 3),
               "within_row_shuffle_null_p95": round(float(np.quantile(null, 0.95)), 3),
               "parts_after_height_percentile_in_null": round(float((null < r2_resid).mean()), 3),
               "attention_nearness_beyond_height": round(a_real, 2),
               "attention_null_p05_p50_p95": [round(float(v), 2) for v in np.quantile(a_null, [0.05, 0.5, 0.95])],
               "attention_percentile_in_null": round(float((a_null < a_real).mean()), 3),
               "attention_mass_by_band": {b: round(float(att[m].sum()), 3) for b, m in bands.items()},
               "cell_share_by_band": {b: round(float(m.mean()), 3) for b, m in bands.items()},
               "t_s": round(time.time() - t0, 2)}
        np.savez_compressed(os.path.join(OUT, f"{n}.npz"), inv_depth=d.astype(np.float16), patch=dp.reshape(G, G).astype(np.float32),
                            resid=resid.reshape(G, G).astype(np.float32), zero=zero.reshape(G, G))
        json.dump(rec, open(dst, "w"), indent=1)
        recs.append(rec)
        log(f"{n} {rec['source']:<20} height {h2:.2f} parts {r2_parts:.2f} stripes {r2_stripes:.2f} "
            f"after-height {r2_resid:.2f} (null p95 {rec['within_row_shuffle_null_p95']:.2f}) "
            f"attention pct {rec['attention_percentile_in_null']:.2f} {rec['t_s']}s")
    render(recs)
    summarize(recs)


def summarize(recs):
    import collections
    by = collections.defaultdict(list)
    for r in recs:
        by[r["source"]].append(r)
    med = lambda rs, k: round(float(np.median([r[k] for r in rs])), 3)
    keys = ["height_explains_depth_order", "parts_explain_depth_order", "stripes_explain_depth_order",
            "parts_explain_depth_after_height", "within_row_shuffle_null_p95", "attention_percentile_in_null", "zero_share"]
    out = {"n_photos": len(recs),
           "all": {k: med(recs, k) for k in keys},
           "counts": {"parts_beat_stripes": sum(r["parts_explain_depth_order"] > r["stripes_explain_depth_order"] for r in recs),
                      "parts_after_height_above_null_p95": sum(r["parts_after_height_percentile_in_null"] >= 0.95 for r in recs),
                      "attention_farther_than_null_p05": sum(r["attention_percentile_in_null"] <= 0.05 for r in recs),
                      "attention_nearer_than_null_p95": sum(r["attention_percentile_in_null"] >= 0.95 for r in recs)},
           "by_source": {s: {k: med(rs, k) for k in keys} | {"n": len(rs)} for s, rs in sorted(by.items())},
           "photos": recs}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    log("summary " + json.dumps({"all": out["all"], "counts": out["counts"]}))


def render(recs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for si in range(0, len(recs), 8):
        rows = recs[si:si + 8]
        fig, axs = plt.subplots(len(rows), 5, figsize=(17, 3.4 * len(rows)), squeeze=False)
        for r, rec in enumerate(rows):
            z = np.load(os.path.join(QL, "maps", f"{rec['n']}.npz"))
            dz = np.load(os.path.join(OUT, f"{rec['n']}.npz"))
            ax = axs[r]
            ax[0].imshow(z["crop518"])
            ax[0].set_title(f"#{rec['n']} {rec['source']}", fontsize=8)
            ax[1].imshow(dz["inv_depth"].astype(np.float32), cmap="magma")
            ax[1].set_title(f"depth (bright = near); height explains {rec['height_explains_depth_order']:.0%}", fontsize=8)
            lim = np.abs(dz["resid"]).max()
            ax[2].imshow(np.ma.masked_array(dz["resid"], dz["zero"]), cmap="coolwarm", vmin=-lim, vmax=lim)
            ax[2].set_title("depth left after height\n(red = nearer, blue = farther than its row)", fontsize=8)
            ax[3].imshow(z["cls_L24"].astype(np.float32).mean(0), cmap="viridis")
            ax[3].set_title(f"attention L24; beyond height: percentile {rec['attention_percentile_in_null']:.2f}\n"
                            "(low = farther than same-height cells)", fontsize=8)
            grp = z["graph_groups"].astype(int)
            gm = {g: np.median(dz["patch"][grp == g]) for g in np.unique(grp)}
            gi = np.zeros(grp.shape)
            for k, g in enumerate(sorted(gm, key=gm.get)):
                gi[grp == g] = k / max(len(gm) - 1, 1)
            ax[4].imshow(gi, cmap="magma", vmin=0, vmax=1)
            ax[4].contour(grp, levels=np.arange(grp.min(), grp.max()) + 0.5, colors="cyan", linewidths=0.5)
            ax[4].set_title(f"backbone parts by depth rank; explain {rec['parts_explain_depth_order']:.0%}"
                            f" (stripes {rec['stripes_explain_depth_order']:.0%})\nafter height {rec['parts_explain_depth_after_height']:.0%}"
                            f" (shuffle p95 {rec['within_row_shuffle_null_p95']:.0%})", fontsize=8)
            for a in ax:
                a.set_xticks([]); a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"sheet_{si // 8 + 1}.png"), dpi=65)
        plt.close(fig)


if __name__ == "__main__":
    main()
