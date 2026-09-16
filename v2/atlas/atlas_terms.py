#!/usr/bin/env python
"""atlas_terms.py — figure T1: the vocabulary in the shared axis space. Input = s38c `term_coordinates.parquet` of a
frame (every measured term's covariance-weighted correlation with every axis; legibility, best axis, cluster, capture
flag). The 2-D layout is UMAP over the coordinate matrix (diagnostic / visualization only — never promoted), colour =
the s38c term cluster, hollow markers = capture-nuisance terms, cluster labels = the cluster's most legible terms
verbatim. A second panel lists every cluster with its size and top terms."""
import argparse, json, os, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); OUT = os.path.join(HERE, "figures")


def embed2d(Z, seed=0):
    try:
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(Z), "UMAP (cosine, n_neighbors 30)"
    except Exception as e:  # noqa: BLE001
        from sklearn.decomposition import PCA
        return PCA(2, random_state=seed).fit_transform(Z), f"PCA (umap unavailable: {str(e)[:40]})"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frame", default="FDt"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); t0 = time.time()
    d = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "env_axes", a.frame); t = pd.read_parquet(os.path.join(d, "term_coordinates.parquet"))
    cc = [c for c in t.columns if c.startswith("c") and c[1:].isdigit()]; Z = t[cc].to_numpy(np.float32)
    leg = t.legible.to_numpy(bool) if "legible" in t else np.ones(len(t), bool)
    sub = t[leg].reset_index(drop=True); Zs = Z[leg]; XY, method = embed2d(Zs, a.seed)
    cl = sub.cluster.to_numpy(); ncl = int(cl.max()) + 1 if len(cl) else 0; cap = sub.is_capture_term.to_numpy(bool)
    cmap = plt.get_cmap("tab20", 20)
    fig = plt.figure(figsize=(20, 12), dpi=130); fig.patch.set_facecolor("#111"); gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.03)
    ax = fig.add_subplot(gs[0]); ax.set_facecolor("#111"); ax.set_xticks([]); ax.set_yticks([])
    for c in range(ncl):
        m = (cl == c) & ~cap; ax.scatter(XY[m, 0], XY[m, 1], s=6, color=cmap(c % 20), alpha=0.8, linewidths=0)
        m2 = (cl == c) & cap; ax.scatter(XY[m2, 0], XY[m2, 1], s=10, facecolors="none", edgecolors=cmap(c % 20), linewidths=0.5, alpha=0.9)
    lines = []
    for c in range(ncl):
        m = cl == c
        if m.sum() == 0:
            continue
        g = sub[m].sort_values("legibility_max_abs_z", ascending=False); top = g.term.head(6).tolist(); cx, cy = np.median(XY[m], 0)
        ax.text(cx, cy, " · ".join(top[:3]), color="w", fontsize=7.5, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.2", fc="#000", ec=cmap(c % 20), alpha=0.75))
        lines.append((c, int(m.sum()), int((m & cap).sum()), " · ".join(top), int(g.best_axis.mode().iloc[0]) if "best_axis" in g else -1))
    ax.set_title(f"{a.frame} vocabulary in the shared axis space — {len(sub):,} legible terms of {len(t):,} (layout {method}, visualisation only); colour = s38c term cluster ({ncl}); hollow = capture-nuisance term", color="w", fontsize=10, loc="left")
    axL = fig.add_subplot(gs[1]); axL.axis("off"); y = 1.0
    for c, n, ncap, top, bax in sorted(lines, key=lambda r: -r[1]):
        axL.add_patch(plt.Rectangle((0.0, y - 0.022), 0.03, 0.02, color=cmap(c % 20), transform=axL.transAxes))
        axL.text(0.045, y - 0.012, f"cluster {c}: {n:,} terms ({ncap} capture) · best axis {bax}", color="w", fontsize=8, transform=axL.transAxes, va="center", fontweight="bold")
        axL.text(0.045, y - 0.034, top[:120], color="#ccc", fontsize=6.8, transform=axL.transAxes, va="center"); y -= 0.052
        if y < 0.02:
            break
    fn = os.path.join(OUT, f"T1_{a.frame}_terms.png"); fig.savefig(fn, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)
    pd.DataFrame({"term": sub.term, "x": XY[:, 0], "y": XY[:, 1], "cluster": cl, "capture": cap}).to_parquet(os.path.join(HERE, "layers", f"term_layout_{a.frame}.parquet"), index=False)
    json.dump(dict(figure=os.path.basename(fn), made=time.strftime("%FT%T"), frame=a.frame, n_terms=int(len(t)), n_legible=int(len(sub)), n_clusters=ncl, layout=method, seed=a.seed,
                   inputs=[f"env_axes/{a.frame}/term_coordinates.parquet"], rule="terms verbatim; layout is diagnostic only", seconds=round(time.time() - t0, 1)), open(fn.replace(".png", ".json"), "w"), indent=1)
    print("wrote", fn, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
