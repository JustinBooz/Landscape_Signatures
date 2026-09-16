#!/usr/bin/env python
"""atlas_process.py — figure D1: the v2 process graph (lanes as nodes, data dependencies as edges, state by colour),
laid out in stage columns. Nodes/edges/states live in NODES / EDGES below and are updated with the lane map
(`v2/CAMPAIGN_STATUS.md`); the figure carries the lane-map date it was drawn from. Also writes D1_process.mmd (Mermaid)."""
import json, os, time, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "figures")
LANE_MAP_DATE = "2026-09-16 12:30"
# id: (column, row, label, state)   states: done · running · partial · building · designed · held
NODES = {
 "corpus":   (0, 3.0, "Corpus v2\n16,576,564 frames · crop fix · one identity key", "done"),
 "emb":      (1, 4.2, "Frame embeddings\nDINOv3-7B · AIM-7B · V-JEPA2 (native)", "done"),
 "vitl":     (1, 2.4, "ViT-L CLS + patch stream\n16.58 M × 64 regions, int8", "done"),
 "captions": (1, 0.75, "Caption campaign\n4 VLM families · main 55,971 · targeted atoms 69,965 · lineages 10,295 · lineage atoms 238k", "partial"),
 "partition":(1, 6.0, "Adaptive place partition\n40,594 cells · min 200 frames (09-16)", "done"),
 "geometry": (2, 5.6, "Geometry battery\nID 12–22 · persistence · clusterability → continuum", "done"),
 "cluster":  (2, 4.6, "Clustering confirm chain\n4 paradigms × 4 backbones → 0 candidate signatures", "done"),
 "axes":     (2, 3.5, "Axes (s32 · s34 · s38)\nshared F3 35 · FD 76 · FDt 67 · local axes · extent + attribution", "done"),
 "regsae":   (2, 2.4, "Region dictionaries\npatch SAEs · e40 → converged e70/e80", "done"),
 "scenesae": (2, 1.5, "Scene dictionaries\n7B CLS SAEs · fit to convergence", "running"),
 "terms":    (2, 0.6, "Vocabulary + terms\n13,460 terms (F17b) · terms cache · DINO.txt bridge", "done"),
 "axnames":  (3, 3.9, "Axis naming\nchannel A captions · B region tokens · C direction · term sheets", "done"),
 "regions":  (3, 3.0, "Content regions (s44–s46)\nF3 K 12 · FD 41 lineages · PERMANOVA · STL", "rerun"),
 "ratoms":   (3, 2.2, "Regional atoms (s39)\nenriched atoms per place · hotspots · motifs", "rerun"),
 "anames":   (3, 1.3, "Element naming\ns37b DINO.txt split-half · s37c region-crop captions · channel B", "running"),
 "spatial":  (2, 6.6, "Spatial leg\npilot · 2-m DSM · node grid L5–L13 · W4 pass 0 (3.71 M viewpoints) · lever re-test", "running"),
 "profiles": (4, 2.6, "Region profiles (s47)\naxes · atoms · words · montages · geometry · capture", "rerun"),
 "atlas":    (5, 4.0, "v2 Atlas\nmaps · dictionaries · frames · provenance", "building"),
 "eatlas":   (5, 2.0, "Element Atlas\ncapstone consumer · code + battery PASS · registration", "designed"),
 "slfm":     (6, 3.0, "SLFM\nown Swiss landscape foundation model", "held"),
}
EDGES = [("corpus","emb"),("corpus","vitl"),("corpus","captions"),("corpus","partition"),("corpus","spatial"),
 ("emb","geometry"),("emb","cluster"),("emb","axes"),("emb","scenesae"),("vitl","axes"),("vitl","regsae"),("captions","terms"),
 ("axes","axnames"),("terms","axnames"),("vitl","axnames"),("axes","regions"),("partition","regions"),("partition","ratoms"),("partition","axes"),
 ("regsae","ratoms"),("regions","ratoms"),("regsae","anames"),("captions","anames"),("terms","anames"),("scenesae","captions"),
 ("regions","profiles"),("ratoms","profiles"),("anames","profiles"),("axnames","profiles"),
 ("geometry","atlas"),("cluster","atlas"),("profiles","atlas"),("spatial","atlas"),("anames","atlas"),("partition","atlas"),
 ("profiles","eatlas"),("anames","eatlas"),("spatial","eatlas"),("eatlas","slfm"),("atlas","slfm")]
COL = {"done": "#3a7d44", "running": "#d08c1f", "partial": "#b8862b", "rerun": "#5b6db5", "building": "#8e44ad", "designed": "#555", "held": "#333"}
LEGEND = {"done": "finished", "running": "running now", "partial": "partly done, stopped", "rerun": "done at 1 km — re-run on the partition pending", "building": "being built", "designed": "designed, not run", "held": "held for a design session"}

def main():
    fig, ax = plt.subplots(figsize=(26, 12), dpi=150); fig.patch.set_facecolor("#111"); ax.set_facecolor("#111"); ax.axis("off")
    W, H = 3.3, 0.78; pos = {k: (c * 3.9, r) for k, (c, r, _, _) in NODES.items()}
    for a, b in EDGES:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        ax.add_patch(FancyArrowPatch((xa + W / 2, ya), (xb - W / 2, yb), arrowstyle="-|>", mutation_scale=10, color="#aaa", lw=0.8, alpha=0.7, connectionstyle="arc3,rad=0.08"))
    for k, (c, r, label, st) in NODES.items():
        x, y = pos[k]; ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.06", fc=COL[st], ec="w", lw=0.6))
        t, d = label.split("\n"); d = "\n".join(textwrap.wrap(d, 58))
        ax.text(x, y + 0.2, t, ha="center", va="center", color="w", fontsize=9.5, fontweight="bold"); ax.text(x, y - 0.1, d, ha="center", va="center", color="w", fontsize=7.2, linespacing=1.15)
    for i, (st, lab) in enumerate(LEGEND.items()):
        cx_, cy_ = -1.6 + (i % 4) * 6.4, -0.7 - (i // 4) * 0.45
        ax.add_patch(FancyBboxPatch((cx_, cy_ - 0.14), 0.35, 0.28, boxstyle="round,pad=0.01", fc=COL[st], ec="w", lw=0.5)); ax.text(cx_ + 0.5, cy_, lab, color="w", fontsize=8.5, va="center")
    ax.set_xlim(-2.0, 6 * 3.9 + 2.0); ax.set_ylim(-1.4, 7.3)
    ax.set_title(f"v2 process graph — lanes and data dependencies (lane map {LANE_MAP_DATE})", color="w", fontsize=13, loc="left")
    for ext in ("png", "pdf", "svg"): fig.savefig(os.path.join(OUT, f"D1_process.{ext}"), facecolor=fig.get_facecolor(), bbox_inches="tight")
    mm = ["flowchart LR"] + [f'  {k}["{v[2].replace(chr(10), "<br/>")}"]:::{v[3]}' for k, v in NODES.items()] + [f"  {a} --> {b}" for a, b in EDGES] + \
         [f"  classDef {st} fill:{c},color:#fff,stroke:#fff;" for st, c in COL.items()]
    open(os.path.join(OUT, "D1_process.mmd"), "w").write("\n".join(mm) + "\n")
    json.dump(dict(figure="D1_process", made=time.strftime("%FT%T"), lane_map_date=LANE_MAP_DATE, inputs=["v2/CAMPAIGN_STATUS.md lane map", "v2/README.md"], n_nodes=len(NODES), n_edges=len(EDGES),
                   states={k: v[3] for k, v in NODES.items()}), open(os.path.join(OUT, "D1_process.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "D1_process.png"))

if __name__ == "__main__":
    main()
