"""Read-only: render one fit frame with its stored raw top-1 map and the bar-normalised eligible map (qualitative check)."""
import os, sys, io
import numpy as np, pandas as pd, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; R = "/home/jubooz/landscape_signatures/graph_pipeline"; G = 33
stem, which = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
side_root = sys.argv[3]
atoms = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"))
el = (atoms.consensus_mutual_best & ~atoms.layout & ~atoms.nuisance_suspect).to_numpy(bool)
tau = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/native_seeds/tau.parquet")).set_index("atom").tau.fillna(np.inf).to_numpy(np.float32)
fr = pd.read_parquet(os.path.join(R, "outputs_v2_vitl/region_axes/gather/frames.parquet"), columns=["uid", "stem"]); fr["fit_idx"] = np.arange(len(fr))
A = np.load(os.path.join(FIT, f"{stem}.labels33.npz"))["atom"].astype(np.int64)
fidx = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["fit_idx"]
C = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True)
side = torch.load(os.path.join(side_root, f"{stem}.vitl.sample8x8_fp16.pt"), map_location="cpu", weights_only=False)
pos = {u: i for i, u in enumerate(side["uids"])}
fig, axes = plt.subplots(len(which), 3, figsize=(15, 5 * len(which)))
for row, k in enumerate(which):
    fi = int(fidx[k]); uid = fr.uid.iloc[fi]
    jb = side["jpeg"][pos[uid]]; img = Image.open(io.BytesIO(jb)).convert("RGB")
    w, h = img.size; sc = 518 / min(w, h); img = img.resize((max(round(w * sc), 518), max(round(h * sc), 518)), Image.BICUBIC)
    w2, h2 = img.size; img = img.crop(((w2 - 518) // 2, (h2 - 518) // 2, (w2 - 518) // 2 + 518, (h2 - 518) // 2 + 518))
    best = np.full(1089, -np.inf); lab = np.full(1089, -1)
    for f_, at, toks, vals in C[C[:, 0] == fi]:
        if not el[at]: continue
        r = vals.astype(np.float32) / tau[at]; t = toks.astype(np.int64); b = r > best[t]; best[t[b]] = r[b]; lab[t[b]] = at
    rng = np.random.default_rng(0)
    def colour(m):
        u = np.unique(m); pal = {x: rng.random(3) for x in u}; return np.stack([pal[x] for x in m]).reshape(G, G, 3)
    axes[row, 0].imshow(img); axes[row, 0].set_title(f"{uid[:40]}")
    axes[row, 1].imshow(img); axes[row, 1].imshow(colour(A[k]), alpha=0.6, extent=(0, 518, 518, 0), interpolation="nearest"); axes[row, 1].set_title(f"stored raw top-1: {len(np.unique(A[k]))} atoms")
    axes[row, 2].imshow(img); axes[row, 2].imshow(colour(lab), alpha=0.6, extent=(0, 518, 518, 0), interpolation="nearest"); axes[row, 2].set_title(f"c/tau top-1 eligible: {len(np.unique(lab))} atoms")
    for ax in axes[row]: ax.axis("off")
plt.tight_layout(); out = os.path.join(os.path.dirname(__file__), f"viz_{stem}.png"); plt.savefig(out, dpi=60); print(out)
