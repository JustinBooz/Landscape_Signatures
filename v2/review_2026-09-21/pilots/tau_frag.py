# Read-only: do core-atom seed components behave like objects (a strong core that survives a higher bar as ONE piece)
# or like thresholded texture (fragmenting into several pieces)? Re-label each stored component at 1.25 x tau_a using
# the stored per-token contributions (contrib.npy holds the seeded tokens only, so only raising the bar is possible).
import numpy as np, pandas as pd, json, sys
from scipy import ndimage
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit/"
stems = sys.argv[1:]
tau = pd.read_parquet("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet").set_index("atom").tau.to_numpy()
core = set(pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/atoms_selected.parquet").atom.tolist())
G = 33; st = np.ones((3, 3), bool); rows = []
for s in stems:
    C = np.load(FIT + s + ".contrib.npy", allow_pickle=True)
    for fi, at, toks, vals in C:
        at = int(at)
        if at not in core:
            continue
        toks = np.asarray(toks, np.int64); vals = np.asarray(vals, np.float32)
        keep = toks[vals >= 1.25 * tau[at]]
        m = np.zeros(G * G, bool); m[keep] = True
        lab, n = ndimage.label(m.reshape(G, G), structure=st)
        sizes = np.bincount(lab.ravel())[1:] if n else np.array([], int)
        rows.append((at, len(toks), n, int((sizes >= 2).sum()), float(len(keep) / len(toks))))
    del C
D = pd.DataFrame(rows, columns=["atom", "n_tok", "n_pieces_125", "n_pieces_ge2_125", "kept_frac"])
out = {"core_components": int(len(D))}
for lo, hi in [(2, 4), (5, 9), (10, 36), (37, 144), (145, 2000)]:
    d = D[(D.n_tok >= lo) & (D.n_tok <= hi)]
    if len(d):
        out[f"size_{lo}-{hi}"] = {"n": int(len(d)), "vanish_share": float((d.n_pieces_ge2_125 == 0).mean()),
                                   "one_piece_share": float((d.n_pieces_ge2_125 == 1).mean()), "fragments_share(>=2 pieces)": float((d.n_pieces_ge2_125 >= 2).mean()),
                                   "median_kept_frac": float(d.kept_frac.median()), "mean_pieces": float(d.n_pieces_ge2_125.mean())}
print(json.dumps(out, indent=1))
