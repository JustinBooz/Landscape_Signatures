# Read-only measurement on a few native-seed shards: what would SAM be asked to segment, per core atom?
import numpy as np, pandas as pd, json, sys
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit/"
STEMS = ["fov90__corrected-google-000077", "fov90__corrected-mapillary_pano_ch-000169",
         "fov_capped__corrected-apple-000086", "native__corrected-commonscore-000025",
         "native__corrected-flickrcore-000049", "native__corrected-mapillary_sequence-000007",
         "native_corrected__expansion-mapillary_expansion-001001", "native_corrected__expansion-mapillary_expansion-001114"]
sel = pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/atoms_selected.parquet")
core = set(sel.atom.tolist())
tau = pd.read_parquet("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet")
G = 33; TOKPX = 16 * 518 / 528
allseeds = []; lab_core_share = []; lab_top_ncore = []; nframes = 0
for st in STEMS:
    s = np.load(FIT + st + ".seeds.npz"); S = pd.DataFrame(s["seeds"]); S["stem"] = st
    nframes += len(s["fit_idx"])
    allseeds.append(S)
    L = np.load(FIT + st + ".labels33.npz")["atom"]
    iscore = np.isin(L, list(core)); lab_core_share.append(iscore.mean(1))
S = pd.concat(allseeds, ignore_index=True)
S["h"] = S.r1.astype(int) - S.r0 + 1; S["w"] = S.c1.astype(int) - S.c0 + 1
S["bbox_frac"] = S.h * S.w / (G * G); S["bbox_px"] = np.maximum(S.h, S.w) * TOKPX
S["core"] = S.atom.isin(core)
out = {"n_frames": int(nframes), "n_seeds": int(len(S)), "seeds_per_frame_mean": float(len(S) / nframes),
       "core_seed_share": float(S.core.mean()), "core_seeds_per_frame": float(S.core.sum() / nframes)}
for tag, D in [("all", S), ("core", S[S.core])]:
    out[tag] = {"n_tokens_q": np.percentile(D.n_tokens, [10, 25, 50, 75, 90, 99]).tolist(),
                "share_n_tokens_le4": float((D.n_tokens <= 4).mean()), "share_n_tokens_le9": float((D.n_tokens <= 9).mean()),
                "bbox_maxside_px_q": np.percentile(D.bbox_px, [10, 25, 50, 75, 90]).tolist(),
                "share_bbox_gt_75pct_frame": float((D.bbox_frac > 0.75).mean()), "share_bbox_gt_50pct_frame": float((D.bbox_frac > 0.5).mean()),
                "share_n_tokens_gt_75pct": float((D.n_tokens > 0.75 * G * G).mean())}
# per core atom: firing frames, components per firing frame, median size -> classes
C = S[S.core]
pa = C.groupby("atom").agg(n_seeds=("n_tokens", "size"), n_frames=("fit_idx", "nunique"), med_tok=("n_tokens", "median"),
                           med_bbox_px=("bbox_px", "median"), max_frac=("bbox_frac", "max"))
pa["comp_per_frame"] = pa.n_seeds / pa.n_frames
pw = pa[pa.n_frames >= 5]
out["core_atoms_seen"] = int(len(pa)); out["core_atoms_ge5_frames"] = int(len(pw))
out["per_atom_med_tokens_q"] = np.percentile(pw.med_tok, [10, 25, 50, 75, 90]).tolist()
out["per_atom_comp_per_frame_q"] = np.percentile(pw.comp_per_frame, [10, 25, 50, 75, 90]).tolist()
out["per_atom_med_bbox_px_q"] = np.percentile(pw.med_bbox_px, [10, 25, 50, 75, 90]).tolist()
# crude classes (characterisation only): speck = median comp <= 4 tokens; compact = 5..36 tokens (<= ~94 px blob); large = >36
out["per_atom_class_share"] = {"speck_le4": float((pw.med_tok <= 4).mean()), "compact_5_36": float(((pw.med_tok > 4) & (pw.med_tok <= 36)).mean()),
                               "large_gt36": float((pw.med_tok > 36).mean()), "large_gt144_(>square-crop_centre)": float((pw.med_tok > 144).mean())}
lc = np.concatenate(lab_core_share)
out["labels33_share_tokens_top1_core_q"] = np.percentile(lc, [10, 50, 90]).tolist()
# shells
sel["shell"] = pd.cut(sel.atom, [-1, 4095, 8191, 16383, 40000], labels=["0-4095", "4096-8191", "8192-16383", "16384+"])
out["core_by_shell"] = sel.shell.value_counts().sort_index().to_dict()
t = tau.set_index("atom")
out["enc_dec_cos_core_q"] = np.percentile(t.loc[list(core), "enc_dec_cos"], [5, 25, 50]).tolist()
out["enc_dec_divergent_core_share"] = float(t.loc[list(core), "enc_dec_divergent"].mean())
out["enc_dec_divergent_all_share"] = float(t.enc_dec_divergent.mean())
pw.reset_index().to_parquet(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
print(json.dumps(out, indent=1, default=str))
