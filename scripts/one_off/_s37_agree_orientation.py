"""Is channel A x channel B's tight negative Spearman (median -0.47 over 30k atoms) a SIGN FLIP or an
artefact of the rank-fill in the agreement statistic? Three tests, no re-run needed:
 (1) synthetic: two DISJOINT top-lists pushed through the same fill convention -> what rho does it force?
 (2) orientation: for a sample of atoms, recompute channel A's z over the FULL vocabulary (certified GPU
     form) and correlate it with channel B's full centered-cosine profile -> sign of genuine agreement.
 (3) fill-free statistic: Spearman on the INTERSECTION of the two top-lists only (>= 5 terms), plus
     overlap@10/@50, for every atom.
Writes region_terms/agreement_orientation.json."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.abspath("graph_pipeline")); os.chdir("graph_pipeline")
import pandas as pd, torch
from scipy import sparse
import s37_region_terms as S37

OUT = S37.OUT
rng = np.random.default_rng(0)
out = {}

# ---- (1) the fill convention on disjoint lists ---------------------------------------------------
def rho_fill(ra, rb):
    common = sorted(set(ra) | set(rb[:200]))
    pa = {t: i for i, t in enumerate(ra)}; pb = {t: i for i, t in enumerate(rb)}
    xa = np.array([pa.get(t, len(ra)) for t in common]); xb = np.array([pb.get(t, len(rb)) for t in common])
    return float(np.corrcoef(np.argsort(np.argsort(xa)), np.argsort(np.argsort(xb)))[0, 1])
sim = []
for _ in range(200):
    ids = rng.permutation(11571)
    sim.append(rho_fill(list(ids[:50]), list(ids[50:250])))          # fully disjoint by construction
out["synthetic_disjoint_lists"] = {"n": len(sim), "rho_mean": float(np.mean(sim)), "rho_sd": float(np.std(sim)),
                                   "note": "channel A top-50 vs channel B top-200, no shared terms, same fill as cmd_agree"}

# ---- (2) orientation on the full vocabulary ------------------------------------------------------
voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet"))
P = sparse.load_npz(os.path.join(OUT, "presence.npz")).tocsr()
fr = S37._caption_frame_rows()
fr, Fm, cells_csc, n_have, n_miss = S37._region_codes_for_frames(fr)
keep = pd.Index(json.load(open(os.path.join(OUT, "vocabulary_meta.json")))["uids"]).get_indexer(fr.image_uid)
Pd = P[keep].toarray().astype(np.float32)
prior_p = np.maximum(Pd.mean(0), 1e-5); prior_p /= prior_p.sum()
dev = "cuda" if torch.cuda.is_available() else "cpu"
Pt, tot, prior_t, bidx, gen = S37._torch_setup(Pd, prior_p, fr.block5km.values, dev)
B = pd.read_parquet(os.path.join(OUT, "atom_terms_channel_b.parquet")).set_index("atom")
prof = np.load(os.path.join(OUT, "atom_term_profile_channel_b.npy"), mmap_mode="r")   # rows follow B's order
brow = {a: i for i, a in enumerate(B.index)}
A = pd.read_parquet(os.path.join(OUT, "atom_terms_channel_a.parquet")).set_index("atom")
cand = [a for a in A.index if a in brow][:1000]
sel = list(rng.choice(cand, size=20, replace=False))
rs = []
for at in sel:
    on = Fm[:, int(at)].toarray().ravel()
    za, _, _ = S37.channel_a_one_torch(Pt, tot, on, prior_t, bidx, 100, gen)
    zb = np.asarray(prof[brow[int(at)]], np.float32)
    r_p = float(np.corrcoef(za, zb)[0, 1])
    r_s = float(np.corrcoef(np.argsort(np.argsort(za)), np.argsort(np.argsort(zb)))[0, 1])
    rs.append({"atom": int(at), "pearson_full_vocab": r_p, "spearman_full_vocab": r_s})
out["orientation_full_vocabulary"] = {"n_atoms": len(rs), "spearman_mean": float(np.mean([r["spearman_full_vocab"] for r in rs])),
                                      "spearman_min": float(np.min([r["spearman_full_vocab"] for r in rs])),
                                      "spearman_max": float(np.max([r["spearman_full_vocab"] for r in rs])),
                                      "n_positive": int(sum(r["spearman_full_vocab"] > 0 for r in rs)), "per_atom": rs}

# ---- (3) fill-free agreement for every atom ------------------------------------------------------
ti = {t: i for i, t in enumerate(voc.term)}
rows = []
for at in sorted(set(A.index) & set(B.index)):
    ra = [ti[t] for t in A.loc[at].ranked_terms]; rb = list(B.loc[at].ranked_term_ids)
    inter = [t for t in ra if t in set(rb)]
    rho = float("nan")
    if len(inter) >= 5:
        pa = {t: i for i, t in enumerate(ra)}; pb = {t: i for i, t in enumerate(rb)}
        xa = np.array([pa[t] for t in inter]); xb = np.array([pb[t] for t in inter])
        rho = float(np.corrcoef(np.argsort(np.argsort(xa)), np.argsort(np.argsort(xb)))[0, 1])
    rows.append({"atom": int(at), "n_intersection_top50_top200": len(inter), "spearman_intersection": rho,
                 "overlap_at10": S37.overlap_at(ra, rb, 10), "overlap_at50": len(set(ra[:50]) & set(rb[:50]))})
df = pd.DataFrame(rows); df.to_parquet(os.path.join(OUT, "atom_terms_agreement_intersection.parquet"), index=False)
ok = df.spearman_intersection.notna()
out["fill_free_intersection"] = {"n_atoms": len(df), "n_with_ge5_common": int(ok.sum()),
                                 "intersection_size_quantiles": np.quantile(df.n_intersection_top50_top200, [.1, .5, .9]).tolist(),
                                 "spearman_quantiles": (df.spearman_intersection[ok].quantile([.05, .25, .5, .75, .95]).round(3).to_dict() if ok.any() else None),
                                 "overlap_at10_mean": float(df.overlap_at10.mean()), "overlap_at50_mean": float(df.overlap_at50.mean())}
json.dump(out, open(os.path.join(OUT, "agreement_orientation.json"), "w"), indent=1, default=float)
print(json.dumps({k: (v if k != "orientation_full_vocabulary" else {kk: vv for kk, vv in v.items() if kk != "per_atom"}) for k, v in out.items()}, indent=1))
