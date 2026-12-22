# Read-only PROXY of the source-3 statistic (s37c) on the COMPLETE gemma4 square-crop captions, for a random sample of
# core atoms. Deviations from the registered run (stated): one family (gemma4); vocabulary floor applied inside the
# sample; English pipeline only (no language routing); atom sample, not all 3,348; second contrast pool = crops of the
# OTHER sampled atoms. Everything else uses the certified pieces unchanged (A5 terms_from_doc, pole_terms.fw_z, maxT).
import json, os, sys, time, collections
import numpy as np, pandas as pd
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import legc_caption_concept as CC
import pole_terms as PT
from name_match import agree

N_ATOMS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
RT = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms"
rng = np.random.default_rng(20260921)
S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "atoms", "is_control", "seq_half", "seq_key"])
sel = pd.read_parquet(os.path.join(STORE, "atoms_selected.parquet"))
pw = sel[~sel.underpowered]
atoms = np.sort(rng.choice(pw.atom.to_numpy(), N_ATOMS, replace=False))
aset = set(atoms.tolist())
S["hit"] = S.atoms.map(lambda l: [int(a) for a in l if int(a) in aset])
keep = S[S.is_control | (S.hit.map(len) > 0)].reset_index(drop=True)
need = set(keep.crop_id)
t0 = time.time(); txt = {}
with open(os.path.join(STORE, "captions", "arm-empty_molmo2.jsonl")) as f:
    for line in f:
        if '"caption"' not in line[:30]:
            continue
        r = json.loads(line)
        if r.get("type") == "caption" and r["image_uid"] in need:
            txt[r["image_uid"]] = r.get("text", "")
print(f"captions {len(txt):,} of {len(need):,} needed ({time.time()-t0:.0f}s)", flush=True)
keep = keep[keep.crop_id.isin(txt)].reset_index(drop=True)
nlp = CC._nlp("en")
terms = []
t0 = time.time()
for doc in nlp.pipe((txt[c][:2000] for c in keep.crop_id), batch_size=128):
    terms.append(CC.terms_from_doc(doc))
print(f"A5 terms for {len(terms):,} crops in {time.time()-t0:.0f}s", flush=True)
cnt = collections.Counter(t for s in terms for t in s)
voc = sorted(t for t, c in cnt.items() if c >= 20); tid = {t: i for i, t in enumerate(voc)}
P = np.zeros((len(keep), len(voc)), np.uint8)
for i, s in enumerate(terms):
    for t in s:
        j = tid.get(t)
        if j is not None:
            P[i, j] = 1
print(f"vocabulary {len(voc):,} terms (>=20 crops in the sample)", flush=True)

def one_atom(on_idx, off_idx, n_perm=200):
    rows = np.concatenate([on_idx, off_idx]); n_a, n_b = float(len(on_idx)), float(len(off_idx))
    Pr = P[rows].astype(np.float32)
    prior_p = np.maximum(Pr.mean(0), 1e-5); prior_p /= prior_p.sum()
    tot = Pr.sum(0); y_a = Pr[: len(on_idx)].sum(0)
    z = PT.fw_z(y_a, n_a, tot - y_a, n_b, prior_p, a0=n_a)
    O = np.zeros((n_perm, len(rows)), np.float32)
    for p_ in range(n_perm):
        O[p_, rng.choice(len(rows), len(on_idx), replace=False)] = 1.0
    ya = O @ Pr
    zn = PT.fw_z(ya, n_a, tot[None, :] - ya, n_b, prior_p[None, :], a0=n_a)
    null = np.abs(zn).max(1)
    pv = (1 + (null[None, :] >= np.abs(z)[:, None]).sum(1)) / (n_perm + 1)
    return z, (pv <= 0.05) & (z > 0)

off_idx = np.flatnonzero(keep.is_control.to_numpy())
target = np.flatnonzero(~keep.is_control.to_numpy())
rows_by = collections.defaultdict(list)
for i, h in enumerate(keep.hit):
    for a in h:
        rows_by[a].append(i)
chb = pd.read_parquet(os.path.join(RT, "atom_terms_channel_b.parquet"), columns=["atom", "ranked_terms"])
chb = chb[chb.atom.isin(aset)].set_index("atom").ranked_terms.map(lambda a: [str(x) for x in a[:50]]).to_dict()
recs = []
for a in atoms:
    on = np.asarray(rows_by[int(a)])
    pool2 = np.setdiff1d(target, on); off2 = rng.choice(pool2, min(5000, len(pool2)), replace=False)
    z, sig = one_atom(on, off_idx); z2, sig2 = one_atom(on, off2)
    order = np.argsort(-z)
    val = [voc[j] for j in order if sig[j]]; strict = [voc[j] for j in order if sig[j] and sig2[j]]
    recs.append({"atom": int(a), "n_crops": len(on), "validated": val, "strict": strict, "top10": [voc[j] for j in order[:10]],
                 "chB50": chb.get(int(a), [])})
R = pd.DataFrame(recs)
R["n_val"] = R.validated.map(len); R["n_strict"] = R.strict.map(len)
# channel-B ranking agreement (RANKING only, no withdrawn bar): strict crop names vs the atom's own top-50, vs shuffled atoms
own = np.array([len(agree(s, b)) > 0 for s, b in zip(R.strict, R.chB50)])
sh = []
for k in range(50):
    perm = rng.permutation(len(R))
    sh.append(np.mean([len(agree(s, R.chB50.iloc[p])) > 0 for s, p in zip(R.strict, perm)]))
own_top = np.array([len(agree(s[:3], b[:10])) > 0 for s, b in zip(R.strict, R.chB50)])
sh_top = []
for k in range(50):
    perm = rng.permutation(len(R))
    sh_top.append(np.mean([len(agree(s[:3], R.chB50.iloc[p][:10])) > 0 for s, p in zip(R.strict, perm)]))
# geometry join (from topmass_geometry.py)
try:
    geo = pd.read_parquet("topmass_per_atom.parquet").set_index("atom")
    R["top_side_px"] = R.atom.map(geo.top_med_side_px)
except Exception:
    R["top_side_px"] = np.nan
R["shell"] = pd.cut(R.atom, [-1, 4095, 8191, 16383, 40000], labels=["0-4095", "4096-8191", "8192-16383", "16384+"])
out = {"n_atoms": len(R), "n_control": int(len(off_idx)), "vocab": len(voc),
       "share_atoms_validated_vs_random": float((R.n_val > 0).mean()),
       "share_atoms_strict": float((R.n_strict > 0).mean()),
       "strict_names_per_named_atom_median": float(R[R.n_strict > 0].n_strict.median()) if (R.n_strict > 0).any() else 0,
       "chB_top50_agree_own": float(own.mean()), "chB_top50_agree_shuffled_mean": float(np.mean(sh)), "chB_top50_agree_shuffled_sd": float(np.std(sh)),
       "chB_top10_vs_strict_top3_own": float(own_top.mean()), "chB_top10_vs_strict_top3_shuffled_mean": float(np.mean(sh_top)), "chB_top10_vs_strict_top3_shuffled_sd": float(np.std(sh_top)),
       "strict_by_shell": R.groupby("shell", observed=True).n_strict.apply(lambda s: [int(len(s)), float((s > 0).mean())]).to_dict()}
if R.top_side_px.notna().any():
    R["size_band"] = pd.cut(R.top_side_px, [0, 194, 350, 517, 519], labels=["<194px", "194-350", "350-517", "full-width"])
    out["strict_by_topmass_size"] = R.groupby("size_band", observed=True).n_strict.apply(lambda s: [int(len(s)), float((s > 0).mean())]).to_dict()
R.to_parquet("square_crop_proxy_atoms_molmo2.parquet")
print(json.dumps(out, indent=1, default=str))
for r in R.sample(25, random_state=1).itertuples():
    print(f"a{r.atom} strict={r.strict[:6]} | val={r.validated[:4]} | chB={r.chB50[:4]}")
