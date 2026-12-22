# Read-only PROXY v2 of the source-3 statistic (s37c) — same as square_crop_proxy.py plus:
#  * A5 terms cached (pickle) so the vocabulary floor can be varied;
#  * FLOOR argument: 20 = floor inside the ~11 % sample (optimistic); 2 or 3 = emulates the REGISTERED floor of 20 crops
#    over the full 320k-crop store (a term in 20 of 320k crops appears in ~2 of a 34.5k-crop sample);
#  * negative control: 100 "pseudo-atoms" = 100 crops drawn at random from the pooled TARGET crops of the sampled atoms
#    (being some atom's top crop, but no single atom), tested exactly like a real atom.
import json, os, sys, time, collections, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import pole_terms as PT
from name_match import agree

FAM = sys.argv[1]; FLOOR = int(sys.argv[2]); N_ATOMS = 300
SP = os.path.dirname(os.path.abspath(__file__))
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
RT = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms"
rng = np.random.default_rng(20260921)
S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "atoms", "is_control"])
sel = pd.read_parquet(os.path.join(STORE, "atoms_selected.parquet")); pw = sel[~sel.underpowered]
atoms = np.sort(rng.choice(pw.atom.to_numpy(), N_ATOMS, replace=False)); aset = set(atoms.tolist())
S["hit"] = S.atoms.map(lambda l: [int(a) for a in l if int(a) in aset])
keep = S[S.is_control | (S.hit.map(len) > 0)].reset_index(drop=True)
cache = os.path.join(SP, f"a5terms_{FAM}.pkl")
if os.path.exists(cache):
    tmap = pickle.load(open(cache, "rb"))
else:
    import legc_caption_concept as CC
    need = set(keep.crop_id); txt = {}
    with open(os.path.join(STORE, "captions", f"arm-empty_{FAM}.jsonl")) as f:
        for line in f:
            if '"caption"' not in line[:30]:
                continue
            r = json.loads(line)
            if r.get("type") == "caption" and r["image_uid"] in need:
                txt[r["image_uid"]] = r.get("text", "")
    nlp = CC._nlp("en"); ids = list(txt)
    tmap = {c: CC.terms_from_doc(d) for c, d in zip(ids, nlp.pipe((txt[c][:2000] for c in ids), batch_size=128))}
    pickle.dump(tmap, open(cache, "wb"))
keep = keep[keep.crop_id.isin(tmap)].reset_index(drop=True)
terms = [tmap[c] for c in keep.crop_id]
cnt = collections.Counter(t for s in terms for t in s)
voc = sorted(t for t, c in cnt.items() if c >= FLOOR); tid = {t: i for i, t in enumerate(voc)}
P = np.zeros((len(keep), len(voc)), np.uint8)
for i, s in enumerate(terms):
    for t in s:
        j = tid.get(t)
        if j is not None:
            P[i, j] = 1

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
    return z, (pv <= 0.05) & (z > 0), float(np.quantile(null, 0.95))

off_idx = np.flatnonzero(keep.is_control.to_numpy()); target = np.flatnonzero(~keep.is_control.to_numpy())
rows_by = collections.defaultdict(list)
for i, h in enumerate(keep.hit):
    for a in h:
        rows_by[a].append(i)
chb = pd.read_parquet(os.path.join(RT, "atom_terms_channel_b.parquet"), columns=["atom", "ranked_terms"])
chb = chb[chb.atom.isin(aset)].set_index("atom").ranked_terms.map(lambda a: [str(x) for x in a[:50]]).to_dict()
recs = []; bars = []
units = [("atom", int(a), np.asarray(rows_by[int(a)], dtype=np.int64)) for a in atoms if len(rows_by[int(a)]) >= 30] + [("pseudo", -k, rng.choice(target, 100, replace=False)) for k in range(1, 101)]
for kind, a, on in units:
    pool2 = np.setdiff1d(target, on); off2 = rng.choice(pool2, min(5000, len(pool2)), replace=False)
    z, sig, b1 = one_atom(on, off_idx); z2, sig2, b2 = one_atom(on, off2); bars.append(b1)
    order = np.argsort(-z)
    recs.append({"kind": kind, "atom": a, "n_crops": len(on), "validated": [voc[j] for j in order if sig[j]],
                 "strict": [voc[j] for j in order if sig[j] and sig2[j]], "chB50": chb.get(a, [])})
R = pd.DataFrame(recs); R["n_val"] = R.validated.map(len); R["n_strict"] = R.strict.map(len)
A = R[R.kind == "atom"].reset_index(drop=True); Q = R[R.kind == "pseudo"]
own = np.array([len(agree(s, b)) > 0 for s, b in zip(A.strict, A.chB50)])
sh = [np.mean([len(agree(s, A.chB50.iloc[p])) > 0 for s, p in zip(A.strict, rng.permutation(len(A)))]) for _ in range(50)]
own3 = np.array([len(agree(s[:3], b[:10])) > 0 for s, b in zip(A.strict, A.chB50)])
sh3 = [np.mean([len(agree(s[:3], A.chB50.iloc[p][:10])) > 0 for s, p in zip(A.strict, rng.permutation(len(A)))]) for _ in range(50)]
out = {"n_atoms_powered": int(len(A)), "n_control_captioned": int(len(off_idx)), "family": FAM, "floor": FLOOR, "vocab": len(voc), "maxT_bar95_median": float(np.median(bars)),
       "atoms_validated_vs_random": float((A.n_val > 0).mean()), "atoms_strict": float((A.n_strict > 0).mean()),
       "strict_per_named_median": float(A[A.n_strict > 0].n_strict.median()) if (A.n_strict > 0).any() else 0.0,
       "pseudo_validated_vs_random": float((Q.n_val > 0).mean()), "pseudo_strict": float((Q.n_strict > 0).mean()),
       "chB50_own": float(own.mean()), "chB50_shuffled": [float(np.mean(sh)), float(np.std(sh))],
       "strict3_vs_chB10_own": float(own3.mean()), "strict3_vs_chB10_shuffled": [float(np.mean(sh3)), float(np.std(sh3))]}
R.to_parquet(os.path.join(SP, f"proxy_v2_{FAM}_floor{FLOOR}.parquet"))
print(json.dumps(out, indent=1))
