# READ-ONLY first look at source 3 (gemma4 square-crop captions, complete) BEFORE its registered statistic runs.
# Question: does the registered crop statistic (FW z, maxT label permutation, vs control AND vs other-atom crops)
# name REAL core atoms more often than RANDOM DIRECTIONS whose top-100 crops are drawn from the same captioned pool?
# Crude term extraction (unigrams + adjacent content bigrams, sklearn stop words) — NOT the certified A5 extractor.
# RSS target < 3 GB; tokens read with pread (no mmap).
import json, os, re, sys, time
from array import array
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP

SP = "/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad"
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
G = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl"
FAM = sys.argv[1] if len(sys.argv) > 1 else "gemma4"
N_PERM, ALPHA, N_REAL_EACH, N_RAND, N_SHUF, SEED = 100, 0.05, 150, 300, 100, 20260921
rng = np.random.default_rng(SEED)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "is_control", "atoms", "seq_key", "region_row"])
cid = {c: i for i, c in enumerate(S.crop_id)}
tok_re = re.compile(r"[a-z]+(?:-[a-z]+)*")
term_id = {}; R = array("i"); C = array("i"); has = np.zeros(len(S), bool)
with open(os.path.join(STORE, "captions", f"arm-empty_{FAM}.jsonl")) as fh:
    for line in fh:
        if not line.startswith('{"type": "caption"'):
            continue
        d = json.loads(line); i = cid.get(d["image_uid"])
        if i is None or has[i]:
            continue
        has[i] = True
        w = tok_re.findall(d["text"].lower())
        keep = [x for x in w if x not in STOP and len(x) > 2]
        terms = set(keep) | {a + " " + b for a, b in zip(w, w[1:]) if a not in STOP and b not in STOP and len(a) > 2 and len(b) > 2}
        for t in terms:
            j = term_id.get(t)
            if j is None:
                j = term_id[t] = len(term_id)
            R.append(i); C.append(j)
log(f"{FAM}: {int(has.sum()):,} captioned crops, {len(term_id):,} raw terms, {len(R):,} nnz")
P = sparse.csr_matrix((np.ones(len(R), np.float32), (np.frombuffer(R, np.int32), np.frombuffer(C, np.int32))), shape=(len(S), len(term_id)))
del R, C
df = np.asarray((P > 0).sum(0)).ravel(); kt = np.flatnonzero(df >= 20)
inv = {j: t for t, j in term_id.items()}; voc = [inv[j] for j in kt]; del term_id, inv
P = P[:, kt].tocsr(); log(f"vocabulary >= 20 crops: {len(voc):,}")

ctrl = np.flatnonzero(S.is_control.to_numpy() & has)
tgt = np.flatnonzero(~S.is_control.to_numpy() & has)
seq = S.seq_key.to_numpy()

def fw_z(y_a, n_a, y_b, n_b, prior_p, a0):
    a_w = a0 * prior_p
    la = np.log((y_a + a_w) / (n_a + a0 - y_a - a_w)); lb = np.log((y_b + a_w) / (n_b + a0 - y_b - a_w))
    return (la - lb) / np.sqrt(1.0 / (y_a + a_w) + 1.0 / (y_b + a_w))

def one(on, off):
    rows = np.concatenate([on, off]); Pr = P[rows]; na, nb = float(len(on)), float(len(off))
    tot = np.asarray(Pr.sum(0)).ravel(); prior = np.maximum(tot / len(rows), 1e-5); prior /= prior.sum()
    ya = np.asarray(Pr[: len(on)].sum(0)).ravel(); z = fw_z(ya, na, tot - ya, nb, prior, na)
    O = np.zeros((len(rows), N_PERM), np.float32)
    for p in range(N_PERM):
        O[rng.choice(len(rows), len(on), replace=False), p] = 1.0
    yn = np.asarray(Pr.T @ O).T                                   # (n_perm, V)
    zn = fw_z(yn, na, tot[None] - yn, nb, prior[None], na)
    null = np.abs(zn).max(1); pv = (1 + (null[None, :] >= np.abs(z)[:, None]).sum(1)) / (N_PERM + 1)
    return z, (pv <= ALPHA) & (z > 0), ya / na

def cap_top(order_idx, k=100, cap=2):
    out, cnt = [], {}
    for i in order_idx:
        s = seq[i]
        if cnt.get(s, 0) >= cap:
            continue
        cnt[s] = cnt.get(s, 0) + 1; out.append(i)
        if len(out) == k:
            break
    return np.array(out)

def evaluate(on, exclude=None):
    pool2 = np.setdiff1d(tgt, on if exclude is None else exclude)
    off2 = rng.choice(pool2, min(5000, len(pool2)), replace=False)
    z1, s1, prec = one(on, ctrl); z2, s2, _ = one(on, off2)
    strict = np.flatnonzero(s1 & s2)
    best = strict[np.argmax(z1[strict])] if len(strict) else -1
    base = np.asarray(P[ctrl].sum(0)).ravel() / len(ctrl)
    return {"n_on": int(len(on)), "n_sig_ctrl": int(s1.sum()), "n_strict": int(len(strict)),
            "best": voc[best] if best >= 0 else None, "best_prec": float(prec[best]) if best >= 0 else np.nan,
            "best_base": float(base[best]) if best >= 0 else np.nan,
            "top_ctrl": [voc[j] for j in np.argsort(-z1)[:5]]}

# --- real atoms: core ∩ specific vs core ∖ specific (specificity_v2 real-atom score, reported bar 5.567)
mx = np.load(os.path.join(SP, "spec_real_mx.npy"))
atoms_by = {}
for i in tgt:
    for a in S.atoms.iat[i]:
        atoms_by.setdefault(int(a), []).append(i)
core = np.array(sorted(a for a, v in atoms_by.items() if len(v) >= 60))
spec = core[mx[core] > 5.567]; nons = core[mx[core] <= 5.567]
pick = {"real_specific": rng.choice(spec, min(N_REAL_EACH, len(spec)), replace=False),
        "real_nonspecific": rng.choice(nons, min(N_REAL_EACH, len(nons)), replace=False)}
recs = []
for grp, ats in pick.items():
    for a in ats:
        on = np.array(atoms_by[int(a)]); r = evaluate(on); r.update(group=grp, unit=int(a)); recs.append(r)
    log(f"{grp} done ({len(ats)})")

# --- shuffled sets: 100 random target crops, seq-capped (FWER sanity)
for u in range(N_SHUF):
    on = cap_top(rng.permutation(tgt)); r = evaluate(on); r.update(group="random_crops", unit=u); recs.append(r)
log("random_crops done")

# --- random directions over the SAME captioned pool: tokens (8x8 dino.txt-aligned, channel-B centering), pread
FN = os.path.join(G, "region_axes/gather/fit8_aligned.npy"); NROW = 12800000; HDR = os.path.getsize(FN) - NROW * 2048
mu = np.load(os.path.join(G, "region_terms/channel_b_reference.npz"))["mu_img"].astype(np.float32)
rr = S.region_row.to_numpy()[tgt].astype(np.int64); o = np.argsort(rr); fd = os.open(FN, os.O_RDONLY)
X = np.empty((len(tgt), 1024), np.float16)
for b in range(0, len(o), 20000):
    ii = o[b:b + 20000]
    x = np.stack([np.frombuffer(os.pread(fd, 2048, HDR + int(r_) * 2048), np.float16) for r_ in rr[ii]]).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6); x -= mu
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6); X[ii] = x.astype(np.float16)
log(f"tokens for {len(tgt):,} target crops")
# sanity: crops of the same atom are closer to each other than random target crops (row mapping check)
sims = []
for a in pick["real_specific"][:30]:
    loc = np.searchsorted(tgt, np.array(atoms_by[int(a)])); v = X[loc].astype(np.float32); m = v.mean(0)
    sims.append(float(np.linalg.norm(m)))
rv = X[rng.choice(len(tgt), 100, replace=False)].astype(np.float32).mean(0)
log(f"row-mapping sanity: |mean token| same-atom median {np.median(sims):.3f} vs random-100 {np.linalg.norm(rv):.3f}")
D = rng.standard_normal((1024, N_RAND)).astype(np.float32); D /= np.linalg.norm(D, axis=0, keepdims=True)
proj = np.empty((len(tgt), N_RAND), np.float32)
for b in range(0, len(tgt), 50000):
    proj[b:b + 50000] = X[b:b + 50000].astype(np.float32) @ D
del X
for u in range(N_RAND):
    ordr = np.argsort(-proj[:, u])[:5000]
    sel = cap_top(tgt[ordr])
    r = evaluate(sel); r.update(group="random_direction", unit=u); recs.append(r)
    if (u + 1) % 50 == 0:
        log(f"random directions {u + 1}/{N_RAND}")

df = pd.DataFrame(recs); df.to_parquet(os.path.join(SP, f"crop_pilot_{FAM}.parquet"), index=False)
summ = df.groupby("group").agg(n=("unit", "size"), named_vs_control=("n_sig_ctrl", lambda s: float((s > 0).mean())),
                               named_strict=("n_strict", lambda s: float((s > 0).mean())), strict_terms_median=("n_strict", "median"),
                               best_prec_median=("best_prec", "median"), best_base_median=("best_base", "median"))
print(summ.to_string())
for g in ("real_specific", "real_nonspecific", "random_direction"):
    sub = df[(df.group == g) & df.best.notna()].head(12)
    print(g, [(int(r.unit), r.best, round(r.best_prec, 2), round(r.best_base, 3)) for r in sub.itertuples()])
json.dump({"family": FAM, "summary": json.loads(summ.to_json()), "n_vocab": len(voc), "n_ctrl": int(len(ctrl)), "n_target": int(len(tgt)),
           "n_perm": N_PERM, "seed": SEED}, open(os.path.join(SP, f"crop_pilot_{FAM}.json"), "w"), indent=1)
log("done")
