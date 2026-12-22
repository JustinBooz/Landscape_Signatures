# READ-ONLY first look at source 3 (square-crop captions) BEFORE its registered statistic runs. v2 adds: ON-set coherence,
# a kNN-cluster null (maximally coherent random sets), and the two-witness agreement with a channel-B-style ranking
# computed on the SAME ON crops for every group (so the two-witness rate has a null too) plus the stored ranking for atoms.
# Crude term extraction (unigrams + adjacent content bigrams, sklearn stop words) — NOT the certified A5 extractor.
# Memory: RSS < ~2 GB; tokens read with pread (no mmap).
import json, os, re, sys, time
from array import array
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
from name_match import agree

SP = "/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad"
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
G = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl"
FAM = sys.argv[1] if len(sys.argv) > 1 else "gemma4"
N_PERM, ALPHA, N_REAL_EACH, N_RAND, N_SHUF, N_KNN, SEED = 100, 0.05, 150, 300, 100, 150, 20260921
rng = np.random.default_rng(SEED)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

# ---------------- captions -> crop x term presence
S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "is_control", "atoms", "seq_key", "region_row", "seq_half"])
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
dfreq = np.asarray((P > 0).sum(0)).ravel(); kt = np.flatnonzero(dfreq >= 20)
inv = {j: t for t, j in term_id.items()}; voc = [inv[j] for j in kt]; del term_id, inv
P = P[:, kt].tocsr(); log(f"vocabulary >= 20 crops: {len(voc):,}")
ctrl = np.flatnonzero(S.is_control.to_numpy() & has)
tgt = np.flatnonzero(~S.is_control.to_numpy() & has)
seq = S.seq_key.to_numpy(); half = S.seq_half.to_numpy()
base = np.asarray(P[ctrl].sum(0)).ravel() / len(ctrl)

# ---------------- tokens of the target crops (8x8 dino.txt-aligned, channel-B centering)
FN = os.path.join(G, "region_axes/gather/fit8_aligned.npy"); NROW = 12800000; HDR = os.path.getsize(FN) - NROW * 2048
ref = np.load(os.path.join(G, "region_terms/channel_b_reference.npz")); mu = ref["mu_img"].astype(np.float32)
rr = S.region_row.to_numpy()[tgt].astype(np.int64); o = np.argsort(rr); fd = os.open(FN, os.O_RDONLY)
X = np.empty((len(tgt), 1024), np.float16)
for b in range(0, len(o), 20000):
    ii = o[b:b + 20000]
    x = np.stack([np.frombuffer(os.pread(fd, 2048, HDR + int(r_) * 2048), np.float16) for r_ in rr[ii]]).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6); x -= mu
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6); X[ii] = x.astype(np.float16)
pos = np.full(len(S), -1, np.int64); pos[tgt] = np.arange(len(tgt))
log(f"tokens for {len(tgt):,} target crops")
Tp = np.load(os.path.join(G, "region_terms/text_patch_matrix.npy")).astype(np.float32); Tp /= np.maximum(np.linalg.norm(Tp, axis=1, keepdims=True), 1e-6)
Tc = Tp - ref["mu_txt"].astype(np.float32); Tc /= np.maximum(np.linalg.norm(Tc, axis=1, keepdims=True), 1e-6); del Tp
m_t = ref["m_t"].astype(np.float32); s_t = ref["s_t"].astype(np.float32)
bvoc = pd.read_parquet(os.path.join(G, "region_terms/vocabulary.parquet")).term.astype(str).to_numpy()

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
    yn = np.asarray(Pr.T @ O).T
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

def evaluate(on, stored=None):
    """Cross-fitted: names selected on capture half A (strict: vs control AND vs other crops, maxT), the top-3 selected
    names then tested on half B alone vs control (per-term permutation p, no re-selection); and the reverse direction."""
    pool2 = np.setdiff1d(tgt, on); off2 = rng.choice(pool2, min(5000, len(pool2)), replace=False)
    out = {"n_on": int(len(on))}
    confirmed_any = False; sel_any = False; names_conf = []
    for h in (0, 1):
        A = on[half[on] == h]; B = on[half[on] != h]
        if len(A) < 20 or len(B) < 20:
            continue
        z1, s1, _ = one(A, ctrl); z2, s2, _ = one(A, off2)
        cand = np.flatnonzero(s1 & s2); cand = cand[np.argsort(-z1[cand])][:3]
        if len(cand) == 0:
            continue
        sel_any = True
        zb, _, precb = one(B, ctrl)                      # z on the held-out half; per-term permutation p below
        rows = np.concatenate([B, ctrl]); Pr = P[rows][:, cand].toarray(); nb_ = len(B)
        obs = Pr[:nb_].mean(0); cnt = np.zeros(len(cand))
        for p in range(200):
            idx = rng.choice(len(rows), nb_, replace=False); cnt += (Pr[idx].mean(0) >= obs)
        pv = (1 + cnt) / 201
        ok = (pv <= 0.05) & (zb[cand] > 0)
        if ok.any():
            confirmed_any = True; names_conf += [voc[j] for j in cand[ok]]
    out.update({"selected_on_a_half": sel_any, "confirmed_held_out": confirmed_any, "names_confirmed": names_conf[:6],
                "coherence": float(np.linalg.norm(X[pos[on]].astype(np.float32).mean(0))),
                "n_half0": int((half[on] == 0).sum())})
    return out

recs = []
# ---------------- real core atoms, stratified by the specificity_v2 real-atom score at the reported bar
mx = np.load(os.path.join(SP, "spec_real_mx.npy"))
atoms_by = {}
for i in tgt:
    for a in S.atoms.iat[i]:
        atoms_by.setdefault(int(a), []).append(i)
core = np.array(sorted(a for a, v in atoms_by.items() if len(v) >= 60))
spec = core[mx[core] > 5.567]; nons = core[mx[core] <= 5.567]
cbs = pd.read_parquet(os.path.join(G, "region_terms/atom_terms_channel_b.parquet"), columns=["atom", "ranked_terms"])
cbs = dict(zip(cbs.atom.astype(int), cbs.ranked_terms.map(list)))
for grp, pool_ in (("real_specific", spec), ("real_nonspecific", nons)):
    for a in rng.choice(pool_, min(N_REAL_EACH, len(pool_)), replace=False):
        r = evaluate(np.array(atoms_by[int(a)])); r.update(group=grp, unit=int(a)); recs.append(r)
    log(f"{grp} done")
del cbs
# ---------------- FWER sanity: 100 random target crops, seq-capped
for u in range(N_SHUF):
    r = evaluate(cap_top(rng.permutation(tgt))); r.update(group="random_crops", unit=u); recs.append(r)
log("random crops done")
# ---------------- kNN clusters: random seed crop + nearest neighbours in token space (seq-capped) = coherent random sets
for u in range(N_KNN):
    q = X[rng.integers(len(tgt))].astype(np.float32); sims = np.empty(len(tgt), np.float32)
    for b in range(0, len(tgt), 50000):
        sims[b:b + 50000] = X[b:b + 50000].astype(np.float32) @ q
    r = evaluate(cap_top(tgt[np.argsort(-sims)[:3000]])); r.update(group="knn_cluster", unit=u); recs.append(r)
log("knn done")
# ---------------- random directions over the same captioned pool
D = rng.standard_normal((1024, N_RAND)).astype(np.float32); D /= np.linalg.norm(D, axis=0, keepdims=True)
proj = np.empty((len(tgt), N_RAND), np.float32)
for b in range(0, len(tgt), 50000):
    proj[b:b + 50000] = X[b:b + 50000].astype(np.float32) @ D
for u in range(N_RAND):
    r = evaluate(cap_top(tgt[np.argsort(-proj[:, u])[:5000]])); r.update(group="random_direction", unit=u); recs.append(r)
log("random directions done")

df = pd.DataFrame(recs); df.to_parquet(os.path.join(SP, f"crop_pilot3_{FAM}.parquet"), index=False)
summ = df.groupby("group").agg(n=("unit", "size"), selected=("selected_on_a_half", "mean"), confirmed=("confirmed_held_out", "mean"),
                               coherence=("coherence", "median"), half0_median=("n_half0", "median"))
print(summ.to_string())
for g in ("real_specific", "real_nonspecific", "knn_cluster", "random_direction"):
    sub = df[(df.group == g) & df.confirmed_held_out].head(10)
    print(g, [(int(r.unit), list(r.names_confirmed)[:3]) for r in sub.itertuples()])
json.dump({"family": FAM, "summary": json.loads(summ.to_json()), "n_ctrl": int(len(ctrl)), "seed": SEED}, open(os.path.join(SP, f"crop_pilot3_{FAM}.json"), "w"), indent=1)
log("done")
