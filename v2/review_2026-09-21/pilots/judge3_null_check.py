# Judge-3 read-only check: does the s37c-faithful statistic (certified A5 terms, a0 = n_ON, maxT 200 perms, strict =
# vs controls AND vs 5,000 other target crops) name in-pool RANDOM DIRECTIONS and kNN clusters as readily as real atoms?
# Pool = the 34,561 crops whose A5 terms the evidence lens cached (4,973 gemma4 controls + the crops of 300 core atoms).
import os, sys, time, pickle, collections, resource
import numpy as np, pandas as pd
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import pole_terms as PT
SP = os.path.dirname(os.path.abspath(__file__))
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
G = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl"
rng = np.random.default_rng(3)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:5.0f}s] {m}", flush=True)
S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "atoms", "is_control", "seq_key", "region_row"])
tmap = pickle.load(open(os.path.join(SP, "a5terms_gemma4.pkl"), "rb"))
K = S[S.crop_id.isin(tmap)].reset_index(drop=True)
terms = [tmap[c] for c in K.crop_id]
cnt = collections.Counter(t for s in terms for t in s)
voc = sorted(t for t, c in cnt.items() if c >= 20); tid = {t: i for i, t in enumerate(voc)}
P = np.zeros((len(K), len(voc)), np.uint8)
for i, s in enumerate(terms):
    for t in s:
        j = tid.get(t)
        if j is not None: P[i, j] = 1
ctrl = np.flatnonzero(K.is_control.to_numpy()); tgt = np.flatnonzero(~K.is_control.to_numpy()); seq = K.seq_key.to_numpy()
log(f"pool {len(K):,} crops, {len(ctrl):,} controls, {len(tgt):,} targets, vocab {len(voc):,}")
FN = os.path.join(G, "region_axes/gather/fit8_aligned.npy"); NROW = 12800000; HDR = os.path.getsize(FN) - NROW * 2048
ref = np.load(os.path.join(G, "region_terms/channel_b_reference.npz")); mu = ref["mu_img"].astype(np.float32)
fd = os.open(FN, os.O_RDONLY); rr = K.region_row.to_numpy()[tgt].astype(np.int64)
X = np.stack([np.frombuffer(os.pread(fd, 2048, HDR + int(r) * 2048), np.float16) for r in rr]).astype(np.float32)
X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6); X -= mu; X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
log("tokens read")

def stat(on, off, n_perm=200):
    rows = np.concatenate([on, off]); na, nb = float(len(on)), float(len(off))
    Pr = P[rows].astype(np.float32); prior = np.maximum(Pr.mean(0), 1e-5); prior /= prior.sum(); tot = Pr.sum(0)
    ya = Pr[: len(on)].sum(0); z = PT.fw_z(ya, na, tot - ya, nb, prior, a0=na)
    O = np.zeros((n_perm, len(rows)), np.float32)
    for p in range(n_perm): O[p, rng.choice(len(rows), len(on), replace=False)] = 1.0
    yn = O @ Pr; zn = PT.fw_z(yn, na, tot[None] - yn, nb, prior[None], a0=na)
    null = np.abs(zn).max(1); pv = (1 + (null[None] >= np.abs(z)[:, None]).sum(1)) / (n_perm + 1)
    return z, (pv <= 0.05) & (z > 0)

def cap_top(order, k=100, cap=2):
    out, c = [], {}
    for i in order:
        s = seq[i]
        if c.get(s, 0) >= cap: continue
        c[s] = c.get(s, 0) + 1; out.append(i)
        if len(out) == k: break
    return np.array(out)

def evaluate(on):
    pool2 = np.setdiff1d(tgt, on); off2 = rng.choice(pool2, min(5000, len(pool2)), replace=False)
    z1, s1 = stat(on, ctrl); _, s2 = stat(on, off2); st = np.flatnonzero(s1 & s2); st = st[np.argsort(-z1[st])]
    pos = np.searchsorted(tgt, on); coh = float(np.linalg.norm(X[pos].mean(0)))
    return {"n_on": len(on), "n_val": int(s1.sum()), "n_strict": int(len(st)), "top": [voc[j] for j in st[:5]], "coh": coh}

recs = []
by = collections.defaultdict(list)
for i in tgt:
    for a in K.atoms.iat[i]: by[int(a)].append(i)
real = [a for a, v in by.items() if len(v) >= 60]
for a in rng.choice(real, 60, replace=False):
    r = evaluate(np.array(by[int(a)])); r.update(group="real_atom", unit=int(a)); recs.append(r)
log("real done")
D = rng.standard_normal((X.shape[1], 100)).astype(np.float32); D /= np.linalg.norm(D, axis=0, keepdims=True); proj = X @ D
for u in range(100):
    r = evaluate(cap_top(tgt[np.argsort(-proj[:, u])])); r.update(group="random_direction", unit=u); recs.append(r)
log("random directions done")
for u in range(60):
    q = X[rng.integers(len(tgt))]; sims = X @ q
    r = evaluate(cap_top(tgt[np.argsort(-sims)[:1000]])); r.update(group="knn_cluster", unit=u); recs.append(r)
log("knn done")
for u in range(30):
    r = evaluate(cap_top(rng.permutation(tgt))); r.update(group="random_crops", unit=u); recs.append(r)
df = pd.DataFrame(recs); df.to_parquet(os.path.join(SP, "judge3_null_check.parquet"), index=False)
print(df.groupby("group").agg(n=("unit", "size"), named_val=("n_val", lambda s: float((s > 0).mean())),
      named_strict=("n_strict", lambda s: float((s > 0).mean())), strict_median=("n_strict", "median"), coh=("coh", "median")).to_string())
for g in ["random_direction", "knn_cluster"]:
    print(g, df[(df.group == g) & (df.n_strict > 0)].top.head(8).tolist())
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
