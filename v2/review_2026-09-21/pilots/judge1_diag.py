# judge-1 read-only diagnostic: why crude extraction names far fewer atoms than A5 on the same crops
import json, os, re, sys, collections
from array import array
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "is_control", "atoms"])
cid = {c: i for i, c in enumerate(S.crop_id)}
tok_re = re.compile(r"[a-z]+(?:-[a-z]+)*")
term_id = {}; R = array("i"); C = array("i"); has = np.zeros(len(S), bool); nterms=[]
with open(os.path.join(STORE, "captions", "arm-empty_gemma4.jsonl")) as fh:
    for line in fh:
        if not line.startswith('{"type": "caption"'): continue
        d = json.loads(line); i = cid.get(d["image_uid"])
        if i is None or has[i]: continue
        has[i] = True
        w = tok_re.findall(d["text"].lower())
        keep = [x for x in w if x not in STOP and len(x) > 2]
        terms = set(keep) | {a + " " + b for a, b in zip(w, w[1:]) if a not in STOP and b not in STOP and len(a) > 2 and len(b) > 2}
        nterms.append(len(terms))
        for t in terms:
            j = term_id.get(t)
            if j is None: j = term_id[t] = len(term_id)
            R.append(i); C.append(j)
P = sparse.csr_matrix((np.ones(len(R), np.float32), (np.frombuffer(R, np.int32), np.frombuffer(C, np.int32))), shape=(len(S), len(term_id)))
dfreq = np.asarray((P > 0).sum(0)).ravel(); kt = np.flatnonzero(dfreq >= 20)
inv = {j: t for t, j in term_id.items()}; voc = [inv[j] for j in kt]
P = P[:, kt].tocsr(); vid={t:i for i,t in enumerate(voc)}
print("median terms/crop", np.median(nterms), "vocab", len(voc))
ctrl = np.flatnonzero(S.is_control.to_numpy() & has)
def fw_z(y_a, n_a, y_b, n_b, prior_p, a0):
    a_w = a0 * prior_p
    la = np.log((y_a + a_w) / (n_a + a0 - y_a - a_w)); lb = np.log((y_b + a_w) / (n_b + a0 - y_b - a_w))
    return (la - lb) / np.sqrt(1.0 / (y_a + a_w) + 1.0 / (y_b + a_w))
rng=np.random.default_rng(0)
for a, words in ((45, ["cobblestone","stone","town"]), (2187, ["corn","stalks","field"]), (3810,["silhouette","sunset","horizon"])):
    on = np.flatnonzero(S.atoms.map(lambda l: a in set(int(x) for x in l)).to_numpy() & has)
    rows = np.concatenate([on, ctrl]); Pr = P[rows]; na, nb = float(len(on)), float(len(ctrl))
    tot = np.asarray(Pr.sum(0)).ravel(); prior = np.maximum(tot / len(rows), 1e-5); prior /= prior.sum()
    ya = np.asarray(Pr[: len(on)].sum(0)).ravel(); z = fw_z(ya, na, tot - ya, nb, prior, na)
    O = np.zeros((len(rows), 100), np.float32)
    for p in range(100): O[rng.choice(len(rows), len(on), replace=False), p] = 1.0
    yn = np.asarray(Pr.T @ O).T; zn = fw_z(yn, na, tot[None] - yn, nb, prior[None], na)
    null = np.abs(zn).max(1); arg = np.abs(zn).argmax(1)
    top = collections.Counter(voc[j] for j in arg).most_common(5)
    print(f"atom {a}: n_on {len(on)} bar95 {np.quantile(null,0.95):.2f} null-max terms {top}")
    for wd in words:
        j = vid.get(wd)
        if j is not None: print(f"   {wd}: yA {ya[j]:.0f} yB {tot[j]-ya[j]:.0f} z {z[j]:.2f} prior_aw {na*prior[j]:.4f}")
    o = np.argsort(-z)[:5]; print("   top z:", [(voc[j], round(float(z[j]),2)) for j in o])
