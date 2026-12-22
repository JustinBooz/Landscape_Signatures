# READ-ONLY (2026-09-21, statistic spec for s37c): capture association of crude caption terms over the CONTROL crops only
# (no atom crop read). Effect size = phi^2 = chi^2/n of the term-presence x capture-source table (= eta^2 of a binary
# presence on the source factor); FWER by permuting source labels over control crops (maxT over terms, 200 draws).
# Fixed a-priori floor 0.10 (the project's registered nuisance constant, RESULTS.md:106/116), NOT tuned here.
# Known-answer terms: the capture-apparatus words RESULTS.md:117 named on 2026-09-03 from a different instrument.
import json, re, sys, collections, os
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
STORE = "/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/region_crops"
FAM = sys.argv[1] if len(sys.argv) > 1 else "gemma4"
OUT = os.path.dirname(os.path.abspath(__file__))
S = pd.read_parquet(f"{STORE}/sample.parquet", columns=["image_uid", "is_control", "source"])
C = S[S.is_control].drop_duplicates("image_uid").set_index("image_uid")
tok = re.compile(r"[a-z]+(?:-[a-z]+)*")
seen = {}
with open(f"{STORE}/captions/arm-empty_{FAM}.jsonl") as fh:
    for line in fh:
        if not line.startswith('{"type": "caption"'):
            continue
        k = line.find('"image_uid": "'); u = line[k + 14: line.find('"', k + 14)]
        if u not in C.index or u in seen:
            continue
        w = tok.findall(json.loads(line)["text"].lower())
        seen[u] = {x for x in w if x not in STOP and len(x) > 2} | {a + " " + b for a, b in zip(w, w[1:]) if a not in STOP and b not in STOP and len(a) > 2 and len(b) > 2}
uids = list(seen); cnt = collections.Counter(t for s in seen.values() for t in s)
voc = sorted(t for t, c in cnt.items() if c >= 20); tid = {t: i for i, t in enumerate(voc)}
R, Cc = [], []
for i, u in enumerate(uids):
    for t in seen[u]:
        j = tid.get(t)
        if j is not None:
            R.append(i); Cc.append(j)
X = sparse.csr_matrix((np.ones(len(R), np.float32), (R, Cc)), shape=(len(uids), len(voc)))
src = pd.Categorical(C.loc[uids, "source"]); G = np.eye(len(src.categories), dtype=np.float32)[src.codes]      # (n, S) one-hot
n = X.shape[0]; b = np.asarray(X.sum(0)).ravel() / n; ns = G.sum(0)
def phi2(Gm):
    ys = np.asarray((X.T @ Gm)).T                         # (S, V) presence counts per source
    exp = ns[:, None] * b[None, :]
    between = ((ys - exp) ** 2 / np.maximum(ns[:, None], 1)).sum(0)
    return between / (n * b * (1 - b))
obs = phi2(G)
rng = np.random.default_rng(20260921); mx = np.array([phi2(G[rng.permutation(n)]).max() for _ in range(200)])
p = (1 + (mx[None, :] >= obs[:, None]).sum(1)) / 201
flag = (obs >= 0.10) & (p <= 0.05)
known = ["dashboard", "windshield", "wiper", "blur", "motion blur", "google", "google street", "watermark", "blurry", "image"]
res = {"family": FAM, "n_control": n, "n_terms_ge20": len(voc), "perm_bar95_phi2": float(np.quantile(mx, 0.95)),
       "n_sig_fwer": int((p <= 0.05).sum()), "n_flag_phi2_ge_0.10_and_sig": int(flag.sum()),
       "known_answer_terms": {t: ({"phi2": round(float(obs[tid[t]]), 4), "p_fwer": round(float(p[tid[t]]), 4), "ctrl_rate": round(float(b[tid[t]]), 4),
                                   "rate_by_source": {s_: round(float(X[src.codes == k_][:, tid[t]].mean()), 4) for k_, s_ in enumerate(src.categories)}}
                                  if t in tid else "absent (< 20 control crops)") for t in known},
       "phi2_quantiles_50_90_99": np.quantile(obs, [.5, .9, .99]).round(4).tolist()}
top = np.argsort(-obs)[:25]
res["top25_by_phi2"] = [(voc[j], round(float(obs[j]), 3), round(float(p[j]), 3), round(float(b[j]), 3)) for j in top]
json.dump(res, open(os.path.join(OUT, f"s37c_stat_ctrl_capture_{FAM}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
