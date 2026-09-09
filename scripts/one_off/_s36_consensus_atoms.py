"""Consensus-atom set (user ruling 2026-09-07 ~01:00, DECISIONS §5): seed matching by IMAGE CO-FIRING on the 200k
fit frames — mutual-best partners across the three seeds of the primary region SAE (frame-max activations,
Pearson correlation over frames, GPU-chunked), independent of decoder cosine. Writes `consensus_mutual_best`
(+ partner ids and correlations) into the primary atoms.parquet and a summary json. Run AFTER the link stage.
Usage: S36_TAG=e20 python scripts/one_off/_s36_consensus_atoms.py"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.abspath("graph_pipeline")); os.chdir("graph_pipeline")   # absolute: the relative entry broke after the chdir
import torch
import pandas as pd
from scipy import sparse
import s36_region_sae as S
tag = os.environ.get("S36_TAG", "")
cfgs = [S.cfg_name(8, "vitl", *S.PRIMARY, sd) for sd in S.SEEDS]
fr, _ = S.frames(); F = len(fr)
dev = "cuda" if torch.cuda.is_available() else "cpu"
BLK = int(os.environ.get("S36_CONS_BLK", "1024"))     # 200k x 4096 fp32 blocks (3 GB) OOMed beside the screener
torch.backends.cuda.matmul.allow_tf32 = True          # diagnostic ranking statistic, not an exact count
def frame_max_c(cfg):
    """(F, M) CSC of per-frame max activation + per-column mean / sd (for standardised correlations)."""
    c = sparse.load_npz(os.path.join(S.OUT, cfg, "fit_codes.npz")).tocsr()
    fm = S.frame_max(c, F, 64).tocsc().astype(np.float32)
    mu = np.asarray(fm.sum(0)).ravel() / F
    sq = np.asarray(fm.multiply(fm).sum(0)).ravel() / F
    sd = np.sqrt(np.maximum(sq - mu * mu, 1e-12))
    return fm, mu.astype(np.float32), sd.astype(np.float32)
def block(fm, mu, sd, j):
    """Standardised dense column block j on the device: (F, b)."""
    D = torch.from_numpy(fm[:, j:j + BLK].toarray()).to(dev)
    return (D - torch.from_numpy(mu[j:j + BLK]).to(dev)) / torch.from_numpy(sd[j:j + BLK]).to(dev)
def best_pair(A, B):
    """Best co-firing partner (Pearson r over frames) in both directions, block-wise; returns
    (best_b_for_a, r_a, best_a_for_b, r_b)."""
    (fa, ma, sa), (fb, mb, sb) = A, B
    M = fa.shape[1]
    ba = torch.full((M,), -1, dtype=torch.int64, device=dev); ra = torch.full((M,), -2.0, device=dev)
    bb = torch.full((M,), -1, dtype=torch.int64, device=dev); rb = torch.full((M,), -2.0, device=dev)
    for i in range(0, M, BLK):
        Ai = block(fa, ma, sa, i)
        for j in range(0, M, BLK):
            for attempt in range(3):                              # co-tenant VRAM: retry, then give the card a moment
                try:
                    Bj = block(fb, mb, sb, j)
                    C = (Ai.T @ Bj) / F                           # (bi, bj) Pearson r
                    break
                except torch.OutOfMemoryError:
                    Bj = C = None; torch.cuda.empty_cache(); time.sleep(20)
            else:
                raise RuntimeError("consensus: GPU out of memory three times on one block pair")
            v, k = C.max(1); upd = v > ra[i:i + BLK]; ra[i:i + BLK] = torch.where(upd, v, ra[i:i + BLK]); ba[i:i + BLK] = torch.where(upd, k + j, ba[i:i + BLK])
            v, k = C.max(0); upd = v > rb[j:j + BLK]; rb[j:j + BLK] = torch.where(upd, v, rb[j:j + BLK]); bb[j:j + BLK] = torch.where(upd, k + i, bb[j:j + BLK])
            del Bj, C
        del Ai; torch.cuda.empty_cache()
    return ba.cpu().numpy(), ra.cpu().numpy(), bb.cpu().numpy(), rb.cpu().numpy()
t0 = time.time(); X = {sd: frame_max_c(c) for sd, c in zip(S.SEEDS, cfgs)}
M = X[0][0].shape[1]; out = {"tag": tag, "n_frames": F, "n_atoms": M}
partner, pcorr, mutual = {}, {}, {}
for a, b in [(0, 1), (0, 2), (1, 2)]:
    ma, ca, mb, cb = best_pair(X[a], X[b])
    mu = mb[ma] == np.arange(M); partner[(a, b)] = ma; pcorr[(a, b)] = ca; mutual[(a, b)] = mu
    print(f"pair {a}-{b}: mutual-best {int(mu.sum())}, {(time.time() - t0) / 60:.1f} min", flush=True)
    out[f"seed_{a}_{b}"] = {"n_mutual_best": int(mu.sum()), "corr_of_mutual_quantiles": np.quantile(ca[mu], [.1, .5, .9]).round(3).tolist() if mu.any() else None,
                            "n_mutual_corr_ge_0.5": int((mu & (ca >= 0.5)).sum()), "n_mutual_corr_ge_0.8": int((mu & (ca >= 0.8)).sum())}
cons = mutual[(0, 1)] & mutual[(0, 2)]
# transitivity: seed-1 partner of a seed-0 atom must be mutual-best with its seed-2 partner
trans = cons & (partner[(1, 2)][partner[(0, 1)]] == partner[(0, 2)]) & mutual[(1, 2)][partner[(0, 1)]]
out["n_consensus_mutual_best_from_seed0"] = int(cons.sum()); out["n_consensus_transitive"] = int(trans.sum())
out["seconds"] = time.time() - t0
od = os.path.join(S.OUT, cfgs[0]); ap = os.path.join(od, "atoms.parquet")
df = pd.read_parquet(ap)
df["consensus_mutual_best"] = cons; df["consensus_transitive"] = trans
df["cofire_partner_s1"] = partner[(0, 1)]; df["cofire_corr_s1"] = pcorr[(0, 1)]
df["cofire_partner_s2"] = partner[(0, 2)]; df["cofire_corr_s2"] = pcorr[(0, 2)]
df.to_parquet(ap, index=False)
json.dump(out, open(os.path.join(od, "consensus_atoms.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
