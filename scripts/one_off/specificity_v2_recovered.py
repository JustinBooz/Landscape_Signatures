# RECOVERED 2026-09-21 from the repos-40 session transcript (Write at 2026-09-20T18:23:26Z); the original lived in
# that session's /tmp scratchpad, wiped by the 2026-09-21 11:17 reboot. Its output specificity_v2.json was NOT recoverable.
# Unmodified below this header. Read-only measurement; see v2/review_2026-09-21/handover_repos40.md.
#!/usr/bin/env python
"""Specificity re-rank, version 2: real atoms against PSEUDO-ATOMS built from real region tokens.

The question every channel-B bar has failed to ask: is a term SPECIFIC to this atom, rather than
merely stable for it? Run on 32,768 random directions, the withdrawn split-half instrument
validated 80.1 percent against the real dictionary's 50.8 percent, so stability is not evidence.

Design
  Statistic, applied identically to both populations:
    r[a,:] = profile[a,:] / ||profile[a,:]||            per-atom magnitude removed
    z[a,t] = (r[a,t] - mean over atoms of r[:,t]) / sd over atoms of r[:,t]
    s[a]   = max over terms of z[a,t]
  Bar = 95th percentile of s over the pseudo population. Real atoms above it are SPECIFIC.

  Why the row normalisation matters: an atom's regions are selected for co-activation, so their
  mean token has a larger norm than a random set's, which inflates every term equally. That
  magnitude is exactly what made the 2026-09-06 bar admit all 32,768 atoms. Normalising the row
  removes it and leaves the shape of the term profile, which is what a name is about.

  Pseudo-atoms: k real centred ViT-L region tokens drawn at random, each L2-normalised, averaged.
  k is drawn from the real atoms' own n_regions distribution, so the two populations are matched
  on evidence. mean of cosines equals cosine of the mean for unit text rows, so the pseudo profile
  is exactly Tc @ mean_token, the same quantity s37_region_terms stores for a real atom.

  This is a real-data control on the root filesystem. It is NOT the trained random-dictionary arm
  (its term profile is not on root and its codes are on the wedged mount), and it does not settle
  whether a name is CORRECT for a patch, only whether it is specific to the atom.
"""
import json, os, sys
import numpy as np

REPO = "/home/jubooz/landscape_signatures"
RT = os.path.join(REPO, "graph_pipeline/outputs_v2_vitl/region_terms")
PROF = os.path.join(RT, "atom_term_profile_channel_b.npy")
TEXT = os.path.join(RT, "text_patch_matrix.npy")
TOK = os.path.join(REPO, "graph_pipeline/outputs_v2_vitl/region_axes/gather/fit4_vitl.centered.npy")
VAL = os.path.join(RT, "atom_terms_channel_b_validation.parquet")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/specificity_v2.json"
POOL = 200_000          # region tokens held in RAM
BLK = 2048              # pseudo-atoms per block
SEED = 0

def spec_scores(P):
    """max-over-terms z of each row against the population, after row normalisation."""
    P = P.astype(np.float32, copy=False)
    n = np.linalg.norm(P, axis=1, keepdims=True)
    n[n == 0] = 1.0
    R = P / n
    mu = R.mean(axis=0, keepdims=True)
    sd = R.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Z = (R - mu) / sd
    return Z.max(axis=1), Z.argmax(axis=1)

def main():
    rng = np.random.default_rng(SEED)

    prof = np.load(PROF, mmap_mode="r")
    n_atoms, n_terms = prof.shape
    print(f"real profile {prof.shape}", flush=True)

    # real atoms' evidence sizes, to match the pseudo population
    ks = None
    try:
        import pandas as pd
        v = pd.read_parquet(VAL)
        for c in ("n_regions", "n_min", "n_half_min"):
            if c in v.columns:
                ks = v[c].to_numpy()
                print(f"matched k from {c}: median {np.median(ks):.0f}", flush=True)
                break
    except Exception as e:
        print(f"validation table unavailable: {e}", flush=True)
    if ks is None or len(ks) == 0:
        ks = np.full(n_atoms, 500)
    ks = np.clip(ks.astype(int), 20, 2000)

    T = np.asarray(np.load(TEXT, mmap_mode="r"), dtype=np.float32)          # 13,460 x 1024
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

    tok = np.load(TOK, mmap_mode="r")
    idx = np.sort(rng.choice(tok.shape[0], size=POOL, replace=False))
    X = np.asarray(tok[idx], dtype=np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    print(f"token pool {X.shape} loaded", flush=True)

    # pseudo profiles, in blocks
    pseudo = np.empty((n_atoms, n_terms), dtype=np.float16)
    for b0 in range(0, n_atoms, BLK):
        b1 = min(b0 + BLK, n_atoms)
        M = np.empty((b1 - b0, X.shape[1]), dtype=np.float32)
        for i in range(b0, b1):
            sel = rng.integers(0, POOL, size=int(ks[i] if i < len(ks) else 500))
            M[i - b0] = X[sel].mean(axis=0)
        pseudo[b0:b1] = (M @ T.T).astype(np.float16)
        if (b0 // BLK) % 4 == 0:
            print(f"  pseudo {b1}/{n_atoms}", flush=True)

    s_real, t_real = spec_scores(np.asarray(prof))
    s_ps, _ = spec_scores(pseudo)
    bar = float(np.percentile(s_ps, 95))
    passed = s_real > bar

    shells = [(0, 4096), (4096, 8192), (8192, 16384), (16384, n_atoms)]
    by_shell = [{
        "shell": f"{lo}-{hi-1}", "n": int(hi - lo),
        "real_pass_rate": float(passed[lo:hi].mean()),
        "real_median_s": float(np.median(s_real[lo:hi])),
        "pseudo_median_s": float(np.median(s_ps[lo:hi])),
    } for lo, hi in shells]

    by_ev = []
    if ks is not None and len(ks) == n_atoms:
        for lo, hi in [(0, 100), (100, 200), (200, 400), (400, 800), (800, 2001)]:
            m = (ks >= lo) & (ks < hi)
            if m.sum() == 0:
                continue
            by_ev.append({
                "band": f"{lo}-{hi-1}", "n": int(m.sum()),
                "real_pass_rate": float(passed[m].mean()),
                "real_median_s": float(np.median(s_real[m])),
                "pseudo_median_s": float(np.median(s_ps[m])),
            })

    res = {
        "what": "per-term z against the population, row-normalised, max over terms",
        "control": "pseudo-atoms = means of k real centred ViT-L region tokens, k matched to real n_regions",
        "not_this": "NOT the trained random-dictionary arm; that profile is not on the root filesystem",
        "n_atoms": int(n_atoms), "n_terms": int(n_terms), "pool": POOL,
        "bar_95pct_pseudo": bar,
        "n_pass": int(passed.sum()), "pass_rate": float(passed.mean()),
        "real_median_s": float(np.median(s_real)), "pseudo_median_s": float(np.median(s_ps)),
        "real_p99_s": float(np.percentile(s_real, 99)), "pseudo_p99_s": float(np.percentile(s_ps, 99)),
        "by_shell": by_shell, "by_evidence": by_ev,
    }
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)

if __name__ == "__main__":
    main()
