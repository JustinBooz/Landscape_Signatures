#!/usr/bin/env python
"""Reports that wait for the COOLED region dictionary (review 2026-09-17, parked → queued 13:05). Polls for the three
COOLED markers of the region seeds, then runs, on the cooled parameters, two registered-but-never-reported measures:
  1. subspace-level seed reproducibility (`sae_match.subspace_seed_stability`, certified): principal cosines between the
     top-r decoder spans of the three seeds for r ∈ {8 … 4096}, ordered by usage; the largest r at the 0.8 bar;
  2. threshold sensitivity of the per-atom 'seed-stable' count: best-match decoder cosine per atom across the three
     seeds, counted at cos ≥ {0.6, 0.7, 0.8, 0.9} (the field's two-sided 0.7 rule beside our 0.8).
Output: outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/seed_reproducibility_reports.{json,md}. CPU only.
"""
import os, sys, json, time
import numpy as np
G = "/home/jubooz/landscape_signatures/graph_pipeline"; sys.path.insert(0, G)
B = os.path.join(G, "outputs_v2_vitl", "region_sae", "lattice8_vitl_m32768_k64")
DIRS = [f"{B}_s{s}_conv" for s in (0, 1, 2)]


def log(m):
    print(f"[cooled-reports {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    while not all(os.path.exists(os.path.join(d, "COOLED")) for d in DIRS):
        log("waiting for the three COOLED markers"); time.sleep(600)
    import torch
    from interrogation import sae_match as SM
    W, usage = [], []
    for d in DIRS:
        p = torch.load(os.path.join(d, "params.pt"), map_location="cpu", weights_only=False)
        Wd = p["W_dec"].float().numpy(); Wd /= np.maximum(np.linalg.norm(Wd, axis=1, keepdims=True), 1e-6); W.append(Wd)
    log(f"loaded {len(W)} cooled seeds, W_dec {W[0].shape}")
    r_grid = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    sub = SM.subspace_seed_stability(W, r_grid=r_grid, bar=0.8)
    # per-atom best-match cosine across seeds (seed 0 vs 1, 0 vs 2; min of the two), counted at several bars
    def best(Wa, Wb):
        out = np.empty(len(Wa), np.float32)
        for s0 in range(0, len(Wa), 2048):
            out[s0:s0 + 2048] = np.abs(Wa[s0:s0 + 2048] @ Wb.T).max(1)
        return out
    m = np.minimum(best(W[0], W[1]), best(W[0], W[2]))
    counts = {str(b): int((m >= b).sum()) for b in (0.6, 0.7, 0.8, 0.9)}
    res = {"subspace": sub if isinstance(sub, dict) else str(sub), "per_atom_best_cos_median": float(np.median(m)), "stable_at_bar": counts, "when": time.strftime("%F %H:%M")}
    json.dump(res, open(os.path.join(DIRS[0], "seed_reproducibility_reports.json"), "w"), indent=1, default=float)
    lines = [f"# Seed reproducibility of the cooled region dictionary ({res['when']})", "",
             f"- per-atom best-match decoder cosine (min over seed pairs): median {res['per_atom_best_cos_median']:.3f}",
             "- atoms stable across all three seeds at cos ≥ 0.6 / 0.7 / 0.8 / 0.9: " + " / ".join(f"{counts[k]:,}" for k in ("0.6", "0.7", "0.8", "0.9")),
             f"- subspace-level (principal cosines of top-r decoder spans, bar 0.8): {json.dumps(res['subspace'], default=float)[:2000]}"]
    open(os.path.join(DIRS[0], "seed_reproducibility_reports.md"), "w").write("\n".join(lines) + "\n")
    log("DONE"); print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
