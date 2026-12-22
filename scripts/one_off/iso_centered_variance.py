#!/usr/bin/env python
"""iso_centered_variance — descriptive companion to the reconstruction summary (v2/isolated_signal_recomputation_prereg.md §Reported
quantities): the reconstruction energy removed by an arm is dominated by the shared offset (b_dec and the common atom mean), so this
reports the share of *centered* variation removed, arm by arm, over all observed frames:

    removed_centered(arm) = Σ_f ‖(x_rec,f − μ_rec) − (x_arm,f − μ_arm)‖² / Σ_f ‖x_rec,f − μ_rec‖²

plus the per-source split and the cosine between the centered vectors (median). Reads the three memmaps in chunks; CPU only;
writes outputs_v2_vitl_iso/reconstruction/centered_variance.json. Nothing here is a gate.
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path("/home/jubooz/landscape_signatures"); GP = REPO / "graph_pipeline"
N, D = 16576564, 1024
MM = {a: GP / f"outputs_v2_vitl_{a}/embeddings_normed.mmap" for a in ("iso", "rec", "lo")}
OUT = GP / "outputs_v2_vitl_iso/reconstruction/centered_variance.json"
CH = 250000


def main():
    t0 = time.time()
    mm = {a: np.memmap(MM[a], dtype=np.float16, mode="r", shape=(N, D)) for a in MM}
    src = pd.read_parquet(GP / "outputs_v2_7b/manifest.parquet", columns=["source"]).source.fillna("unknown").to_numpy().astype(str)
    sources = sorted(set(src)); sidx = {s: i for i, s in enumerate(sources)}; sid = np.array([sidx[s] for s in src], np.int16)
    # pass 1: means over observed rows
    sums = {a: np.zeros(D) for a in MM}; cnt = 0
    for s in range(0, N, CH):
        R = np.asarray(mm["rec"][s:s + CH], np.float32); obs = np.linalg.norm(R, axis=1) > 0; cnt += int(obs.sum())
        sums["rec"] += R[obs].sum(0, dtype=np.float64)
        for a in ("iso", "lo"):
            X = np.asarray(mm[a][s:s + CH], np.float32); sums[a] += X[obs].sum(0, dtype=np.float64)
    mu = {a: sums[a] / cnt for a in MM}
    # pass 2: centered energies, per source
    S = len(sources); tot = np.zeros(S); rem = {a: np.zeros(S) for a in ("iso", "lo")}; cos_acc = {a: [] for a in ("iso", "lo")}
    rng = np.random.default_rng(20260924)
    for s in range(0, N, CH):
        R = np.asarray(mm["rec"][s:s + CH], np.float32); obs = np.linalg.norm(R, axis=1) > 0
        Rc = R[obs] - mu["rec"].astype(np.float32); e = (Rc * Rc).sum(1); g = sid[s:s + CH][obs]
        tot += np.bincount(g, weights=e, minlength=S)
        for a in ("iso", "lo"):
            X = np.asarray(mm[a][s:s + CH], np.float32)[obs] - mu[a].astype(np.float32); dlt = Rc - X
            rem[a] += np.bincount(g, weights=(dlt * dlt).sum(1), minlength=S)
            pick = rng.choice(len(Rc), min(2000, len(Rc)), replace=False)
            cs = (Rc[pick] * X[pick]).sum(1) / np.maximum(np.linalg.norm(Rc[pick], axis=1) * np.linalg.norm(X[pick], axis=1), 1e-12)
            cos_acc[a].append(cs)
    out = {"observed_rows": cnt, "seconds": round(time.time() - t0, 1),
           "centered_share_removed": {a: float(rem[a].sum() / tot.sum()) for a in rem},
           "centered_share_removed_by_source": {a: {sources[i]: float(rem[a][i] / tot[i]) if tot[i] > 0 else None for i in range(S)} for a in rem},
           "centered_cosine_median": {a: float(np.median(np.concatenate(cos_acc[a]))) for a in rem},
           "centered_cosine_p10": {a: float(np.percentile(np.concatenate(cos_acc[a]), 10)) for a in rem},
           "shared_offset_energy_share_rec": float((mu["rec"] @ mu["rec"]) / ((mu["rec"] @ mu["rec"]) + tot.sum() / cnt)),
           "note": "share of centered variation removed by the arm; the shared offset (b_dec + common atom mean) carries most of the raw energy"}
    OUT.write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("centered_share_removed", "centered_cosine_median", "shared_offset_energy_share_rec", "seconds")}))


if __name__ == "__main__":
    main()
