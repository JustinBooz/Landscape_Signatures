#!/usr/bin/env python
"""build_axis_layers.py — atlas layer A: environment-axis scores per partition cell (frames of the 7B anchor projected
on the registered F3 / FD axes: (x - mu) @ A / sd), streamed over the whole corpus, aggregated on the adaptive place
partition (RESULTS §5b). No test is run here — this is the display layer; the extent / attribution badges come from
s38's `attribution.parquet` / `extent_summary.parquet` and are joined at figure time.
Outputs v2/atlas/layers/axis_cells_<frame>.parquet (cell_id, n, mean_k, sd_k for k < K) + meta json."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from scipy import sparse
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "graph_pipeline")); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
def log(m): print(f"[axis-layers {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", default="F3,FD"); ap.add_argument("--chunk", type=int, default=200_000); ap.add_argument("--variant", default="7b_v2")
    a = ap.parse_args()
    from interrogation import io as iio
    from partition import Partition
    P = Partition.load(); fc = np.asarray(P.frame_cell); cells = P.cells
    pos = pd.Series(np.arange(len(cells)), index=cells.cell_id).reindex(fc).to_numpy()
    ok = np.isfinite(pos); ci = np.where(ok, pos, 0).astype(np.int64)
    X = iio.embeddings_mmap(a.variant); N, D = X.shape
    assert N == len(fc), (N, len(fc))
    frames = a.frames.split(","); spec = {}
    for f in frames:
        d = os.path.join(iio.out_dir(a.variant), "env_axes", f)
        K = int(json.load(open(os.path.join(d, "names.json")))["K"])
        A = np.load(os.path.join(d, f"axes_{a.variant}.npy"))[:, :K].astype(np.float32)
        mu = np.load(os.path.join(d, f"mu_{a.variant}.npy")).astype(np.float32); sd = np.load(os.path.join(d, "score_sd_7b.npy"))[:K].astype(np.float32)
        spec[f] = dict(K=K, A=A, mu=mu, sd=sd, S=np.zeros((len(cells), K), np.float64), S2=np.zeros((len(cells), K), np.float64))
    n_cell = np.bincount(ci[ok], minlength=len(cells)).astype(np.int64)
    t0 = time.time()
    for c0 in range(0, N, a.chunk):
        c1 = min(c0 + a.chunk, N); m = ok[c0:c1]
        if not m.any():
            continue
        Xc = np.asarray(X[c0:c1], np.float32)[m]; idx = ci[c0:c1][m]
        M = sparse.csr_matrix((np.ones(len(idx), np.float32), (idx, np.arange(len(idx)))), shape=(len(cells), len(idx)))
        for f, sp in spec.items():
            Sc = ((Xc - sp["mu"]) @ sp["A"]) / sp["sd"]
            sp["S"] += M @ Sc; sp["S2"] += M @ (Sc * Sc)
        if (c0 // a.chunk) % 10 == 0:
            el = time.time() - t0; log(f"{c1:,}/{N:,} rows ({el:.0f}s, ETA {(N - c1) * el / max(c1, 1) / 60:.1f} min)")
    os.makedirs(os.path.join(HERE, "layers"), exist_ok=True)
    for f, sp in spec.items():
        n = np.maximum(n_cell, 1)[:, None]; mean = sp["S"] / n; var = np.maximum(sp["S2"] / n - mean ** 2, 0)
        df = pd.DataFrame({"cell_id": cells.cell_id.to_numpy(), "n": n_cell})
        for k in range(sp["K"]):
            df[f"mean_{k}"] = mean[:, k].astype(np.float32); df[f"sd_{k}"] = np.sqrt(var[:, k]).astype(np.float32)
        p = os.path.join(HERE, "layers", f"axis_cells_{f}.parquet"); df.to_parquet(p, index=False)
        json.dump(dict(frame=f, K=sp["K"], variant=a.variant, n_frames=int(ok.sum()), n_cells=int(len(cells)), partition_coords_sha1=P.meta["coords_sha1"], partition_code_sha1=P.meta["code_sha1"],
                       axes_dir=os.path.join("env_axes", f), built=time.strftime("%FT%T"), seconds=round(time.time() - t0, 1)), open(p.replace(".parquet", ".json"), "w"), indent=1)
        log(f"wrote {p}: {len(df):,} cells × {sp['K']} axes")

if __name__ == "__main__":
    main()
