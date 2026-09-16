#!/usr/bin/env python
"""build_spatial_layer.py — atlas layer S: the stage-1 spatial record (W4 pass 0: one Utonia read per viewpoint at the
densest 800 m window of each former 1-km cell, 1,224-d) aggregated on the adaptive partition: per partition cell the
mean read, the viewpoint count, and a 3-component PCA of the cell means for colouring. Reads every shard under
EXTERNAL_3/v2_spatial/records/level_W4 (38,687 files). Outputs v2/atlas/layers/spatial_cells_W4.parquet (cell_id, n,
pc1..pc3), spatial_cells_W4_mean.f16.npy (cells × 1224) and a json with the PCA explained variance + provenance."""
import glob, json, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
REC = "/media/jubooz/EXTERNAL_3/v2_spatial/records/level_W4"
def log(m): print(f"[spatial-layer {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def main():
    from partition import Partition
    from units import PartitionUnits
    t0 = time.time(); P = Partition.load(); U = PartitionUnits(P.cells); n_cells = len(P.cells)
    files = sorted(f for f in glob.glob(os.path.join(REC, "cell_*.parquet")) if not f.endswith(".reads.parquet")); log(f"{len(files):,} shards")
    fcols = [f"f{i}" for i in range(1224)]; S = np.zeros((n_cells, 1224), np.float64); N = np.zeros(n_cells, np.int64); rows = 0; shas = set()
    for k, f in enumerate(files):
        t = pq.read_table(f, columns=["scene_x", "scene_y", "code_sha1"] + fcols); d = t.to_pandas()
        shas.add(d.code_sha1.iat[0]); X = d[fcols].to_numpy(np.float32); ok = np.isfinite(X).all(1)
        ci = U.owner_of_points(np.c_[d.scene_x.to_numpy(np.float64), d.scene_y.to_numpy(np.float64)]); ok &= ci >= 0
        np.add.at(S, ci[ok], X[ok]); np.add.at(N, ci[ok], 1); rows += int(ok.sum())
        if (k + 1) % 2000 == 0:
            el = time.time() - t0; log(f"{k + 1:,}/{len(files):,} shards, {rows:,} viewpoints ({el / 60:.1f} min, ETA {(len(files) - k - 1) * el / (k + 1) / 60:.0f} min)")
    M = S / np.maximum(N, 1)[:, None]; good = N >= 5
    from sklearn.decomposition import PCA
    pca = PCA(3, random_state=0).fit(M[good]); Z = np.full((n_cells, 3), np.nan, np.float32); Z[good] = pca.transform(M[good])
    os.makedirs(os.path.join(HERE, "layers"), exist_ok=True)
    pd.DataFrame({"cell_id": P.cells.cell_id.to_numpy(), "n": N, "pc1": Z[:, 0], "pc2": Z[:, 1], "pc3": Z[:, 2]}).to_parquet(os.path.join(HERE, "layers", "spatial_cells_W4.parquet"), index=False)
    np.save(os.path.join(HERE, "layers", "spatial_cells_W4_mean.f16.npy"), M.astype(np.float16))
    json.dump(dict(level="W4", n_shards=len(files), n_viewpoints=int(rows), n_cells_with_reads=int(good.sum()), pca_explained=[float(v) for v in pca.explained_variance_ratio_], record_code_shas=sorted(shas),
                   partition_coords_sha1=P.meta["coords_sha1"], built=time.strftime("%FT%T"), seconds=round(time.time() - t0, 1)), open(os.path.join(HERE, "layers", "spatial_cells_W4.json"), "w"), indent=1)
    log(f"DONE: {rows:,} viewpoints → {int(good.sum()):,} cells with ≥ 5 reads; PCA explained {pca.explained_variance_ratio_.round(3).tolist()} ({(time.time() - t0) / 60:.1f} min)")

if __name__ == "__main__":
    main()
