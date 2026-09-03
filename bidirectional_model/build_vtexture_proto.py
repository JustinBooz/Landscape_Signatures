#!/usr/bin/env python3
"""F-0.1 builder (ARCH_TEXTURE_FUSION_PLAN.md): project v_texture onto the L3
teacher prototypes — the compositional reading of the texture crops.

Inputs (read-only):
  outputs/flora_vflora/v_flora.npy        (99,677 x 4096 f16, L2-normed crops)
  outputs/flora/teacher/prototypes.npy    (3,056 x 4096 f16) + prototypes_index.parquet

Outputs (row-aligned with outputs/flora_vflora/v_flora_gi.npy):
  outputs/flora_vflora/v_flora_proto.npy        (N x 3056 f16, cosine sims to every prototype)
  outputs/flora_vflora/v_flora_proto_genus.npy  (N x n_genera f16, per-genus MAX similarity)
"""
import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
VF = f"{GP}/outputs/flora_vflora/v_flora.npy"
PROTO = f"{GP}/outputs/flora/teacher/prototypes.npy"
PIDX = f"{GP}/outputs/flora/teacher/prototypes_index.parquet"
OUT_S = f"{GP}/outputs/flora_vflora/v_flora_proto.npy"
OUT_G = f"{GP}/outputs/flora_vflora/v_flora_proto_genus.npy"
CHUNK = 8192


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def main() -> None:
    P = _l2(np.load(PROTO).astype(np.float32))            # (T, 4096)
    idx = pd.read_parquet(PIDX)
    assert len(idx) == P.shape[0], (len(idx), P.shape)
    # Genus per prototype column: species rows -> first word of the binomial;
    # genus / genus_sparse rows -> the taxon IS the genus.
    genus = idx["taxon"].astype(str).str.split().str[0].to_numpy()
    genera, gcol = np.unique(genus, return_inverse=True)

    V = np.load(VF, mmap_mode="r")                        # (N, 4096) f16
    N, T, G = V.shape[0], P.shape[0], len(genera)
    S = np.empty((N, T), dtype=np.float16)
    Sg = np.empty((N, G), dtype=np.float16)
    for s in range(0, N, CHUNK):
        e = min(s + CHUNK, N)
        v = _l2(np.asarray(V[s:e], dtype=np.float32))
        sim = v @ P.T                                     # (c, T) cosine
        S[s:e] = sim.astype(np.float16)
        # per-genus MAX over that genus's prototype columns
        gmax = np.full((e - s, G), -1.0, dtype=np.float32)
        np.maximum.at(gmax.transpose(), gcol, sim.transpose())
        Sg[s:e] = gmax.astype(np.float16)
        if s % (CHUNK * 4) == 0:
            print(f"[proto] {e:,}/{N:,}", flush=True)
    np.save(OUT_S, S)
    np.save(OUT_G, Sg)
    print(f"[proto] wrote {OUT_S} {S.shape} and {OUT_G} {Sg.shape} "
          f"({G} genera from {T} prototypes)", flush=True)


if __name__ == "__main__":
    main()
