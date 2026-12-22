#!/usr/bin/env python
"""Re-score ONE corrupt per-shard region-code archive, byte-for-byte by the certified path.

A CRC scan of all 2,028 per-shard archives of the converged region dictionary
(lattice8_vitl_m32768_k64_s0_conv) found exactly one bad member:
`native__corrected-flickrcore-000015.codes.npz::data.npy` (`zipfile.BadZipFile: Bad CRC-32`),
which stopped s37 region terms. This re-encodes that shard through `s36_region_sae.cmd_score`'s
own code path (same params, same `SAE.encode_csr`, same `save_codes`) and rewrites the archive
atomically. It does NOT touch score_progress.json or panel_acc.npz — the shard is already counted
there, and re-adding it would double-count it in the panel accumulators.

Usage: python _rescore_one_codes_shard.py <stem> [--device cpu|cuda]
"""
import argparse, os, sys, time
import numpy as np

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
os.environ.setdefault("S36_TAG", "conv")
import s36_region_sae as S36                                    # noqa: E402
import extract_vitl_patch_stream as X                           # noqa: E402

NAME = "lattice8_vitl_m32768_k64_s0_conv"
OD = os.path.join(REPO, "graph_pipeline", "outputs_v2_vitl", "region_sae", NAME)
SD = "/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/" + NAME


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stem"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=8192); a = ap.parse_args()
    import torch, pandas as pd
    st = a.stem; outp = os.path.join(SD, st + ".codes.npz")
    if not os.path.exists(outp):
        raise SystemExit(f"REFUSE: {outp} does not exist — this repairs an existing archive only")
    p = S36.load_params(os.path.join(OD, "params.pt"), a.device)
    man = pd.read_parquet(S36.MANIFEST, columns=["global_index", "embedding_file", "row_index_in_file"])
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
    g = man[man.stem == st].sort_values("row_index_in_file")
    vidx = X.load_index()
    if st not in vidx:
        raise SystemExit(f"REFUSE: {st} not in the patch-stream index")
    sh = torch.load(os.path.join(vidx[st], st + X.PATCH_SUFFIX), map_location="cpu", weights_only=False)
    q, sc = sh["q"].numpy(), sh["scale"].numpy(); n = len(q)
    assert len(g) == n and (g.row_index_in_file.values == np.arange(n)).all(), f"{st}: manifest rows != shard rows"
    t0 = time.time()
    T = X.dequantize_np(q, sc).reshape(n * 64, 1024)
    norms = np.linalg.norm(T, axis=1).astype(np.float16)
    A = SAE.encode_csr(p, (S36.l2(T[s0:s0 + a.batch]) for s0 in range(0, len(T), a.batch)), len(T), batch=a.batch)
    tmp = outp + ".tmp.npz"; S36.save_codes(tmp, A)
    B = S36.load_codes(tmp)                                     # full read-back: any bad CRC raises here, before the swap
    assert B.shape == (n * 64, p["_meta"]["dict_size"]) and B.nnz == A.tocsr().nnz, "read-back mismatch"
    os.replace(tmp, outp)
    np.save(os.path.join(SD, st + ".norms.npy"), norms)
    np.save(os.path.join(SD, st + ".global_index.npy"), g.global_index.values.astype(np.int64))
    C = S36.load_codes(outp)
    print(f"[rescore] {st}: {n:,} frames, {C.shape[0]:,} rows, nnz {C.nnz:,}, {(time.time()-t0)/60:.1f} min -> {outp}", flush=True)
    return 0


SAE = None
if __name__ == "__main__":
    from interrogation import sae as SAE                        # noqa: E402  (certified encoder)
    sys.exit(main())
