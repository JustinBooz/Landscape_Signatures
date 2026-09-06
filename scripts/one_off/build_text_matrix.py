#!/usr/bin/env python
"""build_text_matrix — embed a measured vocabulary with the certified bridge's
text tower (dinotxt_bridge.embed_texts: 80 Meta templates, encode -> normalize
-> template mean -> normalize) into text_full_matrix.npy (2048-d) and
text_patch_matrix.npy (1024-d), WITH a vocabulary fingerprint in the metas.

Why (audit F17, 2026-09-06): region_terms/vocabulary.parquet was rebuilt in a
different row order while the matrices were kept — rows ≥ ~1,500 pointed at
other terms. A matrix without the vocabulary sha it was built for is not
consumable; readers must refuse on a mismatch.

Usage: build_text_matrix.py --vocab <vocabulary.parquet> --out <dir> [--chunk 64]
GPU (text tower only, ~5 GB at chunk 64; shares a card safely).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(R, "graph_pipeline"))


def vocab_sha1(terms):
    # recipe shared with s37 (patch session, 2026-09-06): sha1 of "\n".join(terms), utf-8, no trailing newline
    return hashlib.sha1("\n".join(str(t) for t in terms).encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--block", type=int, default=250)
    a = ap.parse_args()
    import torch
    import dinotxt_bridge as DB
    voc = pd.read_parquet(a.vocab)
    assert (voc.term_id.to_numpy() == np.arange(len(voc))).all(), "vocabulary term_id must be 0..V-1 in row order"
    terms = voc.term.astype(str).tolist()
    vs = vocab_sha1(terms)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    model, tok, prov = DB._model()
    full, patch = [], []
    for i in range(0, len(terms), a.block):
        Tf, Tp = DB.embed_texts(model, tok, terms[i:i + a.block], DB.meta_templates(), chunk=a.chunk)
        full.append(np.asarray(Tf, np.float32)); patch.append(np.asarray(Tp, np.float32))
        torch.cuda.empty_cache()
        if (i // a.block) % 10 == 0:
            print(f"[text-matrix] {min(i + a.block, len(terms)):,}/{len(terms):,} ({time.time() - t0:.0f}s)", flush=True)
    F = np.concatenate(full); P = np.concatenate(patch)
    assert F.shape == (len(terms), 2048) and P.shape == (len(terms), 1024), (F.shape, P.shape)
    meta = {"n_terms": len(terms), "vocab_path": os.path.relpath(a.vocab, R), "vocab_sha1": vs,
            "vocab_mtime_ns": os.stat(a.vocab).st_mtime_ns, "provenance": prov, "templates": "meta_templates (80)",
            "chunk": a.chunk, "block": a.block, "seconds": round(time.time() - t0, 1),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "builder": "scripts/one_off/build_text_matrix.py"}
    np.save(os.path.join(a.out, "text_full_matrix.npy"), F.astype(np.float16))
    np.save(os.path.join(a.out, "text_patch_matrix.npy"), P.astype(np.float16))
    for nm, d in (("text_full_matrix_meta.json", {"dim": 2048, "space": "DINO.txt global/full (concat cls-proj + patch-proj), L2-normed"}),
                  ("text_patch_matrix_meta.json", {"dim": 1024, "space": "DINO.txt patch half-space, L2-normed"})):
        with open(os.path.join(a.out, nm), "w") as f:
            json.dump({**meta, **d}, f, indent=1)
    print(f"[text-matrix] DONE {len(terms):,} terms -> {a.out} (vocab sha {vs[:12]}; {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
