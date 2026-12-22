#!/usr/bin/env python
"""Run the certified s42 DINO.txt atom pass against the CONVERGED scene dictionary, without editing the module.

Two defects found 2026-09-20 12:10, both of which stop the pass dead:
  1. `s42_dinotxt_atom_pass.CODES` is a hardcoded path to `sae_native4096_m32768_k64_codes.npz`, the PRE-convergence
     fit, which was deleted on 2026-09-16 when the superseded codes were reclaimed. The module therefore cannot run
     at all. Here `CODES` is pointed at the converged codes at import time, the same runtime-patch pattern already
     used for s39 (`s39_conv_run.py`).
  2. `pass_stats.npz` is cached with NO vocabulary identity, and the cached copy was built on 2026-09-06 against the
     11,571-term vocabulary while the current one has 13,460 terms. The pass crashed with a broadcast error of
     exactly those two shapes. This wrapper REFUSES when the cache does not match the live vocabulary, rather than
     silently recomputing, so the stale file is moved aside deliberately. (Audit F17 family: ordered-vocabulary
     derivatives must carry the sha; this cache does not, and that is recorded rather than patched here.)

Usage: python s42_conv_run.py battery|run [args…]
"""
import os
import sys

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
TAG = os.environ.get("SCENE_TAG", "native4096conv")

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
import s42_dinotxt_atom_pass as S42                           # noqa: E402

codes = os.path.join(REPO, "graph_pipeline", "outputs_v2_7b", "interrogation", f"sae_{TAG}_m32768_k64_codes.npz")
if not os.path.exists(codes):
    raise SystemExit(f"[s42-conv] REFUSE: converged scene codes absent: {codes}")
S42.CODES = codes

n_voc = len(pd.read_parquet(S42.VOCAB))
cache = os.path.join(S42.OUT, "pass_stats.npz")
if os.path.exists(cache):
    n_cached = int(np.load(cache)["m_t"].shape[0])
    if n_cached != n_voc:
        raise SystemExit(
            f"[s42-conv] REFUSE: {cache} was built for a {n_cached}-term vocabulary, the live one has {n_voc}. "
            f"Move it aside to force a rebuild; it carries no vocabulary sha of its own (F17 family).")

print(f"[s42-conv] codes -> {codes}", flush=True)
print(f"[s42-conv] vocabulary {n_voc:,} terms; pass_stats cache {'matches' if os.path.exists(cache) else 'absent (will be built)'}", flush=True)
sys.argv = ["s42_dinotxt_atom_pass.py"] + sys.argv[1:]
sys.exit(S42.main())
