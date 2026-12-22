#!/usr/bin/env python
"""Run the certified cross-backbone SAE match on the CONVERGED scene dictionaries, without editing the module.

Defect found 2026-09-21 10:20 (audit F28): `interrogation.sae.run_match` resolves each partner's codes as
`sae_{iio.native_tag(v)}_m{M}_k{K}_codes.npz` and ignores `--tag` entirely, so it can only ever read the untagged
PRE-convergence fits. For 7B that file was reclaimed on 2026-09-16 (the match would refuse); for AIM, V-JEPA2 and
ViT-L the untagged files still exist, so the match would have run silently on the superseded dictionaries. The queue
built on 2026-09-19 (`_run_conv_queue_gpu.sh`) called it exactly that way.

This wrapper patches `iio.native_tag` to append the convergence suffix. Scope is verified: inside `run_match` that
function is used once, for the codes path, and `sae_match` / `sae_fitpath` never call it or the tag-dependent array
loaders (`knn_arrays`, the graph loader), so nothing else moves. It REFUSES unless both partners carry a COOLED
marker, so a partner still being fitted can never be matched early.

Usage: python sae_match_conv_run.py <variant_a>,<variant_b> [--n-perm 500]
"""
import os
import sys

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
from interrogation import io as iio            # noqa: E402
from interrogation import sae as S             # noqa: E402

pair = sys.argv[1]
extra = sys.argv[2:]
variants = [v.strip() for v in pair.split(",")]
_orig = iio.native_tag


def _conv(variant="7b"):
    return _orig(variant) + "conv"


for v in variants:
    stem = os.path.join(S._interro_dir(v), f"sae_{_conv(v)}_m32768_k64")
    if not os.path.exists(stem + "_COOLED"):
        raise SystemExit(f"[match-conv] REFUSE: {v} has no COOLED marker at {stem}_COOLED — not converged yet")
    if not os.path.exists(stem + "_codes.npz"):
        raise SystemExit(f"[match-conv] REFUSE: {v} converged codes absent: {stem}_codes.npz")
    print(f"[match-conv] {v} -> {os.path.basename(stem)}_codes.npz (cooled at e{open(stem + '_COOLED').read().strip()})", flush=True)

iio.native_tag = _conv
sys.argv = ["sae.py", "match", "--variants", pair, "--dict-size", "32768", "--k", "64"] + extra
sys.exit(S.main())
