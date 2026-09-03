#!/usr/bin/env python
"""s27_kstar_terminal — run the CERTIFIED zones acceptance walk to its natural
termination (k_max=512) for the appearance and joint variants, all backbones.
Purpose (user, 2026-08-13): captions aggregate to coarser zones for free but can
never be split finer, so the campaign must stratify at the finest CERTIFIED
granularity — the K where added zones stop beating the measured-noise null.
Same instrument, same marker; k_max is a parameter of the certified pick_k."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s27_segment as S
from s27_k_sweep_report import features_for

B = os.path.dirname(os.path.abspath(__file__))
BK = [("7b","outputs_v2_7b","native4096"),("aim","outputs_v2_aim","native4096"),
      ("vjepa2","outputs_v2_vjepa2","native1664")]
out = {}
for v, od, tag in BK:
    F, feats = features_for(od, tag)
    # features_for returns feats dict {var: X}; rebuild noise from s27 logic
    import importlib
    pos = {(int(a),int(b)):i for i,(a,b) in enumerate(zip(F.gx,F.gy))}
    nbr = S._neighbors(pos)
    # reuse the exact noise construction from the distinguished-K battery
    from s27_distinguished_k import features_for as ff2
    F2, feats2 = ff2(od, tag)
    rng = np.random.default_rng(S.SEED)
    for var in ("z_grad","z_joint"):
        X, nz = feats2[var]
        K, scores, tree = S.pick_k(X, nz, nbr, rng, k_max=512)
        out.setdefault(v, {})[var] = int(K)
        print(f"[kterm] {v} {var}: TERMINAL K* = {K}", flush=True)
json.dump(out, open(f"{B}/outputs_v2_7b/variety_field/native4096/kstar_terminal.json","w"), indent=2)
print("[kterm] wrote kstar_terminal.json", flush=True)
