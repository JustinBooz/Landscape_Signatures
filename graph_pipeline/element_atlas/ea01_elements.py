#!/usr/bin/env python
"""ea01 — the element table of the anchor backbone: one row per atom with
id, support (freq / n_firing / mean / max), nuisance badge (score stage),
cross-backbone match evidence per landed pair (pooled p / q / partner), the
registered tier (T1 needs the 7B<->V-JEPA2 pair; AIM never upgrades), and the
`powered` flag (element-side power prerequisite). Names: none.
Output <atlas>/elements.parquet. Skips if present (--force to rebuild)."""
from __future__ import annotations
import argparse
import json
import os

import numpy as np
import pandas as pd

from ea_common import atlas_dir, load_registration, log

STEP = "ea01"


def build(variant, reg):
    from interrogation import io as iio
    out = iio.out_dir(variant)
    idir = os.path.join(out, "interrogation")
    d = reg["dictionary"]
    stem = f"sae_{d['tag']}_m{d['dict_size']}_k{d['k']}"
    fs = pd.read_parquet(os.path.join(idir, f"{stem}_feature_stats.parquet"))
    n_sel = int(np.load(os.path.join(idir, reg["corpus_selector"])).sum())
    el = pd.DataFrame({"element": [f"{variant}:a{int(i)}" for i in fs.feature],
                       "atom": fs.feature.astype(np.int32),
                       "freq": fs.freq.astype(np.float32),
                       "n_firing": np.round(fs.freq.to_numpy() * n_sel).astype(np.int64),
                       "mean_act": fs.mean_act.astype(np.float32),
                       "max_act": fs.max_act.astype(np.float32),
                       "dead": fs.dead.astype(bool),
                       "nuisance_best_corr": fs.nuisance_best_corr.astype(np.float32),
                       "nuisance_best_cov": fs.nuisance_best_cov.astype(str),
                       "nuisance_suspect": fs.nuisance_suspect.astype(bool)})
    el["powered"] = el.n_firing >= int(reg["element_power"]["min_firing_frames"])
    el["sparse_element"] = ~el.powered
    # cross-backbone evidence per landed pair
    landed = {}
    for pv in reg["partner_variants"]:
        jp = os.path.join(idir, f"sae_crossmodel_match_{variant}_{pv}.json")
        ap_ = os.path.join(idir, f"sae_crossmodel_match_{variant}_{pv}_atoms_a.parquet")
        ev = os.path.join(idir, f"sae_crossmodel_match_{variant}_{pv}_evidence.npz")
        if not (os.path.exists(jp) and os.path.exists(ap_)):
            el[f"match_{pv}_landed"] = False
            continue
        A = pd.read_parquet(ap_).sort_values("atom")
        el[f"match_{pv}_landed"] = True
        el[f"match_{pv}_live"] = A.live.to_numpy(bool)
        el[f"match_{pv}_corr"] = A.obs_max_abs_corr.to_numpy(np.float32)
        el[f"match_{pv}_p"] = A.p_pooled.to_numpy(np.float64)
        el[f"match_{pv}_sig"] = A.sig_pooled_q01.to_numpy(bool)
        partner = np.full(len(el), -1, np.int64)
        if os.path.exists(ev):
            z = np.load(ev)
            for key in ("mutual_best", "lap_pairs"):
                if key in z.files and len(z[key]):
                    pr = z[key]
                    m = partner[pr[:, 0]] < 0
                    partner[pr[:, 0][m]] = pr[:, 1][m]
        el[f"match_{pv}_partner"] = partner
        landed[pv] = json.load(open(jp)).get("n_S")
    # tier (design_sae_crossmodel §6.7 / LEGC C): T1 = matched above null vs
    # V-JEPA2 (cross-family); T2 = live but no cross-family partner at power;
    # T3 = not live. AIM evidence is recorded and can never upgrade a tier.
    # NOTE: per-atom activation seed-stability flags are NOT persisted by the
    # match stage (only the pair json); tier here is the match conjunct only —
    # badge `seed_stability_unverified` until ea01b lands them.
    tier = np.full(len(el), "T3", dtype=object)
    live = ~el.dead.to_numpy()
    tier[live] = "T2"
    if "match_vjepa2_v2_sig" in el:
        tier[el.match_vjepa2_v2_sig.to_numpy(bool) & live] = "T1"
        el["tier_basis"] = "7b<->vjepa2 pooled q<=0.01"
    else:
        el["tier_basis"] = "PROVISIONAL (7b<->vjepa2 pair not landed)"
    el["tier"] = tier
    el["tier_rank"] = el.tier.map({"T1": 0, "T2": 1, "T3": 2}).astype(np.int8)
    el["seed_stability_unverified"] = True
    return el, landed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    reg = load_registration()
    variant = a.variant or reg["anchor_variant"]
    out = os.path.join(atlas_dir(variant), "elements.parquet")
    if os.path.exists(out) and not a.force:
        log(STEP, f"SKIP (exists) {out}"); return 0
    el, landed = build(variant, reg)
    el.to_parquet(out, index=False)
    log(STEP, f"{len(el):,} elements; powered {int(el.powered.sum()):,}; "
              f"nuisance_suspect {int(el.nuisance_suspect.sum()):,}; tiers "
              f"{el.tier.value_counts().to_dict()}; pairs landed {landed} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
