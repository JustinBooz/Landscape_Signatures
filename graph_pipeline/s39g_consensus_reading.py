#!/usr/bin/env python
"""s39g — the regional test read on the CONSENSUS atom set beside the all-atom reading (user ruling
2026-09-06 §5, relayed 2026-09-09: "read the regional test on that set as well").

The consensus sets come from the patch lane's region-SAE atom table (`atoms.parquet` of the scored config):
  seed_stable            — the certified permutation matcher's set (conservative; 717 atoms, a strict subset)
  consensus_mutual_best  — mutual-best co-firing partners across all three seeds (broader; 1,586)
  consensus_transitive   — those also transitively consistent (1,184)
Nothing is re-tested: the statistic, null and effect are the registered ones from `s39_regional_atoms.py`.
What changes is the FAMILY — BH is recomputed over the pairs of the subset's atoms only (stated per table),
which is the honest reading of "the test on this set": the all-atom q is conservative for a subset, the
subset q is what the subset's own family gives. Both are published side by side, plus the presence-rule
classification recomputed on each subset (same rule, same thresholds) and a comparison table.

Outputs (in the arm's directory): `consensus/membership_<set>.parquet`, `consensus/atom_layer_class_<set>.parquet`,
`consensus/consensus_comparison.{parquet,md}`, `consensus/consensus_meta.json`.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
from element_atlas.ea_common import bh_q, log  # noqa: E402
from s39_regional_atoms import PRESENT_FRAC, RULE_GLOBAL, RULE_SPECIFIC  # noqa: E402

STEP = "s39g"
SETS = ("all", "consensus_mutual_best", "consensus_transitive", "seed_stable")


def classify(mem, q_col="q"):
    """The registered presence rule on a membership table (same thresholds as s39 classify)."""
    pw = mem[mem.class_powered]
    g = pw.groupby(["atom", "layer"])
    per = g.agg(n_classes=("class_label", "size"), n_present=("present", "sum"),
                max_indval=("indval_g", "max"), max_z=("z", "max"), max_lift=("log2_lift", "max")).reset_index()
    sig = pw[q_col].notna() & (pw[q_col] <= 0.01) & (pw.log2_lift.abs() >= 0.5)
    pos = pw[sig & (pw.log2_lift >= 0.5)]
    npos = pos.groupby(["atom", "layer"]).size().rename("n_member_pos").reset_index()
    per = per.merge(npos, on=["atom", "layer"], how="left")
    per["n_member_pos"] = per.n_member_pos.fillna(0).astype(int)
    top = pw.loc[pw.groupby(["atom", "layer"]).indval_g.idxmax(), ["atom", "layer", "class_label"]].rename(
        columns={"class_label": "top_class_by_indval"})
    per = per.merge(top, on=["atom", "layer"], how="left")
    per["frac_present"] = per.n_present / per.n_classes
    per["geo_class"] = np.where(per.n_member_pos == 0, "unstructured",
                                np.where(per.frac_present < RULE_SPECIFIC, "zone-specific",
                                         np.where(per.frac_present >= RULE_GLOBAL, "global-enriched", "shared-enriched")))
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_HERE, "outputs_v2_vitl", "regional_atoms"))
    ap.add_argument("--atoms", default=None, help="region-SAE atoms.parquet (default: read the badges from elements.parquet)")
    a = ap.parse_args()
    t0 = time.time()
    mem = pd.read_parquet(os.path.join(a.out, "membership.parquet"))
    el = pd.read_parquet(os.path.join(a.out, "elements.parquet"))
    if a.atoms and os.path.exists(a.atoms):
        ra = pd.read_parquet(a.atoms).set_index("atom")
        for c in ("seed_stable", "consensus_mutual_best", "consensus_transitive"):
            if c in ra.columns:
                el[c] = ra[c].reindex(el.atom.to_numpy()).to_numpy()
    have = [c for c in ("seed_stable", "consensus_mutual_best", "consensus_transitive") if c in el.columns]
    if not have:
        raise SystemExit("[s39g] REFUSED: no consensus/stability columns in elements.parquet — pass --atoms <atoms.parquet>")
    cdir = os.path.join(a.out, "consensus"); os.makedirs(cdir, exist_ok=True)
    rows = []
    for name in SETS:
        if name == "all":
            atoms = set(el.atom.to_numpy().tolist())
        elif name in have:
            atoms = set(el.atom[pd.Series(el[name]).fillna(False).astype(bool)].to_numpy().tolist())
        else:
            continue
        sub = mem[mem.atom.isin(atoms)].copy()
        if name == "all":
            sub["q_family"] = sub["q"]
        else:                                        # BH recomputed over this subset's own family
            sub["q_family"] = bh_q(sub["p"].to_numpy())
        per = classify(sub, q_col="q_family")
        sub.to_parquet(os.path.join(cdir, f"membership_{name}.parquet"), index=False)
        per.to_parquet(os.path.join(cdir, f"atom_layer_class_{name}.parquet"), index=False)
        sig = sub.q_family.notna() & (sub.q_family <= 0.01) & (sub.log2_lift.abs() >= 0.5)
        for layer, gl in per.groupby("layer"):
            vc = gl.geo_class.value_counts()
            rows.append({"set": name, "n_atoms": len(atoms), "layer": layer,
                         "n_pairs_in_family": int(sub[sub.layer == layer].p.notna().sum()),
                         "n_members": int(sig[sub.layer == layer].sum()),
                         "zone_specific": int(vc.get("zone-specific", 0)), "shared_enriched": int(vc.get("shared-enriched", 0)),
                         "global_enriched": int(vc.get("global-enriched", 0)), "unstructured": int(vc.get("unstructured", 0)),
                         "frac_zone_specific": float(vc.get("zone-specific", 0) / max(len(gl), 1))})
        log(STEP, f"{name}: {len(atoms):,} atoms, {int(sig.sum()):,} members over {int(sub[sig.values].atom.nunique()):,} atoms")
    cmp_ = pd.DataFrame(rows)
    cmp_.to_parquet(os.path.join(cdir, "consensus_comparison.parquet"), index=False)
    lines = ["# Regional test — all atoms vs the consensus atom sets", "",
             "Same statistic, null and effect floor as the registered test; the BH FAMILY is recomputed within each subset "
             "(the all-atom q is conservative for a subset). Presence rule unchanged "
             f"(present = incidence ≥ {PRESENT_FRAC:g}× the corpus rate; zone-specific < {RULE_SPECIFIC:.0%} of powered classes, "
             f"global ≥ {RULE_GLOBAL:.0%}).", "",
             "| set | atoms | layer | pairs | members | zone-specific | shared | global | unstructured | % zone-specific |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cmp_.itertuples():
        lines.append(f"| {r.set} | {r.n_atoms:,} | {r.layer} | {r.n_pairs_in_family:,} | {r.n_members:,} | {r.zone_specific:,} | "
                     f"{r.shared_enriched:,} | {r.global_enriched:,} | {r.unstructured:,} | {r.frac_zone_specific:.1%} |")
    open(os.path.join(cdir, "consensus_comparison.md"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(cdir, "consensus_meta.json"), "w") as f:
        json.dump({"sets": {n: int(pd.Series(el[n]).fillna(False).astype(bool).sum()) for n in have},
                   "family": "BH recomputed within each subset; statistic/null/effect floor unchanged",
                   "presence_rule": {"present_frac": PRESENT_FRAC, "specific_lt": RULE_SPECIFIC, "global_ge": RULE_GLOBAL},
                   "seconds": time.time() - t0}, f, indent=1)
    log(STEP, f"consensus reading -> {cdir} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
