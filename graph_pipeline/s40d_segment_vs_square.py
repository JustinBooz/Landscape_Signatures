#!/usr/bin/env python
"""s40d_segment_vs_square — the registered comparison of element names on masked (segment) crops vs square crops
(`v2/native_decomposition_seeds_prereg.md` §4 stage 7, §7). Reads the two stores' s37c / s37d outputs UNCHANGED and
reports per atom: validated / strict / reproduced names on each crop set, name precision of the leading source-2 name
on each, and the two-witness outcome on whichever set yields it. Nothing is recomputed.
Usage: python s40d_segment_vs_square.py
"""
import os, sys, json, time
import numpy as np, pandas as pd
REPO = "/home/jubooz/landscape_signatures"
SQ = os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_crops", "terms")
SG = os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_segments", "terms")
OUT = os.path.join(REPO, "graph_pipeline", "outputs_v2_vitl", "native_seeds")


def load(d, tag):
    t = pd.read_parquet(os.path.join(d, "atom_terms_region_crops.parquet")); p = pd.read_parquet(os.path.join(d, "name_precision.parquet"))
    p = p[(p.family == "union") & (p.source == "source2")].groupby("atom").agg(prec_best=("precision", "max"), n_precise=("precise", "sum"))
    t = t.set_index("atom")[["n_crops", "underpowered", "union_n_validated", "union_n_validated_strict", "union_reproduced", "two_witness", "two_witness_terms"]].rename(columns=lambda c: f"{c}_{tag}")
    return t.join(p.rename(columns=lambda c: f"{c}_{tag}"))


def main():
    for d in (SQ, SG):
        if not os.path.exists(os.path.join(d, "REGION_CROP_TERMS_DONE.marker")) or not os.path.exists(os.path.join(d, "name_precision.parquet")):
            raise SystemExit(f"[s40d] REFUSE: {d} lacks the terms marker or the precision table")
    a = load(SQ, "square"); b = load(SG, "segment"); df = a.join(b, how="outer"); os.makedirs(OUT, exist_ok=True)
    df["two_witness_any"] = df.two_witness_square.fillna(False) | df.two_witness_segment.fillna(False)
    df.reset_index().to_parquet(os.path.join(OUT, "segment_vs_square.parquet"), index=False)
    pw = df[~df.underpowered_square.fillna(True) & ~df.underpowered_segment.fillna(True)]
    lines = [f"# Element names: segment crops vs square crops ({time.strftime('%F %H:%M')}; {len(pw):,} atoms powered on both)", "",
             "| measure | square | segment |", "|---|---|---|",
             f"| atoms with ≥ 1 validated name | {int((pw.union_n_validated_square > 0).sum()):,} | {int((pw.union_n_validated_segment > 0).sum()):,} |",
             f"| atoms with ≥ 1 STRICT name (vs random and other-atom crops) | {int((pw.union_n_validated_strict_square > 0).sum()):,} | {int((pw.union_n_validated_strict_segment > 0).sum()):,} |",
             f"| atoms with a split-half-reproduced name | {int(pw.union_reproduced_square.map(lambda r: any(r) if len(r) else False).sum()):,} | {int(pw.union_reproduced_segment.map(lambda r: any(r) if len(r) else False).sum()):,} |",
             f"| median best precision of a source-2 name | {pw.prec_best_square.median():.2f} | {pw.prec_best_segment.median():.2f} |",
             f"| atoms with a precise source-2 name | {int((pw.n_precise_square > 0).sum()):,} | {int((pw.n_precise_segment > 0).sum()):,} |",
             f"| two-witness names | {int(pw.two_witness_square.sum()):,} | {int(pw.two_witness_segment.sum()):,} |",
             f"| two-witness on either set | {int(pw.two_witness_any.sum()):,} | |", ""]
    open(os.path.join(OUT, "segment_vs_square.md"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
