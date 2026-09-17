#!/usr/bin/env python
"""F19 impact run: the registered FD content-regions chain (fields → regions → persistence) re-run UNCHANGED with the
FIXED capture-day parser (Flickr / Commons frames now carry their day, so their drives sit in one half and the
≤ 2-per-sequence caps apply), into a SEPARATE root `content_regions_fixedkey/`; the adopted outputs are untouched.
Registered null size (200 draws) so the result is adoption-grade. Then per adopted lineage: reproduced by some rung of
the fixed-key ladder (the registered statistic), its split-half verdict at its representative rung under the fixed key,
the fixed-key persistence admission (lineage count, coverage), and the Flickr+Commons share of its draw. The user rules
whether the fixed-key run replaces the adopted one.
"""
import os, sys, json, time, types
import numpy as np, pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; sys.path.insert(0, G)
import s44_content_regions as S44   # noqa: E402
import s49_persistence_stl as S49   # noqa: E402
from interrogation import io as iio  # noqa: E402
BASE = os.path.join(iio.out_dir(S44.ANCHOR), "content_regions")
ROOT = os.path.join(iio.out_dir(S44.ANCHOR), "content_regions_fixedkey")
N_NULL = int(os.environ.get("N_NULL", "200"))
S44.out_root = lambda: (os.makedirs(ROOT, exist_ok=True) or ROOT)


def log(m):
    print(f"[fixedkey {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    t0 = time.time(); a = types.SimpleNamespace(frame="FD", force=False, n_null=N_NULL, seed=0)
    S44.cmd_fields(a); log(f"fields done ({(time.time() - t0) / 60:.1f} min)")
    m = json.load(open(os.path.join(ROOT, "FD", "fields_meta.json")))["sequence_keys"]; log(f"sequence keys {m}")
    S44.cmd_regions(a); log(f"regions done ({(time.time() - t0) / 60:.1f} min)")
    os.makedirs(os.path.join(ROOT, "maps"), exist_ok=True); os.makedirs(os.path.join(ROOT, "persistence"), exist_ok=True)
    S49.cmd_persist(types.SimpleNamespace(frames="FD", seed=0)); log(f"persistence done ({(time.time() - t0) / 60:.1f} min)")
    adopted = pd.read_parquet(os.path.join(BASE, "persistence", "FD", "cells_persistent.parquet")); adopted = adopted[adopted.lineage >= 0]
    fixed = pd.read_parquet(os.path.join(ROOT, "persistence", "FD", "cells_persistent.parquet")); n_all = len(fixed); fixed = fixed[fixed.lineage >= 0]
    st = pd.read_parquet(os.path.join(ROOT, "FD", "cells.parquet")).set_index("cell"); ks = [k for k in S44.KS if f"region_k{k}" in st.columns]
    lab_ref = adopted.set_index("cell").lineage.reindex(st.index).fillna(-1).astype(int).to_numpy(); mk = lab_ref >= 0
    best = S44.best_jaccard_any_rung(lab_ref[mk], {k: st[f"region_k{k}"].to_numpy()[mk] for k in ks})
    sizes = adopted.groupby("lineage").size(); rep = adopted.groupby("lineage").K_assigned.agg(lambda s: int(s.mode().iloc[0]))
    r0 = pd.read_parquet(os.path.join(BASE, "FD", "regions.parquet")); r1 = pd.read_parquet(os.path.join(ROOT, "FD", "regions.parquet"))
    c0 = pd.read_parquet(os.path.join(BASE, "FD", "cells.parquet")).set_index("cell")
    src = iio.manifest_cols(["source"], S44.ANCHOR).source.to_numpy()
    fu = pd.read_parquet(os.path.join(iio.out_dir(S44.ANCHOR), "regional_atoms", "units", "frame_units.parquet"), columns=["row", "cell"])
    ugc = pd.Series(np.isin(src[fu.row.to_numpy()], ["flickr", "commons"])).groupby(fu.cell.to_numpy()).mean()
    rows = []
    for L in sizes.index:
        K = rep[L]; cells_L = adopted.cell[adopted.lineage == L]
        r_a = int(c0.loc[cells_L, f"region_k{K}"].mode().iloc[0]); lab1 = st.reindex(cells_L)[f"region_k{K}"].dropna().astype(int)
        r_f = int(lab1.mode().iloc[0]) if len(lab1) else -1
        v0 = r0[(r0.K == K) & (r0.region == r_a)]; v1 = r1[(r1.K == K) & (r1.region == r_f)]
        rows.append({"lineage": int(L), "n_cells": int(sizes[L]), "K": int(K), "best_jaccard_any_rung_fixedkey": float(best[L]) if L < len(best) else np.nan,
                     "split_half_ok_adopted": bool(v0.split_half_ok.iloc[0]) if len(v0) else None, "split_half_ok_fixedkey": bool(v1.split_half_ok.iloc[0]) if len(v1) else None,
                     "valid_adopted": bool(v0.valid.iloc[0]) if len(v0) else None, "valid_fixedkey": bool(v1.valid.iloc[0]) if len(v1) else None,
                     "ugc_share_of_draw": float(ugc.reindex(cells_L).mean())})
    df = pd.DataFrame(rows); df.to_parquet(os.path.join(ROOT, "lineage_fixedkey_comparison.parquet"), index=False)
    chg = df[df.split_half_ok_adopted != df.split_half_ok_fixedkey]
    lines = [f"# FD content regions with the fixed capture-day key (F19) — {time.strftime('%F %H:%M')}; GRF null {N_NULL} draws", "",
             f"Sequence keys: {m}. Fixed-key persistence: **{fixed.lineage.nunique()} lineages, coverage {len(fixed) / n_all:.1%}** (adopted: {adopted.lineage.nunique()}, {len(adopted) / n_all:.1%}).",
             f"Adopted lineages reproduced by some rung of the fixed-key ladder (Jaccard ≥ 0.5): {int((df.best_jaccard_any_rung_fixedkey >= 0.5).sum())} of {len(df)}; "
             f"split-half verdict changes at the representative rung: {len(chg)} ({int(((chg.split_half_ok_adopted == True) & (chg.split_half_ok_fixedkey == False)).sum())} lose, {int(((chg.split_half_ok_adopted == False) & (chg.split_half_ok_fixedkey == True)).sum())} gain).", "",
             "| lineage | cells | K | UGC share of draw | any-rung Jaccard | split-half (adopted → fixed) | valid (adopted → fixed) |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.lineage} | {r.n_cells:,} | {r.K} | {r.ugc_share_of_draw:.1%} | {r.best_jaccard_any_rung_fixedkey:.2f} | {r.split_half_ok_adopted} → {r.split_half_ok_fixedkey} | {r.valid_adopted} → {r.valid_fixedkey} |"
              for r in df.sort_values("ugc_share_of_draw", ascending=False).itertuples()]
    open(os.path.join(ROOT, "lineage_fixedkey_comparison.md"), "w").write("\n".join(lines) + "\n")
    log(f"DONE: fixed-key persistence {fixed.lineage.nunique()} lineages; {len(chg)} split-half verdicts change; {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
