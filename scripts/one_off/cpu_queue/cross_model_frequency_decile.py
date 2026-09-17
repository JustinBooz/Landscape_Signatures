#!/usr/bin/env python
"""Cross-model atom matches reported by firing-frequency decile (research-standards review 2026-09-17, parked list →
queued by the user 13:05 "queue all of the cpu work"). Pure report over existing artefacts; nothing recomputed.

For each 7B pair (aim_v2, vjepa2_v2, vitl_v2): join the 7B atoms' firing frequency (`feature_stats.parquet`, the
certified §5 panel) to the match table (`sae_crossmodel_match_7b_v2_<b>_atoms_a.parquet`) and report the share of live
7B atoms with a significant partner (pooled-standardised permutation p, BH q 0.01) per frequency decile, so the
model-specific fraction is stated on the powered deciles and rare atoms are not counted in the 'no partner'
denominator without saying so. Output: outputs_v2_7b/interrogation/crossmodel_match_by_frequency.{parquet,md}.
"""
import os, sys, json, time
import numpy as np, pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; I = os.path.join(G, "outputs_v2_7b", "interrogation")
PAIRS = ["aim_v2", "vjepa2_v2", "vitl_v2"]


def main():
    fs = pd.read_parquet(os.path.join(I, "sae_native4096_m32768_k64_feature_stats.parquet")).set_index("feature")
    rows, lines = [], [f"# 7B scene atoms: cross-model partners by firing-frequency decile ({time.strftime('%F %H:%M')})", "",
                       "Frequency = share of scoring-corpus rows an atom fires on (certified panel). Partner = significant under the pooled-standardised permutation null, BH q 0.01 (the registered T1 route). Deciles over LIVE 7B atoms.", ""]
    for b in PAIRS:
        p = os.path.join(I, f"sae_crossmodel_match_7b_v2_{b}_atoms_a.parquet")
        if not os.path.exists(p):
            lines.append(f"- {b}: match table absent — skipped"); continue
        a = pd.read_parquet(p).set_index("atom"); a = a[a.live.astype(bool)]
        a["freq"] = fs.freq.reindex(a.index); a = a.dropna(subset=["freq"])
        a["decile"] = pd.qcut(a.freq.rank(method="first"), 10, labels=False) + 1
        g = a.groupby("decile").agg(n=("freq", "size"), freq_min=("freq", "min"), freq_max=("freq", "max"), partnered=("sig_pooled_q01", "mean"))
        g["pair"] = b; rows.append(g.reset_index())
        lines += [f"## 7b_v2 × {b} — overall {a.sig_pooled_q01.mean():.1%} of {len(a):,} live atoms partnered", "",
                  "| decile | atoms | freq range | partnered |", "|---|---|---|---|"]
        lines += [f"| {int(r.decile)} | {int(r.n):,} | {r.freq_min:.2e}–{r.freq_max:.2e} | {r.partnered:.1%} |" for r in g.reset_index().itertuples()]
        lines += [f"", f"- powered half (deciles 6–10): {a[a.decile >= 6].sig_pooled_q01.mean():.1%}; rare half (1–5): {a[a.decile <= 5].sig_pooled_q01.mean():.1%}", ""]
    if rows:
        pd.concat(rows).to_parquet(os.path.join(I, "crossmodel_match_by_frequency.parquet"), index=False)
    open(os.path.join(I, "crossmodel_match_by_frequency.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
