#!/usr/bin/env python
"""Cross-model matches on the CONVERGED scene dictionaries, read by firing-frequency decile — the reading agreed on
2026-09-17 (RESULTS §4: "the model-specific claim is henceforth stated on the powered deciles"; the corpus-wide
fractions are dominated by rare atoms below the matcher's power). Pure report; nothing recomputed.

Frequency source: the converged 7B atom table `outputs_v2_7b/regional_atoms/elements.parquet` (s39 fields, rebuilt
2026-09-19 23:46 on `sae_native4096conv` codes), column `freq` = firing share over the s39 selector rows. The pre-
convergence report used the §5 panel of the untagged fit (`sae_native4096_m32768_k64_feature_stats.parquet`, Aug 26);
no converged panel exists. Deciles are rank-based, so the denominator difference moves few atoms between deciles.
Match tables: `sae_crossmodel_match_7b_v2_<b>_atoms_a.parquet` written by the converged run (they overwrite the
pre-convergence files of the same name; the pre-convergence decile numbers survive in crossmodel_match_by_frequency.md).
Output: outputs_v2_7b/interrogation/crossmodel_match_by_frequency_conv.{md,parquet}.
"""
import os, time
import pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; I = os.path.join(G, "outputs_v2_7b", "interrogation")
COOLED = {"aim_v2": "outputs_v2_aim/interrogation/sae_native4096conv_m32768_k64_COOLED",
          "vjepa2_v2": "outputs_v2_vjepa2/interrogation/sae_native1664conv_m32768_k64_COOLED",
          "vitl_v2": "outputs_v2_vitl/interrogation/sae_native1024conv_m32768_k64_COOLED"}
A_COOLED = os.path.join(G, "outputs_v2_7b/interrogation/sae_native4096conv_m32768_k64_COOLED")


def main():
    el = pd.read_parquet(os.path.join(G, "outputs_v2_7b", "regional_atoms", "elements.parquet"), columns=["atom", "freq"]).set_index("atom")
    rows, L = [], [f"# 7B scene atoms (converged): cross-model partners by firing-frequency decile ({time.strftime('%F %H:%M')})", "",
                   "Frequency = firing share over the s39 selector rows on the converged 7B codes. Partner = significant under the "
                   "pooled-standardised permutation null, BH q 0.01. Deciles over LIVE 7B atoms. Only pairs whose match file is newer "
                   "than both partners' COOLED markers are reported (older files are the pre-convergence runs).", ""]
    for b, ck in COOLED.items():
        p = os.path.join(I, f"sae_crossmodel_match_7b_v2_{b}_atoms_a.parquet"); ckp = os.path.join(G, ck)
        if not (os.path.exists(p) and os.path.exists(ckp) and os.path.getmtime(p) > os.path.getmtime(ckp) and os.path.getmtime(p) > os.path.getmtime(A_COOLED)):
            L.append(f"- 7b_v2 × {b}: no converged match yet — skipped"); L.append(""); continue
        a = pd.read_parquet(p).set_index("atom"); a = a[a.live.astype(bool)]
        a["freq"] = el.freq.reindex(a.index); a = a.dropna(subset=["freq"])
        a["decile"] = pd.qcut(a.freq.rank(method="first"), 10, labels=False) + 1
        g = a.groupby("decile").agg(n=("freq", "size"), fmin=("freq", "min"), fmax=("freq", "max"), partnered=("sig_pooled_q01", "mean")).reset_index()
        pw = float(a[a.decile >= 6].sig_pooled_q01.mean()); rr = float(a[a.decile <= 5].sig_pooled_q01.mean())
        L += [f"## 7b_v2 × {b} — overall {a.sig_pooled_q01.mean():.1%} of {len(a):,} live atoms partnered", "",
              "| decile | atoms | freq range | partnered |", "|---|---|---|---|"]
        L += [f"| {int(r.decile)} | {int(r.n):,} | {r.fmin:.2e}–{r.fmax:.2e} | {r.partnered:.1%} |" for r in g.itertuples()]
        L += ["", f"- powered half (deciles 6–10): {pw:.1%}; rare half (1–5): {rr:.1%}", ""]
        rows += [{"pair": b, "decile": int(r.decile), "n": int(r.n), "partnered": float(r.partnered)} for r in g.itertuples()]
        print(f"7b_v2 x {b}: overall {a.sig_pooled_q01.mean():.1%}, powered half {pw:.1%}, rare half {rr:.1%}, top decile {float(g.partnered.iloc[-1]):.1%}")
    open(os.path.join(I, "crossmodel_match_by_frequency_conv.md"), "w").write("\n".join(L) + "\n")
    if rows: pd.DataFrame(rows).to_parquet(os.path.join(I, "crossmodel_match_by_frequency_conv.parquet"), index=False)


if __name__ == "__main__":
    main()
