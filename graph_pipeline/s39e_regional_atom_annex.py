#!/usr/bin/env python
"""s39e — annotation annex for the zone-specific atoms of the regional-feature test: one row per (atom, zone)
with the registered statistics, the capture-sequence badge (s39 check), channel A (ea05 consensus terms),
and the DINO.txt reading (s42 atom pass, bridge annex 3: top-5 by z over the 11,571 measured terms — an
ANNOTATION, never a name; use rank, not the sig flag). Writes zone_specific_atoms_annotated.parquet and
regional_atoms_annex.md, and appends the DINO.txt reading to montages/index.md. No names are assigned.
"""
import os, re, sys, json
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v2_7b", "regional_atoms")
DT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v2_7b", "interrogation", "dinotxt_atom_pass")

def main():
    per = pd.read_parquet(os.path.join(OUT, "atom_layer_class.parquet"))
    mem = pd.read_parquet(os.path.join(OUT, "membership.parquet"))
    cap = pd.read_parquet(os.path.join(OUT, "zone_specific_capture_check.parquet"))
    zs = per[(per.layer == "zone_k48") & (per.geo_class == "zone-specific")][["atom", "top_class_by_indval"]]
    m = mem[(mem.layer == "zone_k48") & mem.member & (mem.log2_lift >= 0.5)].merge(zs, on="atom")   # every positive member zone
    m["is_top_indval_zone"] = m.class_label == m.top_class_by_indval
    m = m.merge(cap[["atom", "badge", "top_seq_share", "n_days"]], on="atom", how="left")             # badge computed in the top-IndVal zone
    # channel A (ea05 consensus) if present
    tp = os.path.join(OUT, "terms.parquet"); lang_p = os.path.join(OUT, "language.parquet")
    chanA = {}
    if os.path.exists(tp) and os.path.exists(lang_p):
        lang = pd.read_parquet(lang_p); assoc = set(lang[lang.p <= 0.01].atom)
        t = pd.read_parquet(tp)
        for a, g in t.groupby("atom"):
            if a in assoc:
                chanA[a] = " · ".join(g.sort_values("z_consensus", ascending=False).term.head(5).astype(str))
    m["channel_A_top5"] = m.atom.map(chanA).fillna("")
    # share of each atom's firing caption frames that come from the TARGETED store (single family: molmo2) —
    # a term association resting mostly on those rests on one model, not on the four-family consensus
    store = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v2_data", "caption_campaign",
                         "targeted", "regional_atoms", "frames.parquet")
    up = os.path.join(OUT, "fields", "caption_uids.npy")
    if os.path.exists(store) and os.path.exists(up):
        import numpy as _np
        from scipy import sparse as _sp
        uids = _np.load(up, allow_pickle=True).astype(str)
        tgt = set(pd.read_parquet(store, columns=["image_uid"]).image_uid.astype(str))
        is_t = _np.array([u in tgt for u in uids])
        cc = _sp.load_npz(os.path.join(OUT, "fields", "caption_codes.npz")).tocsc()
        share = {}
        for a in m.atom.unique():
            col = cc.getcol(int(a)); n = len(col.indices)
            share[int(a)] = float(is_t[col.indices].mean()) if n else float("nan")
        m["targeted_caption_share"] = m.atom.map(share)
        cache_p = os.path.join(os.path.dirname(store), "caption_terms_cache.parquet")
        fams = sorted(pd.read_parquet(cache_p, columns=["model"]).model.astype(str).unique()) if os.path.exists(cache_p) else []
        m["targeted_caption_models"] = "+".join(fams) if fams else ""
        m["targeted_dominated"] = m.targeted_caption_share > 0.5          # terms resting mainly on the targeted pass
        m["channel_A_families_here"] = np.where(m.targeted_dominated, len(fams), 4)   # 4 = the main campaign's families
    # DINO.txt reading (s42)
    at = pd.read_parquet(os.path.join(DT, "atom_terms.parquet")); su = pd.read_parquet(os.path.join(DT, "atom_summary.parquet"))
    dt = {a: " · ".join(g.sort_values("rank").term.head(5).astype(str)) for a, g in at.groupby("atom")}
    m["dinotxt_top5"] = m.atom.map(dt).fillna("")
    # zone family-robustness (pipeline lane 2026-09-08, RESULTS §4c): how well each 7B zone survives the backbone change
    zp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v2_vitl", "variety_field", "native1024", "zone_partner_vs_7b.parquet")
    if os.path.exists(zp):
        z = pd.read_parquet(zp).set_index("zone")
        for src, dst in (("best_jaccard_vitl_v2", "zone_jaccard_vitl"), ("best_jaccard_aim_v2", "zone_jaccard_aim"),
                         ("mean_jaccard_trio", "zone_jaccard_trio_mean"), ("stable_badge", "zone_stable_badge")):
            if src in z.columns:
                m[dst] = z[src].reindex(m.class_label.to_numpy()).to_numpy()
    m = m.merge(su[["atom", "top_z", "beats_null", "spearman"]].rename(columns={"top_z": "dinotxt_top_z", "beats_null": "dinotxt_beats_chanA_null", "spearman": "dinotxt_chanA_spearman"}), on="atom", how="left")
    m = m.sort_values(["class_label", "indval_g"], ascending=[True, False])
    cols = ["atom", "class_label", "is_top_indval_zone", "n_cells", "indval_g", "indval_lo", "indval_hi", "A_g", "log2_lift", "z", "q", "badge", "top_seq_share", "n_days",
            "channel_A_top5", "dinotxt_top5", "dinotxt_top_z", "dinotxt_beats_chanA_null", "dinotxt_chanA_spearman"] + \
           [c for c in ("zone_jaccard_vitl", "zone_jaccard_aim", "zone_jaccard_trio_mean", "zone_stable_badge",
                        "targeted_caption_share", "targeted_caption_models", "targeted_dominated",
                        "channel_A_families_here") if c in m.columns]
    m[cols].to_parquet(os.path.join(OUT, "zone_specific_atoms_annotated.parquet"), index=False)
    lines = ["# s39 regional atoms — annotation annex for the zone-specific 7B atoms", "",
             "Columns are ANNOTATIONS, never names: capture badge (s39 sequence check), channel A = ea05 consensus caption terms "
             "(only where term-associated at q ≤ 0.01; marked (molmo2 only) where more than half the atom's captioned frames come "
             "from the targeted pass, whose families are named in the marker — fewer families than the main campaign's four means "
             "less cross-model consensus behind that association), DINO.txt = s42 atom pass top-5 by z over the measured vocabulary (rank, not sig). "
             "Sorted by zone, then IndVal_g.", ""]
    zcp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v2_7b", "zone_concepts", "zone_clusters.parquet")
    zclusters = None
    if os.path.exists(zcp):                       # the zone's leading cluster of words (pipeline lane, RESULTS §4d; re-run on 09-11)
        zz = pd.read_parquet(zcp).sort_values(["share_above_null", "mean_Z"], ascending=False)
        zclusters = zz.drop_duplicates("zone").set_index("zone")
    for z, g in m.groupby("class_label", sort=True):
        zc = ""
        if zclusters is not None and int(z) in zclusters.index:
            r0 = zclusters.loc[int(z)]
            ws = r0.words if isinstance(r0.words, str) else " · ".join(map(str, list(r0.words)[:8]))
            zc = (f"\n\nZone concept (top cluster, words verbatim; `outputs_v2_7b/zone_concepts/zone_concepts.md`): "
                  f"**{r0.lead}** — {ws} · above-null share {r0.share_above_null:.2f} · capture share {r0.capture_share:.2f}"
                  f" · shared with {int(r0.n_zones_shared)} zones\n")
        rb = ""
        if "zone_jaccard_vitl" in g.columns and pd.notna(g.zone_jaccard_vitl.iloc[0]):
            rb = (f" — zone robustness: best ViT-L Jaccard {g.zone_jaccard_vitl.iloc[0]:.2f}, AIM {g.zone_jaccard_aim.iloc[0]:.2f}"
                  f"{', persistent' if bool(g.zone_stable_badge.iloc[0]) else ''}")
        lines.append(f"## zone {int(z)} ({int(g.n_cells.iloc[0])} cells) — {len(g)} zone-specific atoms{rb}{zc}")
        for r in g.itertuples():
            lines.append(f"- a{int(r.atom)}{'' if r.is_top_indval_zone else ' (secondary zone)'} · IndVal {r.indval_g:.2f} [{r.indval_lo:.2f},{r.indval_hi:.2f}] · A {r.A_g:.2f} · lift {r.log2_lift:.2f} · z {r.z:.1f} · "
                         f"capture {r.badge} ({r.top_seq_share:.2f}, {int(r.n_days) if pd.notna(r.n_days) else '?'} d)"
                         + (f" · channel A{f' ({r.targeted_caption_models} only)' if getattr(r, 'targeted_dominated', False) else ''}: {r.channel_A_top5}" if r.channel_A_top5 else "")
                         + (f" · DINO.txt: {r.dinotxt_top5}" if r.dinotxt_top5 else ""))
        lines.append("")
    open(os.path.join(OUT, "regional_atoms_annex.md"), "w").write("\n".join(lines))
    # montage index: append the DINO.txt reading per sheet
    ip = os.path.join(OUT, "montages", "index.md")
    if os.path.exists(ip):
        out = []
        for l in open(ip).read().splitlines():
            mm = re.search(r"atom a(\d+)", l)
            if mm and int(mm.group(1)) in dt and "DINO.txt:" not in l:
                l = l.replace(" · `montages/", f" · DINO.txt: {dt[int(mm.group(1))]} · `montages/")
            out.append(l)
        if not any("DINO.txt reading" in l for l in out):
            out.insert(4, "DINO.txt reading per sheet (s42 atom pass, top-5 by z over the measured vocabulary): an annotation, not a name.")
        open(ip, "w").write("\n".join(out) + "\n")
    print(f"annex: {len(m)} rows over {m.atom.nunique()} atoms, {int((m.channel_A_top5 != '').sum())} with channel A, {int((m.dinotxt_top5 != '').sum())} with DINO.txt; "
          f"badges {m.badge.value_counts().to_dict()}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
