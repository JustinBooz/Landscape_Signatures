"""
Cross-backbone candidate-cluster correspondence (corrected alignment).
======================================================================
Recomputes the withdrawn results_1_audit §5 claim — "7B-cluster-110 vs
ViT-H-cluster-97 Jaccard = 0.000" — on the VERIFIED row map instead of the
scrambled positional image_id join (F8). For every reference-Leiden cluster of
each DINOv3 backbone (flagging the s14 candidate-signature clusters), finds its
best-matching cluster in the other backbone by Jaccard over the confidently
aligned rows, and reports the corrected number against the legacy scrambled one.

Inputs (all existing, no V-JEPA needed): the two manifests (image_id),
outputs/cross_variant_alignment.parquet (confident rows), the reference Leiden
labels, and the refreshed s14 cluster_signatures_summary.parquet (candidate flags).
Output: outputs/candidate_correspondence_7b_vith.json. CPU-only, ~1 min.

Run:  conda run -n baukultur_vpr python candidate_correspondence.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import interp_common  # noqa: E402

# EXCLUDED from v2 (WSF §2): this script exists to correct a v1-specific F8
# claim (7b vs vith16plus); vith16plus has no v2 counterpart.
interp_common.refuse_v2(
    "candidate_correspondence",
    "a v1-only forensic correction (7b vs vith16plus; no vith16plus_v2 exists)")

GP = os.path.dirname(os.path.abspath(__file__))
OUT7, OUTV = os.path.join(GP, "outputs"), os.path.join(GP, "outputs_vith16plus")
REF = ("native4096", "native1280")
LAB = ("leiden_native4096_k100_snn_jaccard_res100_seed0.npy",
       "leiden_native1280_k100_snn_jaccard_res100_seed0.npy")


def _pos(manifest_dir):
    iid = pd.read_parquet(os.path.join(manifest_dir, "manifest.parquet"),
                          columns=["image_id"])["image_id"].to_numpy()
    return pd.Series(np.arange(len(iid), dtype=np.int64), index=iid)


def _candidates(summary_dir):
    p = os.path.join(summary_dir, "cluster_signatures_summary.parquet")
    if not os.path.exists(p):
        return set(), 0
    df = pd.read_parquet(p)
    flag = [c for c in df.columns if c == "candidate_signature_flag"]
    if not flag:
        return set(), len(df)
    return set(df.loc[df[flag[0]].astype(bool), "cluster_id"].astype(int)), len(df)


def best_matches(ct, size_a, size_b):
    """For each row-cluster a: (best b, best Jaccard). ct = |a∩b| crosstab."""
    out = {}
    for a in ct.index:
        inter = ct.loc[a]
        jac = inter / (size_a[a] + size_b.reindex(inter.index).fillna(0) - inter)
        jb = jac.idxmax()
        out[int(a)] = (int(jb), float(jac.loc[jb]), float(inter.loc[jb]),
                       int(size_a[a]), int(size_b.get(jb, 0)))
    return out


def run():
    t0 = time.time()
    amap = pd.read_parquet(os.path.join(OUT7, "cross_variant_alignment.parquet"))
    conf = amap[amap.confident & amap.image_id_7b.notna()]
    pos7, posv = _pos(OUT7), _pos(OUTV)
    r7 = pos7.reindex(conf.image_id_7b).to_numpy()
    rv = posv.reindex(conf.image_id_vith16plus).to_numpy()
    ok = ~(pd.isna(r7) | pd.isna(rv))
    r7, rv = r7[ok].astype(np.int64), rv[ok].astype(np.int64)
    lab7 = np.load(os.path.join(OUT7, LAB[0]))[r7]
    labv = np.load(os.path.join(OUTV, LAB[1]))[rv]
    print(f"[corr] {len(r7):,} confidently-aligned rows")

    # corrected contingency + best matches both directions
    df = pd.DataFrame({"c7": lab7, "cv": labv})
    ct = pd.crosstab(df.c7, df.cv)
    s7, sv = df.c7.value_counts(), df.cv.value_counts()
    m_7_to_v = best_matches(ct, s7, sv)
    m_v_to_7 = best_matches(ct.T, sv, s7)

    # LEGACY scrambled: positional image_id join (what the original §5 did)
    iid7 = pd.read_parquet(os.path.join(OUT7, "manifest.parquet"),
                           columns=["image_id"])["image_id"].to_numpy()
    iidv = pd.read_parquet(os.path.join(OUTV, "manifest.parquet"),
                           columns=["image_id"])["image_id"].to_numpy()
    sb = pd.Series(np.arange(len(iidv)), index=iidv)
    posj = sb.reindex(iid7).to_numpy()
    okj = ~pd.isna(posj)
    labs7 = np.load(os.path.join(OUT7, LAB[0]))[okj]
    labsv = np.load(os.path.join(OUTV, LAB[1]))[posj[okj].astype(np.int64)]
    ctj = pd.crosstab(pd.Series(labs7), pd.Series(labsv))
    s7j, svj = pd.Series(labs7).value_counts(), pd.Series(labsv).value_counts()
    m_7_to_v_legacy = best_matches(ctj, s7j, svj)

    cand7, n7 = _candidates(OUT7)
    candv, nv = _candidates(OUTV)

    def pack(matches, legacy, cands, cand_other):
        rows = []
        for a, (b, jac, inter, sa, sb_) in sorted(matches.items()):
            lj = legacy.get(a, (None, float("nan")))[1] if legacy else None
            rows.append({"cluster": a, "is_candidate": a in cands,
                         "best_match_other": b, "best_jaccard": round(jac, 4),
                         "best_match_is_candidate": b in cand_other,
                         "legacy_scrambled_jaccard": round(lj, 4) if lj is not None else None,
                         "size": sa, "match_size": sb_})
        return rows

    rep = {
        "built": time.strftime("%F %T"), "n_aligned": int(len(r7)),
        "n_clusters_7b": n7, "n_clusters_vith": nv,
        "candidates_7b": sorted(cand7), "candidates_vith": sorted(candv),
        "mean_best_jaccard_7b_to_vith": round(float(np.mean(
            [v[1] for v in m_7_to_v.values()])), 4),
        "mean_best_jaccard_vith_to_7b": round(float(np.mean(
            [v[1] for v in m_v_to_7.values()])), 4),
        "candidate_correspondence_7b": [r for r in pack(m_7_to_v, m_7_to_v_legacy,
                                                        cand7, candv) if r["is_candidate"]],
        "candidate_correspondence_vith": [r for r in pack(m_v_to_7, None, candv, cand7)
                                          if r["is_candidate"]],
        "all_clusters_7b_to_vith": pack(m_7_to_v, m_7_to_v_legacy, cand7, candv),
        "elapsed_s": round(time.time() - t0, 1),
    }
    p = os.path.join(OUT7, "candidate_correspondence_7b_vith.json")
    with open(p, "w") as f:
        json.dump(rep, f, indent=2)
    # headline to stdout
    print(f"[corr] candidates: 7b={sorted(cand7)} vith={sorted(candv)}")
    for r in rep["candidate_correspondence_7b"]:
        print(f"[corr] 7b cand {r['cluster']} -> vith {r['best_match_other']} "
              f"Jaccard {r['best_jaccard']} (legacy scrambled {r['legacy_scrambled_jaccard']}) "
              f"| match is candidate: {r['best_match_is_candidate']}")
    print(f"[corr] mean best-match Jaccard: 7b->vith {rep['mean_best_jaccard_7b_to_vith']}, "
          f"vith->7b {rep['mean_best_jaccard_vith_to_7b']}  -> {p}")


if __name__ == "__main__":
    run()
