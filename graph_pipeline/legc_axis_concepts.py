#!/usr/bin/env python
"""legc_axis_concepts — per-axis pole CONCEPT lists for the 30 discovered
axes: caption-frame axis scores -> top/bottom-decile contrast sets -> the
CERTIFIED caption->concept chain (A5 extractor cache + FW salience +
lineage-tiered weighted Stouffer consensus). Output is CONCEPTS per pole,
tiered T1/T2 — NOT names (naming is A1 scored-naming, approval-gated).
B14 contract: the adequacy field publishes beside any axis-level claim."""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legc_caption_concept as CC  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "interrogation"))
from interrogation import io as iio  # noqa: E402

CACHE = ("/home/jubooz/landscape_signatures/v2_data/caption_campaign/"
         "caption_terms_cache.parquet")
Q = 0.10                      # pole decile (registered)
OUT = os.environ.get("LEGC_OUT") or os.path.join(iio.out_dir("7b_v2"), "axis_discovery", "axis_concepts")
AX_DIR = os.environ.get("LEGC_AX_DIR")   # s38 env-axes frames re-run the chain on their own axes


def log(m):
    print(f"[axis-concepts] {m}", flush=True)


def main():
    if not CC.marker_valid():
        log("REFUSED: caption-concept battery marker invalid")
        return 1
    mk = json.load(open(CC.MARKER))
    weights = mk["weights"]
    ax_dir = AX_DIR or os.path.join(iio.out_dir("7b_v2"), "axis_discovery")
    rep = json.load(open(os.path.join(ax_dir, "discovery_report.json")))
    K = int(rep["K"])
    axes = np.load(os.path.join(ax_dir, "axes_7b_v2.npy"))[:, :K]
    cache = pd.read_parquet(CACHE)
    log(f"cache: {len(cache):,} rows, {cache.image_uid.nunique():,} uids")
    uids = sorted(set(cache.image_uid))
    man = iio.manifest_cols(("image_uid",), "7b_v2")["image_uid"].to_numpy()
    idx = pd.Index(man)
    ridx = idx.get_indexer(pd.Index(uids))
    ok = ridx >= 0
    uids = [u for u, o in zip(uids, ok) if o]
    ridx = ridx[ok]
    srt = np.argsort(ridx)
    inv = np.empty_like(srt); inv[srt] = np.arange(len(srt))
    X = iio.load_rows("7b_v2", ridx[srt])[inv]
    scores = X @ axes                              # (n_frames, K)
    log(f"scores computed for {len(uids):,} frames x {K} axes")
    uid_pos = {u: i for i, u in enumerate(uids)}
    # per-family term sets per uid
    fam_terms = {f: {} for f in CC.FAMILIES}
    for r in cache.itertuples():
        if r.image_uid in uid_pos:
            fam_terms[r.model][r.image_uid] = set(r.terms)
    os.makedirs(OUT, exist_ok=True)
    results = {}
    n = len(uids)
    k_pole = max(200, int(Q * n))
    for a in range(K):
        order = np.argsort(scores[:, a])
        lo = [uids[i] for i in order[:k_pole]]
        hi = [uids[i] for i in order[-k_pole:]]
        z_fam = {}
        for f in CC.FAMILIES:
            ca, na = Counter(), 0
            cb, nb = Counter(), 0
            for u in hi:
                t = fam_terms[f].get(u)
                if t is not None:
                    ca.update(t); na += 1
            for u in lo:
                t = fam_terms[f].get(u)
                if t is not None:
                    cb.update(t); nb += 1
            z_fam[f] = CC.fw_zscores(ca, na, cb, nb)
        pole = {}
        for side, zdir in (("pos", 1.0), ("neg", -1.0)):
            zs = {f: {t: zdir * z for t, z in z.items()}
                  for f, z in z_fam.items()}
            cz = CC.consensus_stouffer(zs, weights)
            t1 = sorted(((t, v) for t, v in cz.items() if v[3] == "T1"),
                        key=lambda x: -x[1][0])[:25]
            t2 = sorted(((t, v) for t, v in cz.items() if v[3] == "T2"),
                        key=lambda x: -x[1][0])[:10]
            pole[side] = {"T1": [{"term": t, "Z": round(v[0], 2),
                                  "lineages": v[2]} for t, v in t1],
                          "T2": [{"term": t, "Z": round(v[0], 2)}
                                 for t, v in t2]}
        results[f"axis{a+1:02d}"] = pole
        top_pos = ", ".join(x["term"] for x in pole["pos"]["T1"][:6])
        top_neg = ", ".join(x["term"] for x in pole["neg"]["T1"][:6])
        log(f"axis{a+1:02d}: (+) {top_pos} | (-) {top_neg}")
    prov = {"K": K, "q": Q, "k_pole": k_pole, "weights": weights,
            "extractor_sha1": mk["module_sha1"],
            "b14_contract": "adequacy field (outputs_v2_7b/b14) publishes "
                            "beside any axis-level claim",
            "naming": "NOT names — A1 scored naming is approval-gated"}
    with open(os.path.join(OUT, "axis_concepts.json"), "w") as f:
        json.dump({"provenance": prov, "axes": results}, f, indent=1)
    lines = ["# v2 axes — pole CONCEPTS (tiered, unnamed)\n",
             f"30 axes; poles = top/bottom decile (n={k_pole}) of the "
             f"caption sample; certified chain; T1 = >=3 lineages.\n"]
    for ax, pole in results.items():
        lines.append(f"## {ax}")
        lines.append("+ " + ", ".join(
            f"{x['term']} ({x['Z']})" for x in pole["pos"]["T1"][:12]))
        lines.append("− " + ", ".join(
            f"{x['term']} ({x['Z']})" for x in pole["neg"]["T1"][:12]))
        lines.append("")
    with open(os.path.join(OUT, "axis_concepts.md"), "w") as f:
        f.write("\n".join(lines))
    log(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
