#!/usr/bin/env python
"""s30_caption_sample — draw the campaign caption sample per the FROZEN
criteria (config/caption_allocation_criteria.yaml). Stratification: 7B
appearance zones cut at K=193; two-stage (equal across a zone's sites, seeded
uniform over eligible scenes within site); scene representative = lowest row
(M4). Partner backbones' zone ids recorded per frame. Output:
outputs_v2_7b/variety_field/native4096/caption_sample.parquet + report."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import s27_segment as S  # noqa: E402
from s27_dimension_regions import build_scene_table  # noqa: E402
from s27_distinguished_k import features_for  # noqa: E402

B = os.path.dirname(os.path.abspath(__file__))
K_STRAT = 193
TARGET = 300
FLOOR = 150
OVERSAMPLE = 0.10
SEED = 20260813
REF_KS_RECORD = (4, 10, 39)


def log(m):
    print(f"[s30] {m}", flush=True)


def main():
    assert config.VARIANT == "7b_v2", "sampler runs under LANDSCAPE_VARIANT=7b_v2"
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", "native4096")
    F = pd.read_parquet(f"{out_dir}/variety_field_sites.parquet")
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(F.gx, F.gy))}
    nbr = S._neighbors(pos)

    # 7B appearance tree -> K=193 cut (stratification frame)
    _, feats = features_for("outputs_v2_7b", "native4096")
    X, _nz = feats["z_grad"]
    tree = S.ward_tree(X, nbr)
    zone = S.zone_labels(len(F), tree, K_STRAT)
    ref_cuts = {k: S.zone_labels(len(F), tree, k) for k in REF_KS_RECORD}
    log(f"7B appearance cut at K={K_STRAT}: {len(np.unique(zone))} zones")
    partner_zone = {}
    for pv, pod, ptag in (("aim", "outputs_v2_aim", "native4096"),
                          ("vjepa2", "outputs_v2_vjepa2", "native1664")):
        _, pf = features_for(pod, ptag)
        pt = S.ward_tree(pf["z_grad"][0], nbr)
        partner_zone[pv] = S.zone_labels(len(F), pt, K_STRAT)
        log(f"{pv} appearance K={K_STRAT} recorded")

    import pyarrow.parquet as pq
    man_path = config.manifest_path()
    avail = set(pq.ParquetFile(man_path).schema_arrow.names)
    cols = ["lv95_easting", "lv95_northing", "source", "image_uid",
            "sample_key", "embedding_file", "image_type"]
    cols += [c for c in ("is_zero_vector", "is_low_norm") if c in avail]
    man = pd.read_parquet(man_path, columns=cols)
    n_rows = len(man)
    rep, se, sn = build_scene_table(man)
    log(f"{len(rep):,} scenes")

    # eligibility per scene (via representative row)
    src = man.source.astype(str).to_numpy()
    bad = np.zeros(n_rows, bool)
    for c in ("is_zero_vector", "is_low_norm"):
        if c in man:
            bad |= man[c].to_numpy(bool)
    gate_path = "/home/jubooz/landscape_signatures/v2_data/curation/subset_content_gate.parquet"
    gated_ok = None
    if os.path.exists(gate_path):
        g = pd.read_parquet(gate_path)
        keep = set(g.loc[~g.gate_exclude.astype(bool), "row_key"].astype(str))
        uid = man.image_uid.astype(str).to_numpy()
        gated_ok = np.fromiter((u in keep for u in uid), bool, count=n_rows)
    is_fc = np.isin(src, ("flickr", "commons"))
    eligible_row = ~bad & (~is_fc | (gated_ok if gated_ok is not None
                                     else np.zeros(n_rows, bool)))
    del man

    rep_ok = eligible_row[rep]
    from scipy.spatial import cKDTree
    site_tree = cKDTree(F[["e", "n"]].to_numpy())
    d, site_of = site_tree.query(np.column_stack([se, sn]))
    in_support = (d <= 3500.0) & rep_ok
    log(f"eligible scenes in support: {in_support.sum():,} / {len(rep):,}")

    rng = np.random.default_rng(SEED)
    rows_out = []
    zone_report = []
    for z in np.unique(zone):
        z_sites = np.flatnonzero(zone == z)
        pool_by_site = {int(s_): np.flatnonzero(in_support & (site_of == s_))
                        for s_ in z_sites}
        want = int(TARGET * (1 + OVERSAMPLE))
        per_site = max(1, int(np.ceil(want / max(len(z_sites), 1))))
        picked = []
        for s_, pool in pool_by_site.items():
            if len(pool) == 0:
                continue
            take = min(per_site, len(pool))
            picked.append((s_, rng.choice(pool, take, replace=False)))
        flat = [(s_, sc) for s_, arr in picked for sc in arr]
        rng.shuffle(flat)
        flat = flat[:want]
        for rank, (s_, sc) in enumerate(flat):
            rows_out.append({"zone_k193": int(z), "site_id": int(F.site_id.iloc[s_]),
                             "scene_idx": int(sc), "row": int(rep[sc]),
                             "draw_rank": rank,
                             "is_oversample": rank >= TARGET})
        zone_report.append({"zone": int(z), "sites": len(z_sites),
                            "eligible_scenes": int(sum(len(p) for p in
                                                       pool_by_site.values())),
                            "achieved": min(len(flat), TARGET)})
    SM = pd.DataFrame(rows_out)
    man2 = pd.read_parquet(man_path, columns=["image_uid", "sample_key",
                                              "embedding_file", "image_type",
                                              "source", "lv95_easting",
                                              "lv95_northing"])
    SM = SM.join(man2.iloc[SM.row.to_numpy()].reset_index(drop=True))
    site_ix = pd.Series(np.arange(len(F)), index=F.site_id)
    six = site_ix.reindex(SM.site_id).to_numpy()
    for k in REF_KS_RECORD:
        SM[f"zone_k{k}"] = ref_cuts[k][six]
    for pv in partner_zone:
        SM[f"zone_{pv}_k193"] = partner_zone[pv][six]
    out_pq = f"{out_dir}/caption_sample.parquet"
    SM.to_parquet(out_pq, index=False)
    ZR = pd.DataFrame(zone_report)
    rep_j = {"criteria": "config/caption_allocation_criteria.yaml",
             "k_strat": K_STRAT, "target": TARGET, "floor": FLOOR,
             "zones": int(len(ZR)),
             "zones_at_target": int((ZR.achieved >= TARGET).sum()),
             "zones_below_floor": int((ZR.achieved < FLOOR).sum()),
             "n_primary": int((~SM.is_oversample).sum()),
             "n_with_oversample": int(len(SM)),
             "lane_mix": SM.source.value_counts().to_dict()}
    with open(f"{out_dir}/caption_sample_report.json", "w") as f:
        json.dump(rep_j, f, indent=2)
    log(json.dumps(rep_j, indent=None))
    log(f"wrote {out_pq}")


if __name__ == "__main__":
    main()
