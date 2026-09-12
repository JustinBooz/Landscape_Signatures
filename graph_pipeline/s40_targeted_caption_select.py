#!/usr/bin/env python
"""s40_targeted_caption_select — draw the TARGETED caption pass over the firing
frames of the zone-specific 7B atoms (user ruling 2026-09-06 ~17:40, DECISIONS
§8: "a targeted caption pass over these atoms' firing frames with the existing
prompt-free captioners").

Scope (registered in v2/targeted_caption_pass_prereg.md):
  * atoms: layer zone_k48, geo_class == zone-specific (atom_layer_class.parquet)
  * per atom: its member zone(s) (membership.parquet, layer zone_k48, member,
    log2_lift >= 0.5; fallback top_class_by_indval), frames of frame_units with
    zone_k48 in those zones, ranked by the atom's selector activation
    (fields/codes_selector.npz, rows = units/frame_units.parquet.row), top N.
  * exclusions as the campaign sampler: is_zero_vector / is_low_norm; flickr /
    commons only through the subset content gate; one frame per exact-LV95
    scene (the top-firing one — the caption is joined to ITS OWN code row).
  * frames already in the stratified campaign (frames.parquet) are not
    re-captioned: their captions are in the main cache already.
  * CAPTURE-SEQUENCE CAP (Euler session's finding 2026-09-06 18:50, RESULTS §3f:
    215 of the 414 atoms are one drive — top capture day x camera > 50 % of
    in-zone firings or < 5 capture days): at most CAP (10) frames per
    (atom, capture day x camera make|model) key, filled from the next keys in
    activation order; the atom's badge (zone_specific_capture_check.parquet)
    is carried into sample.parquet.
  * dedup across atoms; every frame records the atoms it was drawn for.
  * stratification columns (zone_k193/39/10/4, site_id) recomputed exactly as
    s30_caption_sample (7B appearance tree, nearest site <= 3.5 km) so the
    campaign consumers' match strata (zone_k39, source) exist for every row.

Output (a SEPARATE store — the stratified campaign files are never edited):
  v2_data/caption_campaign/targeted/regional_atoms/
    sample.parquet   image_uid, row, sample_key, embedding_file, image_type,
                     source, lv95_*, zone_*, site_id, act_max, atoms (list),
                     n_atoms, campaign='regional_atoms'
    frames.parquet   the campaign frame schema (+ campaign column) for the
                     s39 `terms` union
    select_report.json
CPU only. Gate >= 24 G (CSR -> CSC of a 9.5M x 32768 selector matrix).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config  # noqa: E402

R = "/home/jubooz/landscape_signatures"
ATOMS = f"{R}/graph_pipeline/outputs_v2_7b/regional_atoms"
MAIN = f"{R}/v2_data/caption_campaign"
STORE_DEFAULT = f"{MAIN}/targeted/regional_atoms"
GATE = f"{R}/v2_data/curation/subset_content_gate.parquet"
K_STRAT, REF_KS = 193, (4, 10, 39)
SITE_RADIUS_M = 3500.0
LIFT_FLOOR = 0.5
SEQ_CAP = 10          # frames per (atom, capture day x camera) key
OVERDRAW = 20         # candidates per atom = OVERDRAW x top (the cap needs depth)


def capture_key(df):
    """capture day x camera make|model, as the s39 capture check: ISO for
    apple / mapillary_expansion, 'YYYY-MM-DD HH:MM:SS' (or free text) for
    flickr / commons, epoch ms for mapillary_pano* / mapillary_sequence,
    month only for google. Unparseable -> 'unknown'."""
    src = df.source.astype(str).to_numpy()
    cd = df.capture_date.astype("string")
    day = pd.Series(["unknown"] * len(df), index=df.index, dtype=object)
    ms = np.isin(src, ("mapillary_pano", "mapillary_pano_ch", "mapillary_sequence"))
    if ms.any():
        t = pd.to_datetime(pd.to_numeric(cd[ms], errors="coerce"), unit="ms", errors="coerce", utc=True)
        day[ms] = t.dt.strftime("%Y-%m-%d").fillna("unknown").to_numpy()
    iso = np.isin(src, ("apple", "mapillary_expansion", "flickr", "commons"))
    if iso.any():
        t = pd.to_datetime(cd[iso], errors="coerce", utc=True, format="mixed")
        day[iso] = t.dt.strftime("%Y-%m-%d").fillna("unknown").to_numpy()
    gg = src == "google"
    if gg.any():
        day[gg] = cd[gg].fillna("unknown").astype(str).to_numpy()
    mk = df.camera_make.astype("string").str.lower().fillna("none").to_numpy()
    md = df.camera_model.astype("string").str.lower().fillna("none").to_numpy()
    return np.array([f"{d}|{a}|{b}" for d, a, b in zip(day, mk, md)], dtype=object)


def log(m):
    print(f"[s40 {time.strftime('%H:%M:%S')}] {m}", flush=True)


LAYER = "zone_k48"      # unit layer; --layer fd_region with --atoms-dir regional_atoms_fd for the FD persistent lineages (2026-09-12)


def zone_atoms():
    al = pd.read_parquet(f"{ATOMS}/atom_layer_class.parquet")
    zs = al[(al.layer == LAYER) & (al.geo_class == "zone-specific")]
    mem = pd.read_parquet(f"{ATOMS}/membership.parquet",
                          columns=["atom", "layer", "class_label", "member", "log2_lift"])
    mem = mem[(mem.layer == LAYER) & mem.member & (mem.log2_lift >= LIFT_FLOOR)]
    by = mem.groupby("atom").class_label.apply(lambda s: sorted(int(c) for c in s))
    out = {}
    for r in zs.itertuples():
        cls = by.get(int(r.atom))
        if not cls:
            cls = [int(r.top_class_by_indval)]
        out[int(r.atom)] = cls
    return out


def site_zones():
    """7B appearance zones per variety-field site, exactly as s30_caption_sample."""
    import s27_segment as S
    from s27_distinguished_k import features_for
    vf = os.path.join(config.OUTPUT_DIR, "variety_field", "native4096")
    F = pd.read_parquet(f"{vf}/variety_field_sites.parquet")
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(F.gx, F.gy))}
    nbr = S._neighbors(pos)
    _, feats = features_for("outputs_v2_7b", "native4096")
    X, _ = feats["z_grad"]
    tree = S.ward_tree(X, nbr)
    cuts = {K_STRAT: S.zone_labels(len(F), tree, K_STRAT)}
    for k in REF_KS:
        cuts[k] = S.zone_labels(len(F), tree, k)
    return F, cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--store", default=STORE_DEFAULT)
    ap.add_argument("--dry", action="store_true", help="report counts only")
    ap.add_argument("--layer", default=None, help="unit layer column in frame_units (default zone_k48)")
    ap.add_argument("--atoms-dir", default=None, help="regional-atoms output dir (default outputs_v2_7b/regional_atoms)")
    ap.add_argument("--campaign", default="regional_atoms")
    a = ap.parse_args()
    global ATOMS, LAYER
    if a.atoms_dir: ATOMS = a.atoms_dir
    if a.layer: LAYER = a.layer
    assert config.VARIANT == "7b_v2", "run under LANDSCAPE_VARIANT=7b_v2"
    os.makedirs(a.store, exist_ok=True)
    t0 = time.time()

    atoms = zone_atoms()
    log(f"{len(atoms)} zone-specific atoms; zones per atom max {max(len(v) for v in atoms.values())}")
    fu = pd.read_parquet(f"{ATOMS}/units/frame_units.parquet", columns=["row", LAYER])
    rows = fu.row.to_numpy(np.int64); z48 = fu[LAYER].to_numpy(np.int32)
    log(f"frame_units {len(fu):,}")
    codes = sparse.load_npz(f"{ATOMS}/fields/codes_selector.npz")
    assert codes.shape[0] == len(fu), (codes.shape, len(fu))
    log(f"selector codes {codes.shape} nnz {codes.nnz:,} ({codes.format}); -> csc")
    codes = codes.tocsc()
    log("csc ready")

    # per-atom top-N in-zone firing frames (over-draw x2 so scene/eligibility dedup keeps N)
    picks = []   # (atom, unit_index, act)
    per_atom = {}
    for atom, cls in atoms.items():
        col = codes.getcol(atom)
        idx, act = col.indices, col.data
        inz = np.isin(z48[idx], cls)
        idx, act = idx[inz], act[inz]
        order = np.argsort(-act, kind="stable")[: OVERDRAW * a.top]
        per_atom[atom] = {"zones": cls, "firing_in_zone": int(inz.sum()),
                          "firing_total": int(col.nnz)}
        for i in order:
            picks.append((atom, int(idx[i]), float(act[i])))
    del codes
    P = pd.DataFrame(picks, columns=["atom", "unit", "act"])
    P["row"] = rows[P.unit.to_numpy()]
    log(f"raw picks {len(P):,} over {P.row.nunique():,} distinct frames")

    # manifest join + eligibility (as the campaign sampler)
    import pyarrow.parquet as pq
    man_path = config.manifest_path()
    avail = set(pq.ParquetFile(man_path).schema_arrow.names)
    cols = ["image_uid", "sample_key", "embedding_file", "image_type", "source",
            "lv95_easting", "lv95_northing", "capture_date", "camera_make", "camera_model"] + \
        [c for c in ("is_zero_vector", "is_low_norm") if c in avail]
    uniq = np.unique(P.row.to_numpy())
    man = pd.read_parquet(man_path, columns=cols)
    M = man.iloc[uniq].reset_index(drop=True); M["row"] = uniq
    del man
    bad = np.zeros(len(M), bool)
    for c in ("is_zero_vector", "is_low_norm"):
        if c in M: bad |= M[c].to_numpy(bool)
    src = M.source.astype(str).to_numpy()
    is_fc = np.isin(src, ("flickr", "commons"))
    if os.path.exists(GATE):
        g = pd.read_parquet(GATE)
        keep = set(g.loc[~g.gate_exclude.astype(bool), "row_key"].astype(str))
        gated_ok = M.image_uid.astype(str).isin(keep).to_numpy()
    else:
        gated_ok = np.zeros(len(M), bool)
    M["eligible"] = ~bad & (~is_fc | gated_ok)
    main_frames = pd.read_parquet(f"{MAIN}/frames.parquet", columns=["image_uid"])
    M["in_campaign"] = M.image_uid.astype(str).isin(set(main_frames.image_uid.astype(str)))
    M["seq_key"] = capture_key(M)
    log(f"candidates {len(M):,}: ineligible {int((~M.eligible).sum()):,}, "
        f"already in the stratified campaign {int(M.in_campaign.sum()):,}; "
        f"capture keys {M.seq_key.nunique():,} ({int((M.seq_key.str.startswith('unknown')).sum()):,} unknown-day)")

    # per-atom: eligible, not already captioned, one frame per exact scene, top N
    P = P.merge(M[["row", "image_uid", "lv95_easting", "lv95_northing", "eligible", "in_campaign", "seq_key"]], on="row")
    P = P[P.eligible & ~P.in_campaign]
    P = P.sort_values(["atom", "act"], ascending=[True, False])
    P = P.drop_duplicates(["atom", "lv95_easting", "lv95_northing"], keep="first")
    # capture-sequence cap: <= SEQ_CAP per (atom, day x camera), then top N by activation
    P["seq_rank"] = P.groupby(["atom", "seq_key"]).cumcount()
    P = P[P.seq_rank < SEQ_CAP]
    P["rank"] = P.groupby("atom").cumcount()
    P = P[P["rank"] < a.top]
    ach = P.groupby("atom").size()
    nkeys = P.groupby("atom").seq_key.nunique()
    badge = pd.read_parquet(f"{ATOMS}/zone_specific_capture_check.parquet").set_index("atom")
    for atom in per_atom:
        per_atom[atom]["achieved"] = int(ach.get(atom, 0))
        per_atom[atom]["capture_keys_used"] = int(nkeys.get(atom, 0))
        per_atom[atom]["badge"] = str(badge.badge.get(atom, "unbadged"))
    # frame table (dedup across atoms)
    G = (P.groupby("row").agg(act_max=("act", "max"), atoms=("atom", lambda s: sorted(int(x) for x in s)))
           .reset_index())
    G["n_atoms"] = G.atoms.str.len()
    half = P[P["rank"] < a.top // 2].row.nunique()
    log(f"frames at top {a.top}: {len(G):,} ({int((P['rank'] < a.top).sum()):,} atom-frame pairs); "
        f"at top {a.top // 2}: {half:,}")
    G["badges"] = G.atoms.apply(lambda al: sorted({str(badge.badge.get(x, "unbadged")) for x in al}))
    G["any_multi_sequence"] = G.badges.apply(lambda b: "multi_sequence" in b)
    S = G.merge(M.drop(columns=["eligible", "in_campaign"]), on="row")

    # stratification columns via the nearest variety-field site (<= 3.5 km)
    F, cuts = site_zones()
    from scipy.spatial import cKDTree
    d, six = cKDTree(F[["e", "n"]].to_numpy()).query(S[["lv95_easting", "lv95_northing"]].to_numpy())
    S["site_id"] = F.site_id.to_numpy()[six]
    S["site_dist_m"] = d
    for k, lab in cuts.items():
        S[f"zone_k{k}"] = lab[six]
    S.loc[d > SITE_RADIUS_M, [f"zone_k{k}" for k in cuts]] = -1
    S["is_oversample"] = False
    S["campaign"] = a.campaign
    log(f"sites: {int((d <= SITE_RADIUS_M).sum()):,} within {SITE_RADIUS_M:.0f} m; "
        f"{int((d > SITE_RADIUS_M).sum()):,} outside (zone = -1)")

    rep = {"ruling": "DECISIONS 2026-09-06 ~17:40 (targeted caption pass, zone-specific atoms)",
           "top_per_atom": a.top, "n_atoms": len(atoms),
           "atoms_at_target": int(sum(v["achieved"] >= a.top for v in per_atom.values())),
           "atoms_below_30": int(sum(v["achieved"] < 30 for v in per_atom.values())),
           "n_frames": int(len(S)), "n_frames_at_half": int(half),
           "seq_cap": SEQ_CAP, "n_frames_multi_sequence_atoms": int(S.any_multi_sequence.sum()),
           "atoms_by_badge": {b: int(sum(v["badge"] == b for v in per_atom.values()))
                              for b in ("sequence_concentrated", "multi_sequence", "unbadged")},
           "n_atom_frame_pairs": int(len(P)),
           "excluded_ineligible": int((~M.eligible).sum()),
           "excluded_already_captioned": int(M.in_campaign.sum()),
           "lane_mix": S.source.astype(str).value_counts().to_dict(),
           "per_atom": {str(k): v for k, v in per_atom.items()},
           "seconds": round(time.time() - t0, 1)}
    if a.dry:
        with open(f"{a.store}/select_report_dry_top{a.top}.json", "w") as f:
            json.dump(rep, f, indent=1)
        log(f"DRY: {json.dumps({k: v for k, v in rep.items() if k != 'per_atom'})}")
        return 0
    S.to_parquet(f"{a.store}/sample.parquet", index=False)
    fr = S[["image_uid", "zone_k193", "zone_k4", "zone_k10", "zone_k39", "site_id", "source",
            "is_oversample", "row", "campaign"]]
    fr.to_parquet(f"{a.store}/frames.parquet", index=False)
    with open(f"{a.store}/select_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    log(f"wrote {a.store}/sample.parquet ({len(S):,}) + frames.parquet; "
        f"{json.dumps({k: v for k, v in rep.items() if k != 'per_atom'})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
