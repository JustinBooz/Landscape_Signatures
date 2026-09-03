#!/usr/bin/env python
"""
analyze_v2_chains.py — POOLED-chain leg of the O14 audit (the one with power).

The per-image instrument yields ~7 usable edge chains per landscape frame, so its per-image
edge/center ratio is a ratio of medians of ~3 chains = noise: a gross injected k1=0.18 barrel
reads Wilcoxon p=0.098 at n=257 images. Pooling every chain in a group (n_images x ~7) fixes it.

The chains are the certified instrument's own (bow_chains.selftest_matches_instrument asserts
re-aggregation reproduces bow_metrics bit-for-bit). Uncertainty uses a CLUSTER bootstrap over
IMAGES, never over chains — chains within an image are not independent.

Primary radial statistic: chord-weighted median bow in the OUTER annulus (radius>=0.6) minus the
INNER disc (radius<0.35). A barrel bows the periphery and leaves the centre alone, so this
outer-minus-inner delta is the signature; scene content has no reason to prefer the periphery.
The calibration arm converts it into a detection floor in real k1 units.
"""
import os, json
import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
GC = f"{REPO}/graph_pipeline/outputs/qc/geom_check"
QC = f"{REPO}/graph_pipeline/outputs/qc"
SEED, B = 0, 1000
R_OUT, R_IN = 0.6, 0.35


def cw_median(bow, chord, p=0.5):
    """Chord-weighted quantile — the instrument's own weighting."""
    if not len(bow):
        return np.nan
    o = np.argsort(bow)
    cw = np.cumsum(chord[o]) / chord.sum()
    return float(bow[o][np.searchsorted(cw, p)])


class Pool:
    """Group's chains as flat arrays + per-image index blocks, so a cluster bootstrap is
    integer gathering instead of pandas concatenation."""

    def __init__(self, df):
        self.bow = df.bow.to_numpy(np.float64)
        self.chord = df.chord.to_numpy(np.float64)
        self.radius = df.radius.to_numpy(np.float64)
        codes, _ = pd.factorize(df.key)
        order = np.argsort(codes, kind="stable")
        self.bow, self.chord, self.radius = self.bow[order], self.chord[order], self.radius[order]
        c = codes[order]
        self.blocks = np.split(np.arange(len(c)), np.searchsorted(c, np.arange(1, c[-1] + 1)))
        self.n_img = len(self.blocks)

    def stat_cw(self, idx):
        return cw_median(self.bow[idx], self.chord[idx])

    def stat_radial(self, idx):
        r = self.radius[idx]
        o, i = idx[r >= R_OUT], idx[r < R_IN]
        if len(o) < 20 or len(i) < 20:
            return np.nan
        return cw_median(self.bow[o], self.chord[o]) - cw_median(self.bow[i], self.chord[i])


def cluster_boot(pool, which, b=B, seed=SEED):
    """Bootstrap resampling IMAGES (keys), not chains — chains within an image are dependent."""
    rng = np.random.default_rng(seed)
    stat = pool.stat_cw if which == "cw" else pool.stat_radial
    allidx = np.arange(len(pool.bow))
    est = stat(allidx)
    vals = []
    for _ in range(b):
        pick = rng.integers(0, pool.n_img, pool.n_img)
        idx = np.concatenate([pool.blocks[j] for j in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return dict(est=float(est), lo=np.nan, hi=np.nan,
                    n_img=int(pool.n_img), n_chain=int(len(pool.bow)))
    return dict(est=float(est), lo=float(np.percentile(vals, 2.5)),
                hi=float(np.percentile(vals, 97.5)),
                n_img=int(pool.n_img), n_chain=int(len(pool.bow)))


def paired_cluster_boot(dfa, dfb, which, b=B, seed=SEED):
    """Delta of a POOLED statistic between two arms measured on the SAME images (calibration
    arms are literally the same crops; apple v1/v2 are the same panos). Resampling one shared
    image set per replicate cancels the image-sampling variance that dominates the independent
    CIs, so this is the powerful comparison. Returns delta = a - b."""
    common = np.intersect1d(dfa.key.unique(), dfb.key.unique())
    if len(common) < 30:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, n_img=int(len(common)))
    a = Pool(dfa[dfa.key.isin(common)].sort_values("key"))
    b_ = Pool(dfb[dfb.key.isin(common)].sort_values("key"))
    sa = a.stat_cw if which == "cw" else a.stat_radial
    sb = b_.stat_cw if which == "cw" else b_.stat_radial
    est = sa(np.arange(len(a.bow))) - sb(np.arange(len(b_.bow)))
    rng = np.random.default_rng(seed)
    n = min(a.n_img, b_.n_img)
    vals = []
    for _ in range(b):
        pick = rng.integers(0, n, n)
        va = sa(np.concatenate([a.blocks[j] for j in pick]))
        vb = sb(np.concatenate([b_.blocks[j] for j in pick]))
        if np.isfinite(va) and np.isfinite(vb):
            vals.append(va - vb)
    if len(vals) < 20:
        return dict(est=float(est), lo=np.nan, hi=np.nan, n_img=int(n))
    return dict(est=float(est), lo=float(np.percentile(vals, 2.5)),
                hi=float(np.percentile(vals, 97.5)), n_img=int(n))


def main():
    cf = pd.read_parquet(f"{GC}/bow_chains.parquet")
    R = {"n_chains_total": int(len(cf)),
         "radial_bands": {"outer_radius_min": R_OUT, "inner_radius_max": R_IN},
         "note": "chains are qc_archetype_images.bow_metrics' own extraction "
                 "(bow_chains re-aggregation reproduces it bit-for-bit); "
                 "CIs are cluster-bootstrap over images"}

    groups = {}
    for g, s in cf.groupby("group"):
        p = Pool(s)
        groups[g] = {
            "n_images": int(s.key.nunique()), "n_chains": int(len(s)),
            "chains_per_image": float(len(s) / max(1, s.key.nunique())),
            "cw_median_bow": cluster_boot(p, "cw"),
            "radial_delta_outer_minus_inner": cluster_boot(p, "radial"),
        }
        print(f"  pooled {g}", flush=True)
    R["pooled_groups"] = groups

    # ---- calibration -> detection floor in k1 units (PAIRED: same crops at k1=0)
    floor, floor_indep = None, None
    g0 = cf[cf.group == "google_v2_fov90"]
    base = groups.get("google_v2_fov90", {}).get("radial_delta_outer_minus_inner", {})
    calib = {}
    for g in sorted([x for x in groups if x.startswith("calib_google_k1_")],
                    key=lambda x: float(x.split("_k1_")[1])):
        k1 = float(g.split("_k1_")[1])
        rd = groups[g]["radial_delta_outer_minus_inner"]
        pr = paired_cluster_boot(cf[cf.group == g], g0, "radial")
        pc = paired_cluster_boot(cf[cf.group == g], g0, "cw")
        det = bool(np.isfinite(pr["lo"]) and pr["lo"] > 0)
        sep = (np.isfinite(rd.get("lo", np.nan)) and np.isfinite(base.get("hi", np.nan))
               and rd["lo"] > base["hi"])
        calib[f"k1={k1:g}"] = {"radial_delta": rd, "paired_delta_radial": pr,
                               "paired_delta_cw_bow": pc,
                               "detected_paired": det, "separated_independent_cis": bool(sep)}
        if det and floor is None:
            floor = k1
        if sep and floor_indep is None:
            floor_indep = k1
    R["calibration"] = calib
    R["detection_floor_k1_radial_paired"] = floor
    R["detection_floor_k1_radial_independent"] = floor_indep

    # ---- paired positive control at pooled level (apple v1 -> v2, same panos)
    R["paired_apple_v2_minus_v1_pooled"] = {
        "cw_median_bow": paired_cluster_boot(cf[cf.group == "apple_v2_fov_capped"],
                                             cf[cf.group == "apple_v1_distorted"], "cw"),
        "radial_delta": paired_cluster_boot(cf[cf.group == "apple_v2_fov_capped"],
                                            cf[cf.group == "apple_v1_distorted"], "radial"),
    }

    # ---- the verdict contrast, pooled
    def cmp(a, b_):
        ra = groups[a]["radial_delta_outer_minus_inner"]
        rb = groups[b_]["radial_delta_outer_minus_inner"]
        return {"a": a, "b": b_, "a_radial_delta": ra, "b_radial_delta": rb,
                "overlap": bool(np.isfinite(ra["lo"]) and np.isfinite(rb["lo"])
                                and ra["lo"] <= rb["hi"] and rb["lo"] <= ra["hi"])}
    R["contrasts"] = {
        "corrected_apple_vs_corrected_google": cmp("apple_v2_fov_capped", "google_v2_fov90"),
        "corrected_apple_vs_v1_apple": cmp("apple_v2_fov_capped", "apple_v1_distorted"),
        "corrected_apple_vs_native_mapseq": cmp("apple_v2_fov_capped", "mapseq_v1_native"),
    }

    # ---- NULL-DIFFERENCE CONTROL for the radial statistic.
    # google fov90 and fov72 are the SAME exact gnomonic recipe on the SAME panos, differing
    # only in framing. Any gap between them is scene/framing, with zero geometric error — so it
    # is the yardstick for how much of the apple-vs-google gap needs explaining by optics.
    R["exact_recipe_null_google_fov90_minus_fov72"] = {
        "radial_delta": paired_cluster_boot(cf[cf.group == "google_v2_fov90"],
                                            cf[cf.group == "google_v2_fov72"], "radial"),
        "cw_median_bow": paired_cluster_boot(cf[cf.group == "google_v2_fov90"],
                                             cf[cf.group == "google_v2_fov72"], "cw"),
    }
    # cross-source spread among independently-clean references = the scene-driven floor
    ref = {k: groups[k]["radial_delta_outer_minus_inner"]["est"]
           for k in ("google_v2_fov90", "google_v2_fov72", "mappano_v2_fov90",
                     "mapseq_v1_native") if k in groups}
    R["scene_driven_radial_spread_across_clean_refs"] = {
        "values": ref, "range": float(max(ref.values()) - min(ref.values()))}
    json.dump(R, open(f"{QC}/v2_corrected_geometry_pooled.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "pooled_groups"}, indent=1)[:2500])
    print("\n--- pooled per group (chord-weighted median bow | radial delta outer-inner)")
    for g, s in groups.items():
        cwm, rd = s["cw_median_bow"], s["radial_delta_outer_minus_inner"]
        print(f"{g:26s} img={s['n_images']:4d} ch={s['n_chains']:6d} "
              f"({s['chains_per_image']:.1f}/img)  bow={cwm['est']:.4f} "
              f"[{cwm['lo']:.4f},{cwm['hi']:.4f}]  radial={rd['est']:+.4f} "
              f"[{rd['lo']:+.4f},{rd['hi']:+.4f}]")
    print("\n--- calibration (paired vs the same crops at k1=0)")
    for k, v in R["calibration"].items():
        pr, pc = v["paired_delta_radial"], v["paired_delta_cw_bow"]
        print(f"{k:12s} d_radial={pr['est']:+.4f} [{pr['lo']:+.4f},{pr['hi']:+.4f}] "
              f"{'DETECTED' if v['detected_paired'] else '--':9s} "
              f"d_bow={pc['est']:+.4f} [{pc['lo']:+.4f},{pc['hi']:+.4f}]")
    pa = R["paired_apple_v2_minus_v1_pooled"]
    print(f"\npaired apple v2-v1 (same panos): d_bow={pa['cw_median_bow']['est']:+.4f} "
          f"[{pa['cw_median_bow']['lo']:+.4f},{pa['cw_median_bow']['hi']:+.4f}] | "
          f"d_radial={pa['radial_delta']['est']:+.4f} "
          f"[{pa['radial_delta']['lo']:+.4f},{pa['radial_delta']['hi']:+.4f}]")
    print(f"\ndetection floor (radial, PAIRED): k1 >= {floor}")
    print(f"detection floor (radial, independent CIs): k1 >= {floor_indep}")
    print(f"wrote {QC}/v2_corrected_geometry_pooled.json")


if __name__ == "__main__":
    main()
