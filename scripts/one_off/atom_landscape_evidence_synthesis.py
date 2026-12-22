#!/usr/bin/env python
"""atom_landscape_evidence_synthesis — per-atom synthesis of the finished landscape-separation evidence arms and the
corpus prioritization index. Registration: v2/atom_landscape_evidence_synthesis_prereg.md (2026-09-23 23:22).
Characterizes; never gates; no probability of landscape content is produced.

Subcommands (from the repo root, CPU only):
  battery              known-answer cases (a)-(j) of the registration on planted tables in the input schemas
  synthesize [--out D] per-atom quantities, standings, counts, tiers, badges, caption terms -> D/atoms.parquet + html
  index [--workers N]  stage 2: per-frame tier masses over the pooled region responses -> D/corpus/
The real subcommands refuse without a CERTIFIED marker for this code sha and refuse on input identity mismatch.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, hashlib, html, json, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/home/jubooz/landscape_signatures")
OUT7 = REPO / "graph_pipeline/outputs_v2_7b"
SEP = OUT7 / "landscape_content_separation_20260923"
GLOB = OUT7 / "global_atom_landscape_20260923"
PREREG = REPO / "v2/atom_landscape_evidence_synthesis_prereg.md"
CAPTURE_TERMS = OUT7 / "env_axes/capture_terms.txt"
DEFAULT_OUT = SEP / "evidence_synthesis"
CERT = REPO / "graph_pipeline/outputs_synthetic/atom_landscape_evidence_synthesis/CERTIFIED.json"
N = 32768
SEASONS = ["DJF", "MAM", "JJA", "SON"]
FAMILIES = ["gemma4", "molmo2"]
ROUTES = ["mapillary_expansion", "mapillary_sequence"]
SOURCES = ["apple", "commons", "flickr", "google", "mapillary_expansion", "mapillary_pano", "mapillary_pano_ch", "mapillary_sequence"]
FRAMES_MIN, PLACES_MIN, SEASON_SUPPORT_MIN, BAND_PAIRS_MIN = 100, 10, 20, 20
TERM_CREATORS_MIN, TERM_IMAGES_MIN, TOP_TERMS = 3, 5, 10
F_STRATA_PREFERRED, F_PAIRS_GE30_MIN = "head_ge30", 100  # registered F rule; comparison generation only (amendment 1)
F_STRATA_POOLED, F_PAIRS_MIN, F_RULE = ("head_10_30", "head_ge30"), 50, "amended"  # amendment 1, 2026-09-24
AMEND = REPO / "v2/atom_landscape_evidence_synthesis_amendment_20260924.md"


def log(m):
    print(f"[synthesis {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def default_paths():
    """Every input as a dict so the battery can point the same loaders at planted tables."""
    return dict(
        support_dir=SEP / "geographic_replication/all_atom_support",
        scores_dir=SEP / "geographic_replication/scores",
        anchors=GLOB / "anchors/atoms.parquet",
        provider=GLOB / "anchors/diagnostic_review/different_provider_sensitivity.parquet",
        glob_atoms=GLOB / "atoms.parquet",
        glob_stats=GLOB / "statistics.npz",
        caption_support=SEP / "caption_evidence/all_atom_caption_support/support.parquet",
        context_dir=SEP / "caption_evidence/all_atom_context",
        transfer_dir=SEP / "caption_evidence/creator_transfer/production/validation",
        fixedness=SEP / "screen_fixedness/atoms.parquet",
        capture_terms=CAPTURE_TERMS,
        pooled_dir=SEP / "pooled_region_responses/parts",
    )


# ----------------------------------------------------------------------------- loaders (one row per atom each)
def load_geo(P):
    rows = {"atom": np.arange(N)}
    sup = {}
    for s in range(4):
        for c in (1, 3):
            f = Path(P["support_dir"]) / f"s{s}-c{c}-b0.parquet"
            d = pd.read_parquet(f).sort_values("atom").reset_index(drop=True)
            assert len(d) == N and (d.atom.to_numpy() == np.arange(N)).all(), f
            sup[(s, c)] = d
    ag1 = np.stack([sup[(s, 1)].agreement.to_numpy(float) for s in range(4)], 1)       # (N,4)
    ab1 = np.stack([sup[(s, 1)].endpoint_active_both.to_numpy(float) for s in range(4)], 1)
    top1 = np.stack([sup[(s, 1)].top_cell_incident_share.to_numpy(float) for s in range(4)], 1)
    ag3 = np.stack([sup[(s, 3)].agreement.to_numpy(float) for s in range(4)], 1)
    supported = ab1 >= SEASON_SUPPORT_MIN
    agS = np.where(supported, ag1, np.nan)
    rows["geo_seasons_supported"] = supported.sum(1)
    rows["geo_seasons_positive"] = ((agS > 0) & supported).sum(1)
    with np.errstate(all="ignore"):
        rows["geo_agreement_median"] = np.nanmedian(np.where(supported, ag1, np.nan), 1)
        rows["geo_agreement_c3_median"] = np.nanmedian(np.where(supported, ag3, np.nan), 1)
        rows["geo_concentration"] = np.nanmedian(np.where(supported, top1, np.nan), 1)
    nonpos_supported = ((agS <= 0) & supported).sum(1)
    rows["geo_season_specific"] = (rows["geo_seasons_positive"] == 1) & (nonpos_supported >= 2)
    for band, lo in (("5_20km", 5000.0), ("20_80km", 20000.0)):
        ag = np.full((N, 4), np.nan)
        for s in range(4):
            f = Path(P["scores_dir"]) / f"s{s}-c1-b{1 if lo == 5000.0 else 2}.parquet"
            d = pd.read_parquet(f).sort_values("atom").reset_index(drop=True)
            assert len(d) == N and float(d.band_lower_m.iloc[0]) == lo, f
            ok = d.directed_pairs.to_numpy(float) >= BAND_PAIRS_MIN
            ag[:, s] = np.where(ok, d.agreement.to_numpy(float), np.nan)
        with np.errstate(all="ignore"):
            rows[f"geo_agreement_{band}"] = np.nanmedian(ag, 1)
    return pd.DataFrame(rows)


def load_anchors(P):
    a = pd.read_parquet(P["anchors"]).sort_values("atom").reset_index(drop=True)
    assert len(a) == N
    gaps = np.stack([a[f"place_repeatability_gap_fold{i}"].to_numpy(float) for i in range(3)], 1)
    out = pd.DataFrame({"atom": a.atom.to_numpy(), "cross_source_transfer": a.stl_transfer_mean.to_numpy(float),
                        "source_gain": a.source_gain_given_stl.to_numpy(float), "stl_gain": a.stl_gain_given_source.to_numpy(float)})
    with np.errstate(all="ignore"):
        out["place_repeatability"] = np.nanmedian(gaps, 1)
    out["place_repeatability_folds_positive"] = (gaps > 0).sum(1)
    out["place_repeatability_folds_defined"] = np.isfinite(gaps).sum(1)
    p = pd.read_parquet(P["provider"]).sort_values("atom").reset_index(drop=True)
    pg = np.stack([p[f"different_provider_gap_fold{i}"].to_numpy(float) for i in range(3)], 1)
    with np.errstate(all="ignore"):
        out["provider_gap"] = np.nanmedian(pg, 1)
    return out


def load_global(P):
    g = pd.read_parquet(P["glob_atoms"]).sort_values("atom").reset_index(drop=True)
    assert len(g) == N
    z = np.load(P["glob_stats"])
    pm = z["position_mass"].astype(float); pk = z["peak_count"].astype(float); sc = z["source_count"].astype(float)
    tot = pm.sum(1); grid = pm.reshape(N, 8, 8)
    with np.errstate(all="ignore"):
        bottom = grid[:, 6:8, :].sum((1, 2)) / tot
        top = grid[:, 0:2, :].sum((1, 2)) / tot
        p = pk / np.maximum(pk.sum(1, keepdims=True), 1)
        pe = -(np.where(p > 0, p * np.log(p), 0)).sum(1) / np.log(64)
        q = sc / np.maximum(sc.sum(1, keepdims=True), 1)
        se = -(np.where(q > 0, q * np.log(q), 0)).sum(1) / np.log(len(SOURCES))
    out = pd.DataFrame({"atom": g.atom.to_numpy(), "frames_present": g.frames_present.to_numpy(np.int64),
                        "adaptive_places_present": g.adaptive_places_present.to_numpy(np.int64),
                        "n_sources_present": (sc > 0).sum(1), "source_entropy": np.where(sc.sum(1) > 0, se, np.nan),
                        "bottom_rows_share": np.where(tot > 0, bottom, np.nan), "top_rows_share": np.where(tot > 0, top, np.nan),
                        "peak_entropy": np.where(pk.sum(1) > 0, pe, np.nan),
                        "nuisance_suspect": g.nuisance_suspect.to_numpy(bool), "nuisance_var": g.nuisance_var.astype(str).to_numpy(),
                        "layout": g.layout.to_numpy(bool)})
    return out


def load_caption_support(P):
    s = pd.read_parquet(P["caption_support"])
    s = s[s.scope == "combined_mapillary"].sort_values("atom").reset_index(drop=True)
    assert len(s) == N
    return pd.DataFrame({"atom": s.atom.to_numpy(), "caption_active_images": s.active_images.to_numpy(np.int64),
                         "caption_active_creators": s.active_creators.to_numpy(np.int64),
                         "caption_active_sequences": s.active_sequences.to_numpy(np.int64)})


def capture_words(P):
    return set(w.strip().lower() for w in open(P["capture_terms"]) if w.strip())


def load_context(P, cap):
    """Top signed terms per atom per family x route from the producer's blocks (mean response), vectorized per block."""
    root = Path(P["context_dir"]); man = json.loads((root / "manifest.json").read_text()); size = int(man["block_size"])
    cols = {}
    for fam in FAMILIES:
        for route in ROUTES:
            folder = root / f"{fam}__{route}"
            with np.load(folder / "shared.npz", allow_pickle=False) as sh:
                vocab = np.asarray(sh["vocab"], str); vt = np.asarray(sh["term_variance"], float)
                t_img = np.asarray(sh["term_images"], np.int64); t_cre = np.asarray(sh["term_creators"], np.int64); C = int(sh["creators"])
            eligible = (t_cre >= TERM_CREATORS_MIN) & (t_img >= TERM_IMAGES_MIN) & (vt > 0)
            pos = [None] * N; neg = [None] * N
            for first in range(0, N, size):
                last = min(first + size, N)
                with np.load(folder / f"atoms_{first:05d}_{last:05d}.npz", allow_pickle=False) as b:
                    atoms = b["atoms"].astype(int); cov = np.asarray(b["mean_covariance"], float); vy = np.asarray(b["mean_response_variance"], float)
                    diff = np.asarray(b["on_prevalence"], float) - np.asarray(b["off_prevalence"], float)
                assert (atoms == np.arange(first, last)).all()
                ok = (C >= 2) & (vy[:, None] > 0) & eligible[None, :]
                with np.errstate(all="ignore"):
                    r = np.where(ok, cov / np.sqrt(np.maximum(vy[:, None] * vt[None, :], 1e-300)), np.nan)
                for j, a in enumerate(atoms):
                    rj = r[j]; fin = np.flatnonzero(np.isfinite(rj))
                    if fin.size == 0:
                        pos[a] = []; neg[a] = []; continue
                    order = fin[np.argsort(-rj[fin], kind="stable")]
                    p = [k for k in order[:TOP_TERMS] if rj[k] > 0]; n = [k for k in order[::-1][:TOP_TERMS] if rj[k] < 0]
                    pos[a] = [(vocab[k], float(rj[k]), float(diff[j, k]), int(t_img[k]), int(t_cre[k])) for k in p]
                    neg[a] = [(vocab[k], float(rj[k]), float(diff[j, k]), int(t_img[k]), int(t_cre[k])) for k in n]
            cols[(fam, route)] = (pos, neg)
    out = {"atom": np.arange(N)}
    for (fam, route), (pos, neg) in cols.items():
        out[f"terms_pos_{fam}_{route}"] = [json.dumps(x) for x in pos]
        out[f"terms_neg_{fam}_{route}"] = [json.dumps(x) for x in neg]
    df = pd.DataFrame(out)
    for fam in FAMILIES:
        pos, _ = cols[(fam, "mapillary_expansion")]
        share = np.full(N, np.nan)
        for a in range(N):
            if pos[a]:
                share[a] = np.mean([any(w in cap for w in t[0].lower().replace("-", " ").split()) for t in pos[a]])
        df[f"capture_term_share_{fam}"] = share
    g, m = cols[("gemma4", "mapillary_expansion")][0], cols[("molmo2", "mapillary_expansion")][0]
    ov = np.full(N, np.nan)
    for a in range(N):
        A, B = set(t[0] for t in (g[a] or [])), set(t[0] for t in (m[a] or []))
        if A or B:
            ov[a] = len(A & B) / len(A | B)
    df["family_term_overlap"] = ov
    return df


def load_transfer(P):
    d = Path(P["transfer_dir"])
    if not (d / "complete.json").exists():
        return None
    same = np.zeros(N); defined = np.zeros(N)
    for f in sorted(d.glob("*.parquet")):
        t = pd.read_parquet(f, columns=["atom", "outcomes_json"])
        for a, oj in zip(t.atom.to_numpy(), t.outcomes_json):
            for o in json.loads(oj):
                st = o.get("state")
                if st in ("same_sign", "opposite_sign", "zero"):
                    defined[a] += 1; same[a] += st == "same_sign"
    with np.errstate(all="ignore"):
        share = np.where(defined > 0, same / defined, np.nan)
    return pd.DataFrame({"atom": np.arange(N), "transfer_same_sign_share": share, "transfer_outcomes_n": defined.astype(np.int64)})


def load_fixedness(P, rule=None):
    """F arm. Amended rule (default): real - shuffled-null same-peak rate pooled over the turning strata (>= 10 deg), defined at
    >= F_PAIRS_MIN pooled pairs. The registered rule (preferred stratum at >= 100 pairs, else all pairs) stays available as a
    comparison generation only; the amendment explains why it confounds the point with support."""
    rule = rule or F_RULE
    f = Path(P["fixedness"])
    if not f.exists() or not (f.parent / "complete.json").exists():
        return None
    d = pd.read_parquet(f).sort_values("atom").reset_index(drop=True); assert len(d) == N
    g = lambda st, nm: d[f"{st}_{nm}"].to_numpy(float)
    n30 = g(F_STRATA_PREFERRED, "n_pairs_both")
    ex30 = np.where(n30 >= F_PAIRS_GE30_MIN, g(F_STRATA_PREFERRED, "same_peak_rate_real") - g(F_STRATA_PREFERRED, "same_peak_rate_null"), np.nan)
    if rule == "registered":
        pref = n30 >= F_PAIRS_GE30_MIN
        pick = lambda nm: np.where(pref, g(F_STRATA_PREFERRED, nm), g("all", nm))
        npairs = pick("n_pairs_both"); ok = npairs > 0
        ex = pick("same_peak_rate_real") - pick("same_peak_rate_null"); cex = pick("mean_cosine_real") - pick("mean_cosine_null")
        exa = pick("same_peak_rate_real") - pick("same_peak_rate_analytic")
        strat = np.where(pref, F_STRATA_PREFERRED, "all_pairs")
    else:
        ns = [g(st, "n_pairs_both") for st in F_STRATA_POOLED]; npairs = np.sum(ns, 0); ok = npairs >= F_PAIRS_MIN
        pool = lambda nm: np.sum([np.where(n > 0, n * np.nan_to_num(g(st, nm)), 0.0) for n, st in zip(ns, F_STRATA_POOLED)], 0) / np.maximum(npairs, 1)
        ex = pool("same_peak_rate_real") - pool("same_peak_rate_null"); cex = pool("mean_cosine_real") - pool("mean_cosine_null")
        exa = pool("same_peak_rate_real") - pool("same_peak_rate_analytic")
        strat = np.where(ok, "head_ge10", "undefined")
    return pd.DataFrame({"atom": np.arange(N), "screen_fixed_excess": np.where(ok, ex, np.nan), "screen_fixed_excess_analytic": np.where(ok, exa, np.nan),
                         "screen_cosine_excess": np.where(ok, cex, np.nan), "screen_fixed_pairs": npairs.astype(np.int64),
                         "screen_fixed_stratum": strat, "screen_fixed_excess_ge30": ex30, "screen_fixed_rule": rule})


# ----------------------------------------------------------------------------- rules
def pct_rank(x, mask):
    """Percentile rank (0-100) among rows where mask and x is finite; NaN elsewhere."""
    out = np.full(len(x), np.nan); ok = mask & np.isfinite(x)
    if ok.sum() == 0:
        return out
    v = x[ok]; r = pd.Series(v).rank(method="average").to_numpy()
    out[ok] = 100.0 * (r - 1) / max(len(v) - 1, 1)
    return out


def quantile(x, mask, q):
    v = x[mask & np.isfinite(x)]
    return float(np.quantile(v, q)) if v.size else np.nan


def apply_rules(df, arms):
    """Counts, tiers and badges exactly as registered. `arms` = set of optional arms present ('T','F')."""
    n = len(df); assess = (df.frames_present.to_numpy() >= FRAMES_MIN) & (df.adaptive_places_present.to_numpy() >= PLACES_MIN)
    df["assessable"] = assess
    cuts = {}
    for c in ("geo_agreement_median", "cross_source_transfer", "place_repeatability", "provider_gap", "source_gain",
              "source_entropy", "bottom_rows_share", "peak_entropy", "geo_concentration", "geo_agreement_5_20km", "geo_agreement_20_80km"):
        if c in df:
            df[f"{c}_pct"] = pct_rank(df[c].to_numpy(float), assess)
    if "F" in arms:
        df["screen_fixed_excess_pct"] = pct_rank(df.screen_fixed_excess.to_numpy(float), assess)
        cuts["screen_fixed_excess_median"] = quantile(df.screen_fixed_excess.to_numpy(float), assess, 0.5)
        cuts["screen_fixed_excess_q75"] = quantile(df.screen_fixed_excess.to_numpy(float), assess, 0.75)
    cuts["source_gain_q75"] = quantile(df.source_gain.to_numpy(float), assess, 0.75)
    cuts["source_entropy_q25"] = quantile(df.source_entropy.to_numpy(float), assess, 0.25)
    cuts["bottom_rows_share_q90"] = quantile(df.bottom_rows_share.to_numpy(float), assess, 0.90)
    f = lambda c: df[c].to_numpy(float)
    ge = lambda a, b: np.isfinite(a) & (a >= b)
    L1 = (df.geo_seasons_positive.to_numpy() >= 3) & (f("geo_agreement_median") > 0) & (f("geo_concentration") < 0.5)
    L2 = f("cross_source_transfer") > 0
    L3 = df.place_repeatability_folds_positive.to_numpy() >= 2
    L4 = f("provider_gap") > 0
    L5 = (f("screen_fixed_excess") < cuts["screen_fixed_excess_median"]) if "F" in arms else np.zeros(n, bool)
    K1 = ge(f("screen_fixed_excess"), cuts["screen_fixed_excess_q75"]) if "F" in arms else np.zeros(n, bool)
    K2 = ge(f("source_gain"), cuts["source_gain_q75"]) & ((df.n_sources_present.to_numpy() <= 2) | (f("source_entropy") <= cuts["source_entropy_q25"]))
    K3 = ge(f("bottom_rows_share"), cuts["bottom_rows_share_q90"])
    K4 = ge(f("capture_term_share_gemma4"), 0.3) & ge(f("capture_term_share_molmo2"), 0.3)
    for k, v in dict(L1=L1, L2=L2, L3=L3, L4=L4, L5=L5, K1=K1, K2=K2, K3=K3, K4=K4).items():
        df[k] = np.where(assess, v, False)
    L = df[["L1", "L2", "L3", "L4", "L5"]].sum(axis=1).to_numpy(); K = df[["K1", "K2", "K3", "K4"]].sum(axis=1).to_numpy()
    df["L_count"] = np.where(assess, L, -1); df["K_count"] = np.where(assess, K, -1)
    tier = np.where(~assess, "insufficient support",
            np.where((L >= 3) & (K <= 1), "landscape-consistent",
            np.where((K >= 2) & (L <= 2), "capture-consistent",
            np.where((L >= 3) & (K >= 2), "mixed", "weak or uncertain"))))
    df["tier"] = tier
    badges = []
    gc = f("geo_concentration"); ns = df.n_sources_present.to_numpy(); ci = df.caption_active_images.to_numpy()
    sfx = f("screen_fixed_excess") if "F" in arms else np.full(n, np.nan)
    for i in range(n):
        b = []
        if np.isfinite(gc[i]) and gc[i] >= 0.5: b.append("hotspot-driven geography")
        if bool(df.geo_season_specific.iloc[i]): b.append("season-specific geography")
        if ns[i] <= 2: b.append("single-provider")
        if ci[i] == 0: b.append("no caption support")
        if "F" not in arms or not np.isfinite(sfx[i]): b.append("screen-fixedness unmeasured")
        if "T" not in arms: b.append("transfer unmeasured")
        badges.append("; ".join(b))
    df["badges"] = badges
    return df, cuts


def synthesize_tables(P, log_fn=log, rule=None):
    parts = [load_geo(P), load_anchors(P), load_global(P), load_caption_support(P)]
    cap = capture_words(P); parts.append(load_context(P, cap))
    arms = set()
    t = load_transfer(P)
    if t is not None: parts.append(t); arms.add("T")
    fx = load_fixedness(P, rule)
    if fx is not None: parts.append(fx); arms.add("F")
    df = parts[0]
    for p in parts[1:]:
        df = df.merge(p, on="atom", how="left", validate="one_to_one")
    df, cuts = apply_rules(df, arms)
    return df, cuts, arms


# ----------------------------------------------------------------------------- battery
def _write_planted(tmp):
    """Planted tables in the exact input schemas for N atoms (defaults neutral); returns paths dict and the case map."""
    P = default_paths(); root = Path(tmp)
    for k in ("support_dir", "scores_dir", "context_dir", "transfer_dir", "pooled_dir"):
        (root / k).mkdir(parents=True, exist_ok=True)
    P.update(support_dir=root / "support_dir", scores_dir=root / "scores_dir", anchors=root / "anchors.parquet",
             provider=root / "provider.parquet", glob_atoms=root / "glob_atoms.parquet", glob_stats=root / "glob_stats.npz",
             caption_support=root / "caption_support.parquet", context_dir=root / "context_dir", transfer_dir=root / "transfer_dir",
             fixedness=root / "fixedness/atoms.parquet", capture_terms=root / "capture_terms.txt", pooled_dir=root / "pooled_dir")
    rng = np.random.default_rng(20260923)
    cases = {"dashboard": 0, "one_provider": 1, "mixed": 2, "ubiquitous": 3, "shared_equipment": 4, "hotspot": 5, "season": 6, "unsupported": 7}
    # neutral background: agreement ~ N(0, 0.01), no points anywhere
    ag = rng.normal(0, 0.01, (N, 4)); ab = np.full((N, 4), 200.0); top = np.full((N, 4), 0.05)
    ag[cases["dashboard"]] = [0.05, 0.05, 0.05, 0.05]          # geography moderate, but capture arms dominate
    ag[cases["one_provider"]] = [0.2, 0.2, 0.2, 0.2]
    ag[cases["mixed"]] = [0.3, 0.3, 0.3, 0.3]
    ag[cases["ubiquitous"]] = [0.0, 0.0, 0.0, 0.0]
    ag[cases["shared_equipment"]] = [0.001, -0.001, 0.0, 0.0]
    ag[cases["hotspot"]] = [0.4, 0.4, 0.4, 0.4]; top[cases["hotspot"]] = 0.8
    ag[cases["season"]] = [0.5, -0.01, -0.02, 0.0]
    for s in range(4):
        for c in (1, 3):
            d = pd.DataFrame({"atom": np.arange(N), "G": ag[:, s] * 1e-6, "energy_A": 1e-6, "energy_B": 1e-6, "agreement": ag[:, s],
                              "positive_mass": 1.0, "negative_mass": 0.0, "absolute_mass": 1.0, "top_center_share": top[:, s],
                              "top_cell_incident_share": top[:, s], "center_mass_concentration_index": 50.0, "endpoint_mass_concentration_index": 50.0,
                              "top_cell_index": 0, "top_cell_id": 0, "nonzero_center_cells": 100, "nonzero_incident_cells": 100,
                              "common_cells": 1000, "common_active_A": 500, "common_active_B": 500, "common_active_both": 400, "common_active_either": 600,
                              "common_observed_zero_both": 400, "endpoint_cells": 1000, "endpoint_active_A": 500, "endpoint_active_B": 500,
                              "endpoint_active_both": ab[:, s], "endpoint_active_either": 600, "endpoint_observed_zero_both": 400,
                              "season": SEASONS[s], "minimum_creators_each_half": c})
            d.to_parquet(P["support_dir"] / f"s{s}-c{c}-b0.parquet", index=False)
            for b, (lo, hi) in enumerate(((1000.0, 5000.0), (5000.0, 20000.0), (20000.0, 80000.0))):
                pd.DataFrame({"atom": np.arange(N), "G": 0.0, "energy_A": 1.0, "energy_B": 1.0, "agreement": ag[:, s] * 0.5, "season": SEASONS[s],
                              "band_lower_m": lo, "band_upper_m": hi, "minimum_creators_each_half": c, "directed_pairs": 1000, "represented_centers": 100,
                              "standing": "x"}).to_parquet(P["scores_dir"] / f"s{s}-c{c}-b{b}.parquet", index=False)
    # anchors
    tr = rng.normal(0, 0.005, N); gap = np.tile(rng.normal(0, 0.002, N)[:, None], (1, 3)); sg = rng.uniform(0.0, 0.04, N); pg = gap.copy()
    tr[cases["dashboard"]] = -0.02; gap[cases["dashboard"]] = [-0.01, -0.01, -0.01]; sg[cases["dashboard"]] = 0.5
    tr[cases["one_provider"]] = np.nan; gap[cases["one_provider"]] = [0.05, 0.06, 0.05]; pg[cases["one_provider"]] = [0.04, 0.05, 0.04]
    tr[cases["mixed"]] = 0.05; gap[cases["mixed"]] = [0.05, 0.05, 0.05]; pg[cases["mixed"]] = [0.05, 0.05, 0.05]
    tr[cases["ubiquitous"]] = 0.05; gap[cases["ubiquitous"]] = [0.05, 0.05, 0.05]; pg[cases["ubiquitous"]] = [0.05, 0.05, 0.05]
    tr[cases["shared_equipment"]] = 0.05; gap[cases["shared_equipment"]] = [0.0, 0.0, 0.0]; sg[cases["shared_equipment"]] = 0.001
    tr[cases["hotspot"]] = 0.05; tr[cases["season"]] = 0.05
    a = pd.DataFrame({"atom": np.arange(N), "stl_gain_given_source": 0.1, "source_gain_given_stl": sg, "stl_transfer_mean": tr})
    for i in range(3):
        a[f"place_repeatability_gap_fold{i}"] = gap[:, i]; a[f"supported_source_pairs_fold{i}"] = 20
    a.to_parquet(P["anchors"], index=False)
    p = pd.DataFrame({"atom": np.arange(N)})
    for i in range(3):
        p[f"different_provider_gap_fold{i}"] = pg[:, i]; p[f"different_provider_pairs_fold{i}"] = 10
    p.to_parquet(P["provider"], index=False)
    # global scan
    frames = np.full(N, 5000, np.int64); places = np.full(N, 500, np.int64)
    frames[cases["unsupported"]] = 40; places[cases["unsupported"]] = 3
    pm = rng.uniform(0.5, 1.5, (N, 64)); pk = rng.uniform(5, 15, (N, 64)); sc = rng.uniform(50, 150, (N, 8))
    for c in ("dashboard", "shared_equipment"):
        pm[cases[c]] = 0.01; pm[cases[c], 48:64] = 10.0                                    # bottom two rows
    sc[cases["dashboard"]] = 0; sc[cases["dashboard"], 7] = 800                            # one source
    sc[cases["one_provider"]] = 0; sc[cases["one_provider"], 4] = 800
    pd.DataFrame({"atom": np.arange(N), "frames_present": frames, "adaptive_places_present": places, "nuisance_suspect": False,
                  "nuisance_var": "", "layout": False}).to_parquet(P["glob_atoms"], index=False)
    np.savez(P["glob_stats"], position_mass=pm, peak_count=pk, source_count=sc, frame_count=frames)
    cs = pd.DataFrame({"atom": np.tile(np.arange(N), 3), "scope": np.repeat(["mapillary_expansion", "mapillary_sequence", "combined_mapillary"], N),
                       "active_images": 50, "active_sequences": 40, "active_creators": 20})
    cs.to_parquet(P["caption_support"], index=False)
    # caption context blocks (small vocabulary)
    vocab = np.array(sorted(["dashboard", "windshield", "wiper", "car interior", "tree", "meadow", "mountain", "lake", "road", "village"]))
    cap = {"dashboard", "windshield", "wiper", "car", "blur", "camera"}
    (Path(P["capture_terms"])).write_text("\n".join(sorted(cap)) + "\n")
    json.dump({"block_size": N, "key": "planted"}, open(P["context_dir"] / "manifest.json", "w"))
    V = len(vocab); cap_idx = np.array([i for i, t in enumerate(vocab) if t in cap])
    for fam in FAMILIES:
        for route in ROUTES:
            folder = P["context_dir"] / f"{fam}__{route}"; folder.mkdir(exist_ok=True)
            np.savez(folder / "shared.npz", vocab=vocab, term_variance=np.full(V, 0.1), term_images=np.full(V, 100), term_creators=np.full(V, 20), creators=30, sequences=100, images=1000)
            cov = rng.normal(0, 1e-4, (N, V)); vy = np.full(N, 0.01); onp = np.full((N, V), 0.1); offp = np.full((N, V), 0.1)
            for c in ("dashboard", "shared_equipment"):
                cov[cases[c]] = -1e-3; cov[cases[c], cap_idx] = 0.02
            np.savez(folder / f"atoms_{0:05d}_{N:05d}.npz", atoms=np.arange(N, dtype=np.int32), mean_covariance=cov, mean_response_variance=vy,
                     on_prevalence=onp, off_prevalence=offp)
    # fixedness (present) — written only when the case asks for it
    fx = pd.DataFrame({"atom": np.arange(N)})
    real = rng.normal(0.30, 0.02, N); null = np.full(N, 0.30)
    for c in ("dashboard", "mixed", "shared_equipment"):
        real[cases[c]] = 0.95
    real[cases["one_provider"]] = 0.24; real[cases["ubiquitous"]] = 0.24
    for st in ("all", "src_sequence", "src_expansion", "head_lt10", "head_10_30", "head_ge30", "head_unknown"):
        fx[f"{st}_n_pairs_both"] = 1000; fx[f"{st}_n_pairs_one_only"] = 100
        for nm in ("same_peak_rate", "within1_rate"):
            fx[f"{st}_{nm}_real"] = real; fx[f"{st}_{nm}_null"] = null; fx[f"{st}_{nm}_analytic"] = null
        fx[f"{st}_mean_cosine_real"] = real; fx[f"{st}_mean_cosine_null"] = null; fx[f"{st}_mean_jaccard_real"] = real; fx[f"{st}_mean_jaccard_null"] = null
    for st in ("head_10_30", "head_ge30"):
        fx.loc[cases["ubiquitous"], f"{st}_n_pairs_both"] = 10  # pooled 20 < F_PAIRS_MIN
    for st in ("all", "head_lt10"):
        fx.loc[cases["ubiquitous"], f"{st}_same_peak_rate_real"] = 0.95  # high all-pairs rate that the amended rule must ignore
    Path(P["fixedness"]).parent.mkdir(exist_ok=True); fx.to_parquet(P["fixedness"], index=False)
    json.dump({"planted": True}, open(Path(P["fixedness"]).parent / "complete.json", "w"))
    # transfer validation (present)
    rows = []
    for a in range(0, 8):
        for k in range(4):
            st = "same_sign" if (a != cases["dashboard"] or k < 1) else "opposite_sign"
            rows.append({"atom": a, "term": f"t{k}", "outcomes_json": json.dumps([{"metric": "mean_r", "discovery_sign": 1, "state": st}])})
    pd.DataFrame(rows).to_parquet(P["transfer_dir"] / "planted.parquet", index=False)
    json.dump({"planted": True}, open(P["transfer_dir"] / "complete.json", "w"))
    return P, cases


def battery():
    checks = []
    def ck(name, cond):
        checks.append((name, bool(cond))); log(f"  {'PASS' if cond else 'FAIL'} {name}")
    with tempfile.TemporaryDirectory(dir=str(REPO / "graph_pipeline/outputs_synthetic")) as tmp:
        P, cases = _write_planted(tmp)
        df, cuts, arms = synthesize_tables(P, log_fn=lambda m: None)
        t = df.set_index("atom").tier
        ck("(a) dashboard atom -> capture-consistent", t[cases["dashboard"]] == "capture-consistent")
        ck("(b) one-provider landscape -> not capture-consistent, L>=3 without transfer", t[cases["one_provider"]] == "landscape-consistent" and not df.L2[cases["one_provider"]] and df.L_count[cases["one_provider"]] >= 3)
        ck("(c) mixed atom -> mixed", t[cases["mixed"]] == "mixed")
        ck("(d) ubiquitous landscape -> landscape-consistent via non-geographic arms", t[cases["ubiquitous"]] == "landscape-consistent" and not df.L1[cases["ubiquitous"]])
        ck("(e) shared equipment -> K>=1 and never landscape-consistent", df.K_count[cases["shared_equipment"]] >= 1 and t[cases["shared_equipment"]] != "landscape-consistent")
        ck("(f) hotspot-driven -> geography point withheld + badge", (not df.L1[cases["hotspot"]]) and "hotspot-driven geography" in df.badges[cases["hotspot"]])
        ck("(g) season-specific -> badge, geography point withheld", (not df.L1[cases["season"]]) and "season-specific geography" in df.badges[cases["season"]])
        ck("(h) unsupported atom -> insufficient support", t[cases["unsupported"]] == "insufficient support" and df.L_count[cases["unsupported"]] == -1)
        ck("capture-term share computed on planted terms", df.capture_term_share_gemma4[cases["dashboard"]] >= 0.3 and df.capture_term_share_gemma4[cases["ubiquitous"]] < 0.3)
        ck("transfer share read", abs(df.transfer_same_sign_share[cases["dashboard"]] - 0.25) < 1e-9 and df.transfer_same_sign_share[cases["mixed"]] == 1.0)
        ck("arms present", arms == {"T", "F"})
        # (i) missing optional arms
        os.remove(Path(P["fixedness"]).parent / "complete.json"); os.remove(P["transfer_dir"] / "complete.json")
        df2, cuts2, arms2 = synthesize_tables(P, log_fn=lambda m: None); t2 = df2.set_index("atom").tier
        ck("(i) missing T and F -> preliminary, no F points, other points unchanged", arms2 == set() and (df2.L5 == False).all() and (df2.K1 == False).all()
           and (df2.L1.to_numpy() == df.L1.to_numpy()).all() and (df2.L2.to_numpy() == df.L2.to_numpy()).all() and "screen-fixedness unmeasured" in df2.badges[0])
        ck("(i) tiers without F: dashboard still capture-consistent, mixed atom becomes landscape-consistent (no screen evidence)",
           t2[cases["dashboard"]] == "capture-consistent" and t2[cases["mixed"]] == "landscape-consistent")
        # (j) stage-2 toy oracle
        tier_code = np.zeros(N, np.int8); tier_code[[cases["one_provider"], cases["ubiquitous"]]] = 1; tier_code[cases["dashboard"]] = 2; tier_code[cases["mixed"]] = 3
        ip = np.array([0, 3, 3, 5]); ix = np.array([cases["one_provider"], cases["dashboard"], 9, cases["mixed"], cases["ubiquitous"]], np.uint16)
        data = np.array([0.5, 0.2, 0.1, 0.4, 0.3], np.float32); obs = np.array([True, False, True])
        m = frame_masses(ip, ix, data, obs, tier_code, np.array([1, 2, 3, 4], np.int8))
        ck("(j) stage-2 masses equal the dense oracle; unobserved frame is NaN", np.allclose(m["landscape_mass"], [0.5, np.nan, 0.3], equal_nan=True)
           and np.allclose(m["capture_mass"], [0.2, np.nan, 0.0], equal_nan=True) and np.allclose(m["mixed_mass"], [0.0, np.nan, 0.4], equal_nan=True)
           and np.allclose(m["total_mass"], [0.8, np.nan, 0.7], equal_nan=True) and m["top_atoms"][0, 0] == cases["one_provider"] and m["top_atoms"][2, 0] == cases["ubiquitous"])
        c = cases["ubiquitous"]
        ck("(k) few turning pairs -> F undefined, no L5/K1, badge, other points unchanged",
           np.isnan(df.screen_fixed_excess[c]) and not df.K1[c] and not df.L5[c] and "screen-fixedness unmeasured" in df.badges[c]
           and df.L_count[c] == 3 and df.screen_fixed_stratum[c] == "undefined" and np.isfinite(df.screen_fixed_excess[cases["dashboard"]])
           and "screen-fixedness unmeasured" not in df.badges[cases["dashboard"]])
        json.dump({"planted": True}, open(Path(P["fixedness"]).parent / "complete.json", "w"))  # (i) removed the marker; F is needed here
        dfr, _, _ = synthesize_tables(P, log_fn=lambda m: None, rule="registered")
        ck("(l) registered comparison rule reproduces the old assignment (all-pairs fallback gives the K1 point)",
           bool(dfr.K1[c]) and abs(dfr.screen_fixed_excess[c] - 0.65) < 1e-9 and dfr.screen_fixed_stratum[c] == "all_pairs"
           and dfr.set_index("atom").tier[cases["dashboard"]] == "capture-consistent")
        tdir = Path(tmp) / "index_guard"; (tdir / "pooled").mkdir(parents=True); (tdir / "out").mkdir()
        np.savez(tdir / "pooled" / "toy.means.npz", indptr=np.array([0, 2, 2, 4]), indices=np.array([cases["one_provider"], cases["dashboard"], cases["ubiquitous"], cases["mixed"]]),
                 data=np.array([0.5, 0.2, 0.3, 0.4]), response_observed=np.array([True, False, True]), global_index=np.arange(3), valid_regions=np.array([64, 0, 64], np.uint8))
        tc = np.full(N, 4, np.int8); tc[[cases["one_provider"], cases["ubiquitous"]]] = 1; tc[cases["dashboard"]] = 2; tc[cases["mixed"]] = 3
        r1 = _index_part(("toy", str(tdir / "pooled"), str(tdir / "out"), tc, "sha-A"))[1]; r2 = _index_part(("toy", str(tdir / "pooled"), str(tdir / "out"), tc, "sha-A"))[1]
        r3 = _index_part(("toy", str(tdir / "pooled"), str(tdir / "out"), tc, "sha-B"))[1]
        ck("(m) stage-2 part recomputed on a changed atoms identity, skipped on the same", (r1, r2, r3) == ("done", "skip", "done")
           and json.load(open(tdir / "out" / "toy.done.json"))["atoms_sha256"] == "sha-B")
    n_pass = sum(c for _, c in checks); ok = n_pass == len(checks)
    CERT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"verdict": "PASS" if ok else "FAIL", "checks": checks, "code_sha": code_sha(), "prereg_sha256": sha256(PREREG), "amendment_sha256": sha256(AMEND),
               "when": time.strftime("%F %H:%M:%S")}, open(CERT, "w"), indent=1)
    log(f"battery {'PASS' if ok else 'FAIL'}: {n_pass}/{len(checks)} -> {CERT}")
    return ok


def require_cert():
    c = json.load(open(CERT))
    if c["verdict"] != "PASS" or c["code_sha"] != code_sha() or c["prereg_sha256"] != sha256(PREREG) or c.get("amendment_sha256") != sha256(AMEND):
        raise SystemExit("REFUSED: battery marker missing, failed, or stale for this code / registration")


# ----------------------------------------------------------------------------- synthesize
def synthesize(out, rule=None):
    require_cert(); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    P = default_paths(); t0 = time.time()
    ident = {}
    for k in ("anchors", "provider", "glob_atoms", "glob_stats", "caption_support", "capture_terms"):
        ident[k] = sha256(P[k])
    ident["support_dir_complete"] = sha256(Path(P["support_dir"]) / "complete.json")
    ident["context_complete"] = sha256(Path(P["context_dir"]) / "complete.json")
    rule = rule or F_RULE; df, cuts, arms = synthesize_tables(P, rule=rule)
    for k in ("T", "F"):
        f = Path(P["transfer_dir"]) / "complete.json" if k == "T" else Path(P["fixedness"]).parent / "complete.json"
        ident[f"{k}_complete"] = sha256(f) if f.exists() else None
    gen = ("final" if rule == "amended" else "comparison_registered_F_rule") if arms == {"T", "F"} else "preliminary"
    df.to_parquet(out / "atoms.parquet", index=False)
    tiers = df.tier.value_counts().to_dict()
    summary = {"generation": gen, "arms_present": sorted(arms), "atoms": N, "assessable": int(df.assessable.sum()), "tiers": tiers,
               "L_count_hist": {int(k): int(v) for k, v in df.L_count.value_counts().sort_index().items()},
               "K_count_hist": {int(k): int(v) for k, v in df.K_count.value_counts().sort_index().items()},
               "points": {c: int(df[c].sum()) for c in ("L1", "L2", "L3", "L4", "L5", "K1", "K2", "K3", "K4")},
               "cuts": cuts, "inputs": ident, "code_sha": code_sha(), "prereg_sha256": sha256(PREREG), "amendment_sha256": sha256(AMEND), "f_rule": rule, "seconds": round(time.time() - t0, 1),
               "when": time.strftime("%F %H:%M:%S")}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    write_html(df, summary, out / "index.html")
    json.dump({"complete": True, "generation": gen, "atoms_sha256": sha256(out / "atoms.parquet"), "summary_sha256": sha256(out / "summary.json"),
               "code_sha": code_sha()}, open(out / "complete.json", "w"), indent=1)
    log(f"{gen} generation: assessable {summary['assessable']:,}; tiers {tiers}; {summary['seconds']} s -> {out}")
    return df, summary


def write_html(df, summary, path):
    cols = ["atom", "tier", "L_count", "K_count", "frames_present", "adaptive_places_present", "n_sources_present", "geo_seasons_positive",
            "geo_agreement_median", "geo_concentration", "cross_source_transfer", "place_repeatability", "provider_gap", "source_gain",
            "bottom_rows_share", "capture_term_share_gemma4", "capture_term_share_molmo2"]
    if "screen_fixed_excess" in df: cols += ["screen_fixed_excess", "screen_fixed_pairs"]
    if "transfer_same_sign_share" in df: cols.append("transfer_same_sign_share")
    cols += ["badges"]
    def terms(a, fam):
        try:
            t = json.loads(df[f"terms_pos_{fam}_mapillary_expansion"].iloc[a])
        except Exception:
            t = []
        return " · ".join(f"{html.escape(x[0])} ({x[1]:+.2f})" for x in t[:6])
    rows = []
    for i in range(len(df)):
        r = df.iloc[i]; cells = []
        for c in cols:
            v = r[c]; cells.append(html.escape(f"{v:.3f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if isinstance(v, (float, np.floating)) else str(v))))
        cells.append(terms(i, "gemma4")); cells.append(terms(i, "molmo2"))
        a = int(r["atom"]); cells.append(f'<a href="../../global_atom_landscape_20260923/review/pages/{a // 64:04d}.html#a{a}">photos</a>')
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th onclick=\"sortBy({i})\">{html.escape(c)}</th>" for i, c in enumerate(cols + ["gemma4 terms (+)", "molmo2 terms (+)", "photographs"]))
    doc = f"""<!doctype html><meta charset="utf-8"><title>Per-atom landscape-evidence synthesis</title>
<style>body{{font:13px system-ui;margin:16px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:2px 5px;white-space:nowrap}}th{{cursor:pointer;background:#eee;position:sticky;top:0}}</style>
<h1>Per-atom landscape-evidence synthesis ({summary['generation']} generation; arms present: {', '.join(summary['arms_present']) or 'none'})</h1>
<p>Registration v2/atom_landscape_evidence_synthesis_prereg.md. Tiers are descriptive relative standings, not probabilities of landscape content; every component is a column. Tier counts: {html.escape(json.dumps(summary['tiers']))}. Assessable atoms: {summary['assessable']:,} of {N:,}. Cut-offs: {html.escape(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary['cuts'].items()}))}. Caption terms are measured words (creator-weighted association on the 13,374-photo Mapillary cohort), verbatim, not names.</p>
<input id="q" placeholder="filter (tier, badge, term…)" oninput="filt()" style="width:40em"> <span id="n"></span>
<table id="t"><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<script>
const tb=document.querySelector('#t tbody');const all=[...tb.rows];document.getElementById('n').textContent=all.length+' rows';
function filt(){{const q=document.getElementById('q').value.toLowerCase();let n=0;for(const r of all){{const s=r.textContent.toLowerCase().includes(q);r.style.display=s?'':'none';n+=s}};document.getElementById('n').textContent=n+' rows'}}
function sortBy(i){{const rows=[...tb.rows];const num=rows.every(r=>r.cells[i].textContent===''||!isNaN(parseFloat(r.cells[i].textContent)));rows.sort((a,b)=>{{const x=a.cells[i].textContent,y=b.cells[i].textContent;return num?(parseFloat(y)||-1e9)-(parseFloat(x)||-1e9):x.localeCompare(y)}});for(const r of rows)tb.appendChild(r)}}
</script>"""
    Path(path).write_text(doc)


# ----------------------------------------------------------------------------- stage 2: corpus index
def frame_masses(indptr, indices, data, observed, tier_code, codes):
    """Per-frame sums of `data` over atoms of each tier (codes: landscape=1, capture=2, mixed=3, other=4 inside `tier_code`);
    unobserved frames -> NaN. Returns dict with masses (float64, n) and the 3 strongest landscape atoms (uint16, n x 3; 65535 = none)."""
    n = len(indptr) - 1
    tc = tier_code[indices]
    rowid = np.repeat(np.arange(n), np.diff(indptr))
    out = {}
    for name, code in (("landscape_mass", 1), ("capture_mass", 2), ("mixed_mass", 3)):
        out[name] = np.bincount(rowid, weights=np.where(tc == code, data, 0.0), minlength=n).astype(np.float64)
    out["total_mass"] = np.bincount(rowid, weights=data, minlength=n).astype(np.float64)
    top = np.full((n, 3), 65535, np.uint16); topv = np.zeros((n, 3), np.float32)
    lm = tc == 1
    if lm.any():
        r = rowid[lm]; a = indices[lm]; v = data[lm]
        order = np.lexsort((-v, r)); r, a, v = r[order], a[order], v[order]
        first = np.searchsorted(r, np.arange(n)); last = np.searchsorted(r, np.arange(n), side="right")
        for k in range(3):
            pos = first + k; ok = pos < last
            top[ok, k] = a[pos[ok]]; topv[ok, k] = v[pos[ok]]
    for k in out:
        out[k][~observed] = np.nan
    out["top_atoms"] = top; out["top_values"] = topv
    return out


def _index_part(args):
    stem, pooled_dir, out_dir, tier_code, asha = args
    dst = Path(out_dir) / f"{stem}.npz"; dj = Path(out_dir) / f"{stem}.done.json"
    if dj.exists() and dst.exists() and json.load(open(dj)).get("atoms_sha256") == asha:
        return stem, "skip"
    with np.load(Path(pooled_dir) / f"{stem}.means.npz", allow_pickle=False) as z:
        ip = z["indptr"].astype(np.int64); ix = z["indices"].astype(np.int64); d = z["data"].astype(np.float64)
        obs = z["response_observed"].astype(bool); gi = z["global_index"].astype(np.int64); vr = z["valid_regions"].astype(np.uint8)
    m = frame_masses(ip, ix, d, obs, tier_code, None)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, global_index=gi, valid_regions=vr, response_observed=obs, landscape_mass=m["landscape_mass"].astype(np.float32),
             capture_mass=m["capture_mass"].astype(np.float32), mixed_mass=m["mixed_mass"].astype(np.float32), total_mass=m["total_mass"].astype(np.float32),
             top_atoms=m["top_atoms"], top_values=m["top_values"])
    os.replace(tmp, dst)
    json.dump({"stem": stem, "frames": int(len(gi)), "sha256": sha256(dst), "atoms_sha256": asha}, open(dj, "w"))
    return stem, "done"


def index(out, workers):
    require_cert(); out = Path(out); atoms = pd.read_parquet(out / "atoms.parquet")
    assert json.load(open(out / "complete.json"))["complete"]
    tier_code = np.full(N, 4, np.int8)
    tier_code[atoms.tier.to_numpy() == "landscape-consistent"] = 1
    tier_code[atoms.tier.to_numpy() == "capture-consistent"] = 2
    tier_code[atoms.tier.to_numpy() == "mixed"] = 3
    asha = sha256(out / "atoms.parquet")
    cdir = out / "corpus"; cdir.mkdir(exist_ok=True)
    P = default_paths(); stems = sorted(p.name[:-len(".means.npz")] for p in Path(P["pooled_dir"]).glob("*.means.npz"))
    assert len(stems) == 2028, len(stems)
    t0 = time.time(); done = 0
    from multiprocessing import Pool
    with Pool(workers) as pool:
        for stem, st in pool.imap_unordered(_index_part, [(s, str(P["pooled_dir"]), str(cdir), tier_code, asha) for s in stems], chunksize=4):
            done += 1
            if done % 100 == 0:
                log(f"corpus index {done}/{len(stems)} ({time.time() - t0:.0f} s)")
    # places + selection shift
    place = np.load(GLOB / "place.npy"); source = np.load(GLOB / "source.npy"); stl = np.load(GLOB / "stl.npy")
    lm = np.full(len(place), np.nan, np.float32); tm = np.full(len(place), np.nan, np.float32)
    for s in stems:
        with np.load(cdir / f"{s}.npz", allow_pickle=False) as z:
            gi = z["global_index"]; lm[gi] = z["landscape_mass"]; tm[gi] = z["total_mass"]
    with np.errstate(all="ignore"):
        share = np.where(tm > 0, lm / tm, np.nan)
    ok = np.isfinite(share)
    pl = pd.DataFrame({"place_index": place[ok], "landscape_mass": lm[ok], "total_mass": tm[ok], "landscape_share": share[ok]})
    agg = pl.groupby("place_index").agg(frames=("landscape_share", "size"), landscape_mass=("landscape_mass", "mean"),
                                        total_mass=("total_mass", "mean"), landscape_share=("landscape_share", "mean")).reset_index()
    agg["cell_id"] = np.load(GLOB / "place_ids.npy")[agg.place_index.to_numpy()]
    agg.to_parquet(cdir / "places.parquet", index=False)
    q90 = float(np.nanquantile(share[ok], 0.9)); topd = ok & (share >= q90)
    shift = {"landscape_share_q90": q90, "frames_with_share": int(ok.sum()),
             "source_share_population": {SOURCES[i]: float((source[ok] == i).mean()) for i in range(len(SOURCES))},
             "source_share_top_decile": {SOURCES[i]: float((source[topd] == i).mean()) for i in range(len(SOURCES))},
             "stl_share_population": {int(k): float(v) for k, v in zip(*np.unique(stl[ok], return_counts=True)) for v in [v / ok.sum()]},
             "stl_share_top_decile": {int(k): float(v) for k, v in zip(*np.unique(stl[topd], return_counts=True)) for v in [v / max(topd.sum(), 1)]}}
    json.dump(shift, open(cdir / "selection_shift.json", "w"), indent=1)
    json.dump({"complete": True, "shards": len(stems), "frames_with_share": int(ok.sum()), "atoms_sha256": sha256(out / "atoms.parquet"),
               "code_sha": code_sha(), "seconds": round(time.time() - t0, 1)}, open(cdir / "complete.json", "w"), indent=1)
    log(f"corpus index done: {ok.sum():,} frames with a defined share; q90 landscape share {q90:.3f}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery")
    s = sub.add_parser("synthesize"); s.add_argument("--out", default=str(DEFAULT_OUT)); s.add_argument("--f-rule", default=F_RULE, choices=["amended", "registered"])
    s = sub.add_parser("index"); s.add_argument("--out", default=str(DEFAULT_OUT)); s.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "battery":
        sys.exit(0 if battery() else 1)
    elif a.cmd == "synthesize":
        synthesize(a.out, a.f_rule)
    else:
        index(a.out, a.workers)
