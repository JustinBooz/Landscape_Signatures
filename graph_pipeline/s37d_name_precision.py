#!/usr/bin/env python
"""s37d_name_precision — PRECISION of channel-B ranked terms and of s37c crop terms on the region-crop captions (user
2026-09-17 "measure the name precision"; prereg `v2/region_crop_captions_prereg.md` §5). Descriptive: nothing here
certifies a name.

Corrected 2026-09-21 with the s37c fix (user: "fix it. that includes filtering/correcting the analysis to discard
generic/junk/capture-nuissance terms"; results_1_audit F30):
  channel_b_ranking  the top-10 ranked_terms of atom_terms_channel_b.parquet through s37c.load_channel_b_ranking (rank
            only, identity-checked against the store config; the F20-withdrawn `_validation` file is refused); the lead
            is ranked_terms[0]; no `validated` filter (it read the withdrawn file before 2026-09-21; 'source2' renamed).
  crop terms, NON-CIRCULAR  s37c's {f}_top_half0 terms are measured on the atom's half-1 crops and {f}_top_half1 terms on
            the half-0 crops (capture-sequence halves); both directions and their mean are reported. (Before 2026-09-21
            the union validated terms were measured on the same crops that selected them.)
  families  molmo2 and gemma4 separately; union only on crops with a valid caption in both. Caption validity is s37c's
            (registered refusal classes and JSON-only captions excluded per the approval); the user-approved discard
            list is removed from the crop term sets before matching.
  precision(a, t) = share of the atom's valid crops whose caption terms contain t under name_match.term_match (imported
            unchanged) through a word -> vocabulary-term inverted index (vectorised; identical semantics to
            name_match.contains, battery S37D-4); base = the same over the valid control crops MINUS the atom's own crops
            ((hits + 1/2) / (n + 1)); lift = precision / base; Wilson 95 % intervals for precision and base, lift interval
            from their bounds. `precise` = n >= 30, precision >= 0.30, lift >= 3.0 (registered; a description only).
  derangement band  the precision of 50 random other core atoms' channel-B leaders on this atom's crops; band_q95 and
            above_band. Headline per family: the share of atoms whose leading channel-B term is above its band.
  set aside (2026-09-21 evening)  every row also carries what the approved discard changed: n_matched_cols_set_aside,
            set_aside_terms / set_aside_reasons (criteria from the candidates file), precision / lift / precise measured
            WITH those columns (precision_incl_set_aside ...), and changed_by_set_aside, so a discard is visible wherever it
            changes a result (before, a discarded match silently gave precision 0).
  battery   S37D-2 gates the share of null half-0 top terms with lift >= LIFT_MIN on the OTHER half against a bound, with
            the same statistic on the SAME half as a positive control that must exceed it (the old gate on `precise`
            passed identically either way); S37D-6 runs the measured long-tail spectrum with same-sequence pairs at the
            registered 2 % -> 30 % lift (s37c's sequence units and exact-score half ranking).
Refuses unless its battery passed for this code sha (which includes s37c's), TARGETED_CAPTIONS_DONE exists, and the s37c
marker is schema 3 (s37c.MARKER_SCHEMA) with code / cache / channel-B / approval shas equal to the current inputs. Writes
name_precision.parquet, name_precision_report.md, name_precision_meta.json and NAME_PRECISION_DONE.marker (JSON). CPU.
Usage (from graph_pipeline/): python s37d_name_precision.py battery | run
"""
from __future__ import annotations
import os
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"

import collections   # noqa: E402
import hashlib       # noqa: E402
import json          # noqa: E402
import time          # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s37c_region_crop_terms as C                     # noqa: E402  (validity, presence, channel-B loader, effect)
from name_match import contains, term_match, words     # noqa: E402  (the ONE containment rule, unchanged)

STORE = C.STORE
OUT = os.path.join(STORE, "terms")
PREC_MIN, LIFT_MIN, MIN_CROPS = 0.30, 3.0, 30
N_BAND, SEED_D, K_NAMES = 50, 20260917, 10
FAMILIES = C.FAMILIES
BATTERY = os.path.join(OUT, "s37d_battery.json")
MARKER = os.path.join(OUT, "NAME_PRECISION_DONE.marker")
S37C_MARKER = os.path.join(OUT, "REGION_CROP_TERMS_DONE.marker")


def log(m):
    print(f"[s37d {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read() + C.code_sha().encode()).hexdigest()


# ------------------------------------------------------------------------------------------ vectorised containment
class Matcher:
    """Vocabulary columns u with name_match.term_match(name, u): candidates from the postings of the name's words (any
    u in a subset relation with the name shares at least one word), then term_match itself decides."""

    def __init__(self, voc):
        self.voc = list(voc); self.tid = {u: j for j, u in enumerate(self.voc)}
        post = collections.defaultdict(list)
        for j, u in enumerate(self.voc):
            for w in words(u):
                post[w].append(j)
        self.post = {w: np.asarray(v, np.int64) for w, v in post.items()}
        self.cache = {}

    def cols(self, t):
        if t not in self.cache:
            tw = words(t)
            if not tw:
                c = [self.tid[t]] if t in self.tid else []
            else:
                cand = np.unique(np.concatenate([self.post.get(w, np.zeros(0, np.int64)) for w in tw]))
                c = [int(j) for j in cand if term_match(t, self.voc[j])]
                if t in self.tid and self.tid[t] not in c:
                    c.append(self.tid[t])
            self.cache[t] = np.asarray(sorted(c), np.int64)
        return self.cache[t]


def measure(P_csc, keep, matcher, n_crops, ctrl_idx, requests, own_ctrl):
    """requests: list of (atom, term, crops). Per request: k (crops carrying the term through KEPT vocabulary columns), n,
    the control base with the atom's own crops removed (hits, n_base), the same k and hits counted with the matched
    columns the approved discard set aside, and those set-aside column ids. One presence mask per distinct term."""
    by = collections.defaultdict(list)
    for i, (_, t, _) in enumerate(requests):
        by[t].append(i)
    out = [None] * len(requests); n_ctrl = len(ctrl_idx)

    def mask_of(cols):
        m = np.zeros(n_crops, bool)
        if len(cols):
            m[np.unique(P_csc[:, cols].indices)] = True
        return m
    for t, ids in by.items():
        cols_all = matcher.cols(t)
        kept = cols_all[keep[cols_all]] if len(cols_all) else cols_all
        aside = cols_all[~keep[cols_all]] if len(cols_all) else cols_all
        mask = mask_of(kept); mask_all = mask_of(cols_all) if len(aside) else mask
        hc = int(mask[ctrl_idx].sum()); hc_all = int(mask_all[ctrl_idx].sum())
        for i in ids:
            a, _, cr = requests[i]
            own = own_ctrl.get(a, np.zeros(0, np.int64))
            ho = int(mask[own].sum()); ho_all = int(mask_all[own].sum())
            out[i] = (int(mask[cr].sum()), int(len(cr)), hc - ho, n_ctrl - len(own), int(mask_all[cr].sum()), hc_all - ho_all,
                      aside.tolist())
    return out


def describe(k, n, hb, nb):
    p = k / n if n else float("nan"); base = (hb + 0.5) / (nb + 1.0)
    plo, phi = C.wilson(k, n); blo, bhi = C.wilson(hb, nb)
    floor = 0.5 / (nb + 1.0)
    lift = p / base if n else float("nan")
    return {"n_crops": n, "precision": p, "precision_lo": plo, "precision_hi": phi, "base": base, "base_lo": blo, "base_hi": bhi,
            "lift": lift, "lift_lo": (plo / bhi) if (n and bhi > 0) else float("nan"), "lift_hi": (phi / max(blo, floor)) if n else float("nan"),
            "precise": bool(n >= MIN_CROPS and p >= PREC_MIN and lift >= LIFT_MIN)}


def band_atoms(atoms_with_lead, at, k=N_BAND):
    others = [x for x in atoms_with_lead if x != at]
    if not others:
        return []
    jj = np.random.default_rng([SEED_D, int(at)]).choice(len(others), min(k, len(others)), replace=False)
    return [others[j] for j in jj]


def family_tables(fam, P, valid, keep, is_control, seq_half, voc, matcher, atom_crops, names2, half_tops, reasons=None):
    """All precision rows of one family: channel-B ranked terms (with the derangement band for the lead) and the
    non-circular crop-term directions. atom_crops: {atom: all ON crop indices}; half_tops: {atom: (top0, top1)};
    reasons: {set-aside term: criteria} from the approval (load_approval, i.e. the candidates file)."""
    reasons = reasons or {}
    P_csc = P.tocsc(); n = P.shape[0]
    ctrl_idx = np.flatnonzero(valid & is_control)
    crops = {a: c[valid[c]] for a, c in atom_crops.items()}
    own = {a: c[is_control[c]] for a, c in crops.items()}
    lead = {a: t[0] for a, t in names2.items() if t}
    with_lead = sorted(a for a in lead if a in crops)
    reqs, meta = [], []
    for a in sorted(crops):
        cr = crops[a]
        for r_, t in enumerate(names2.get(a, [])[:K_NAMES]):
            reqs.append((a, t, cr)); meta.append((a, "channel_b_ranking", t, r_))
        for j, b in enumerate(band_atoms(with_lead, a)):
            reqs.append((a, lead[b], cr)); meta.append((a, "band", lead[b], j))
        for h in (0, 1):
            other = cr[seq_half[cr] == 1 - h]
            for r_, t in enumerate((half_tops.get(a, ([], []))[h])[:K_NAMES]):
                reqs.append((a, t, other)); meta.append((a, f"crop_terms_half{h}_on_half{1 - h}", t, r_))
    res = measure(P_csc, keep, matcher, n, ctrl_idx, reqs, own)
    rows, band = [], collections.defaultdict(list)
    for (a, src, t, r_), (k, nn, hb, nb, k_all, hb_all, aside) in zip(meta, res):
        if src == "band":
            band[a].append(k / nn if nn else np.nan); continue
        d0 = describe(k, nn, hb, nb); d1 = describe(k_all, nn, hb_all, nb)
        rows.append({"atom": int(a), "family": fam, "source": src, "term": t, "rank": int(r_), **d0,
                     "n_matched_cols_set_aside": len(aside), "set_aside_terms": [voc[j] for j in aside],
                     "set_aside_reasons": [reasons.get(voc[j], "") for j in aside],
                     "precision_incl_set_aside": d1["precision"], "lift_incl_set_aside": d1["lift"],
                     "precise_incl_set_aside": d1["precise"],
                     "changed_by_set_aside": bool(len(aside) and (d1["precise"] != d0["precise"] or k_all != k or hb_all != hb))})
    df = pd.DataFrame(rows)
    if len(df):
        df["is_lead"] = (df.source == "channel_b_ranking") & (df["rank"] == 0)
        q95 = {a: float(np.nanquantile(v, 0.95)) if np.isfinite(v).any() else np.nan for a, v in band.items()}
        df["band_q95"] = np.where(df.is_lead, df.atom.map(q95), np.nan)
        df["band_n"] = np.where(df.is_lead, df.atom.map(lambda a: len(band.get(a, []))), 0)
        df["above_band"] = df.is_lead & (df.precision > df.band_q95)
    return df


def summarise(df, fam):
    d = df[df.family == fam]
    lead = d[d.is_lead & (d.n_crops >= MIN_CROPS)]
    cb = d[d.source == "channel_b_ranking"]
    s = {"atoms": int(d.atom.nunique()), "atoms_powered_lead": int(len(lead))}
    ab = int(lead.above_band.sum()); lo, hi = C.wilson(ab, len(lead))
    s["lead_above_band"] = {"n": ab, "share": ab / len(lead) if len(lead) else None, "wilson95": [lo, hi]}
    s["lead_precise_share"] = float(lead.precise.mean()) if len(lead) else None
    s["atoms_with_any_precise_channel_b_term"] = int(cb.groupby("atom").precise.any().sum()) if len(cb) else 0
    s["rows_changed_by_set_aside"] = int(d.changed_by_set_aside.sum()) if len(d) else 0
    s["channel_b_rows_precise_only_with_set_aside"] = int((cb.precise_incl_set_aside & ~cb.precise).sum()) if len(cb) else 0
    s["channel_b_precision_median"] = float(cb.precision.median()) if len(cb) else None
    dirs = {}
    for src in ("crop_terms_half0_on_half1", "crop_terms_half1_on_half0"):
        x = d[d.source == src]
        dirs[src] = {"terms": int(len(x)), "precise_share": float(x.precise.mean()) if len(x) else None,
                     "precision_median": float(x.precision.median()) if len(x) else None}
    ps = [v["precise_share"] for v in dirs.values() if v["precise_share"] is not None]
    dirs["mean_precise_share"] = float(np.mean(ps)) if ps else None
    s["crop_terms_non_circular"] = dirs
    return s


# ------------------------------------------------------------------------------------------ battery
def _arm_source2():
    """S37D-1."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="s37d_battery_") as root:
        over, tr = C._battery_store(root)
        p = C.store_paths(**dict(over))
        chb = C.load_channel_b_ranking(over["chb_ranking"], over["chb_meta"], p["select_report"])
        refused = C._refuses(lambda: C.load_channel_b_ranking(over["chb_ranking"].replace(".parquet", "_validation.parquet"), over["chb_meta"], p["select_report"]))
        full = pd.read_parquet(over["chb_ranking"])
        lead_ok = all(chb["terms"][int(a)][0] == list(rt)[0] for a, rt in zip(full.atom, full.ranked_terms))
        every = set(chb["terms"]) == set(int(a) for a in full.atom)
    res = {"refuses_validation": bool(refused), "lead_is_ranked_terms_0": bool(lead_ok), "no_validated_filter": bool(every)}
    return {"S37D-1": res}, {"S37D-1_refuses_validation_file": bool(refused), "S37D-1_lead_is_rank0": bool(lead_ok),
                             "S37D-1_no_validated_filter": bool(every)}


NULL_LIFT_SHARE_MAX = 0.20   # S37D-2 bound, set before the arm was run: for a null term of control rate b the other-half
                             # chance of a lift >= 3 is ~ P(Bin(50, b) >= 3 b 50): ~5 % at b = 1e-3, ~9 % at 1e-2, ~1 % at 5e-2


def _arm_noncircular():
    """S37D-2: tops chosen on half 0 (s37c's rule) measured on half 1. Gate: the share of null half-0 top terms with lift
    >= LIFT_MIN on the OTHER half is <= NULL_LIFT_SHARE_MAX; positive control: the same share on the SAME half (the
    circular measurement of the pre-2026-09-21 instrument) exceeds the bound, so the gate can tell the two apart."""
    from scipy import sparse
    rng = np.random.default_rng([SEED_D, 2])
    V, n_ctrl, n_on = 300, 2000, 100
    base = np.clip(rng.gamma(0.5, 0.06, V), 1e-3, 0.45)
    voc = [f"t{i}" for i in range(V)]
    ctrl = (rng.random((n_ctrl, V)) < base[None, :])
    blocks, kinds = [ctrl], []
    off = np.arange(n_ctrl)
    for i in range(260):
        kind = "null" if i < 200 else "planted"
        r = base.copy(); pl = None
        if kind == "planted":
            pl = int(rng.choice(np.flatnonzero((base > 0.01) & (base < 0.04)))); r[pl] = 0.5
        blocks.append(rng.random((n_on, V)) < r[None, :]); kinds.append((kind, pl))
    X = sparse.csr_matrix(np.vstack(blocks).astype(np.uint8))
    halves = np.r_[np.zeros(n_ctrl, np.int8), np.tile(np.r_[np.zeros(50, np.int8), np.ones(50, np.int8)], 260)]
    keep = np.ones(V, bool)
    atom_crops, half_tops = {}, {}
    for i in range(260):
        on = np.arange(n_ctrl + i * n_on, n_ctrl + (i + 1) * n_on)
        atom_crops[i] = on
        t0 = C._top_half(X, on, off, keep, halves, 0)
        half_tops[i] = ([voc[j] for j in t0], [])
    valid = np.ones(X.shape[0], bool); is_ctrl = np.r_[np.ones(n_ctrl, bool), np.zeros(X.shape[0] - n_ctrl, bool)]
    df = family_tables("f", X, valid, keep, is_ctrl, halves, voc, Matcher(voc), atom_crops, {}, half_tops)
    d = df[df.source == "crop_terms_half0_on_half1"]
    dn = d[d.atom < 200]
    other_share = float((dn.lift >= LIFT_MIN).mean())
    null_any = float(dn.groupby("atom").precise.any().reindex(range(200), fill_value=False).mean())
    pl = [bool(((d.atom == i) & (d.term == voc[kinds[i][1]]) & d.precise).any()) for i in range(200, 260)]
    same = []
    for i in range(200):
        on = atom_crops[i]; h0 = on[halves[on] == 0]
        for t in half_tops[i][0]:
            j = int(t[1:])
            same.append(describe(int(X[h0, j].sum()), len(h0), int(X[off, j].sum()), n_ctrl)["lift"] >= LIFT_MIN)
    same_share = float(np.mean(same))
    res = {"null_top_terms": int(len(dn)), "null_share_lift_ge_3_on_OTHER_half": other_share,
           "null_share_lift_ge_3_on_SAME_half_positive_control": same_share, "bound": NULL_LIFT_SHARE_MAX,
           "null_median_lift_other_half": float(dn.lift.median()), "null_atoms_with_precise_term_on_other_half_informational": null_any,
           "planted_precise_on_other_half": float(np.mean(pl))}
    return {"S37D-2": res}, {"S37D-2_null_lift_share_other_half_le_bound": other_share <= NULL_LIFT_SHARE_MAX,
                             "S37D-2_same_half_exceeds_bound_positive_control": same_share > NULL_LIFT_SHARE_MAX,
                             "S37D-2_planted_precise_on_other_half_ge_95pct": float(np.mean(pl)) >= 0.95}


def _arm_longtail():
    """S37D-6: the measured long-tail spectrum with same-sequence pairs (s37c._pairs_world, 40 atoms with three terms at
    the registered 2 % -> 30 % lift), tops from s37c's sequence units and exact-score half ranking, measured by s37d on
    the other half. Gate: in each direction >= 95 % of atoms carry a planted term with lift >= LIFT_MIN on the other half.
    Informational: the same with the old delta_lo95 ranking."""
    Wp = C._pairs_world(n_null=0, n_plant=40); prep = Wp["prep"]
    C.set_ctx(prep, C.B_PERM, main_only=True)
    P = prep.P["gemma4"]; keep = prep.keep["gemma4"]; V = Wp["V"]
    voc = [f"w{i}" for i in range(V)]
    atom_crops, tops, old = {}, {}, {}
    for i in range(len(Wp["planted"])):
        on_all = Wp["on_by"][("plant", i)]
        _, on_u, off_u, _ = C.test_units("gemma4", on_all)
        atom_crops[i] = on_all
        tops[i] = tuple([voc[j] for j in C._top_half(P, on_u, off_u, keep, prep.seq_half, h, prep.strata)] for h in (0, 1))
        old[i] = tuple([voc[j] for j in C._old_top_half(P, on_u, off_u, keep, prep.seq_half, h)] for h in (0, 1))
    m = Matcher(voc)
    out = {}
    for tag, ht in (("exact_score", tops), ("old_delta_lo95_informational", old)):
        df = family_tables("gemma4", P, prep.valid["gemma4"], keep, prep.is_control, prep.seq_half, voc, m, atom_crops, {}, ht)
        for src in ("crop_terms_half0_on_half1", "crop_terms_half1_on_half0"):
            d = df[df.source == src]
            hit = [bool(((d.atom == i) & d.term.isin([voc[j] for j in Wp["planted"][i]]) & (d.lift >= LIFT_MIN)).any())
                   for i in range(len(Wp["planted"]))]
            out[f"{tag}:{src}"] = float(np.mean(hit))
    res = {"atoms": len(Wp["planted"]), "planted_with_lift_ge_3_on_other_half": out}
    return {"S37D-6": res}, {"S37D-6_longtail_planted_reproduced_ge_95pct_both_directions":
                             min(out["exact_score:crop_terms_half0_on_half1"], out["exact_score:crop_terms_half1_on_half0"]) >= 0.95}


def _arm_families():
    """S37D-3: per-family separation, garbage exclusion and the control base without the atom's own crops, on the s37c
    synthetic store (the S37C-9 / S37C-10 fixtures)."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="s37d_battery_") as root:
        over, tr = C._battery_store(root)
        p = C.store_paths(**dict(over))
        prep = C.prepare(p, list(FAMILIES), floor=1)
        m = Matcher(prep.voc)
        atoms = [101, 102, 103, 104, 105, 106]
        on = C.atom_on_lists(prep, atoms)
        names2 = {104: ["shelter", "sorry"], 102: ["wooden fence"]}
        out = {}
        for f in prep.fams_all:
            out[f] = family_tables(f, prep.P[f], prep.valid[f], prep.keep[f], prep.is_control, prep.seq_half, prep.voc, m,
                                   {a: on[a] for a in (102, 104)}, names2, {}).set_index(["atom", "term"])
        sh = {f: float(out[f].loc[(104, "shelter"), "precision"]) for f in out}
        sep = sh["gemma4"] > 0.3 and sh["molmo2"] == 0.0 and sh["union"] > 0.0
        junk = "sorry" not in m.tid and all(float(out[f].loc[(104, "sorry"), "precision"]) == 0.0 for f in out)
        junk = junk and all(out[f].loc[(104, "sorry"), "base"] == 0.5 / (int((prep.valid[f] & prep.is_control).sum()) + 1) for f in out)
        # control base without the atom's own crops: atom 102 holds 3 controls that carry its planted term
        f = "gemma4"; cols = m.cols("wooden fence"); cols = cols[prep.keep[f][cols]]
        mask = np.zeros(prep.n, bool); mask[np.unique(prep.P[f].tocsc()[:, cols].indices)] = True
        ctrl = np.flatnonzero(prep.valid[f] & prep.is_control); ownc = [c for c in on[102] if prep.valid[f][c] and prep.is_control[c]]
        hits_own = int(mask[ownc].sum())
        want = (int(mask[ctrl].sum()) - hits_own + 0.5) / (len(ctrl) - len(ownc) + 1.0)
        base_ok = hits_own > 0 and abs(float(out[f].loc[(102, "wooden fence"), "base"]) - want) < 1e-12
        # a channel-B term matched only through a set-aside column: precision 0 kept, visible with the reasons
        vis = {}
        for f in prep.fams_all:
            rs = {t: "+".join(c) for t, c in prep.approval["discard"].get(f, {}).items()} if f != "union" else \
                {t: "+".join(sorted(set(prep.approval["discard"]["molmo2"].get(t, [])) | set(prep.approval["discard"]["gemma4"].get(t, []))))
                 for t in set(prep.approval["discard"]["molmo2"]) | set(prep.approval["discard"]["gemma4"])}
            r0 = family_tables(f, prep.P[f], prep.valid[f], prep.keep[f], prep.is_control, prep.seq_half, prep.voc, m,
                               {103: on[103]}, {103: ["discard me"]}, {}, rs).set_index(["atom", "term"]).loc[(103, "discard me")]
            vis[f] = {"precision": float(r0.precision), "precision_incl_set_aside": float(r0.precision_incl_set_aside),
                      "n_matched_cols_set_aside": int(r0.n_matched_cols_set_aside), "set_aside_reasons": list(r0.set_aside_reasons),
                      "changed_by_set_aside": bool(r0.changed_by_set_aside)}
        vis_ok = all(v["precision"] == 0.0 and v["precision_incl_set_aside"] > 0.3 and v["n_matched_cols_set_aside"] == 1
                     and v["changed_by_set_aside"] and v["set_aside_reasons"][0] for v in vis.values())
        vis_ok = vis_ok and vis["gemma4"]["set_aside_reasons"] == ["G1"] and vis["molmo2"]["set_aside_reasons"] == ["N1"]
    res = {"shelter_precision": sh, "junk_zero": bool(junk), "own_controls_removed_from_base": bool(base_ok), "own_control_hits": hits_own,
           "set_aside_visibility": vis}
    return {"S37D-3": res}, {"S37D-3_per_family_separation": bool(sep), "S37D-3_garbage_excluded": bool(junk),
                             "S37D-3_base_excludes_own_crops": bool(base_ok), "S37D-3_set_aside_visible_with_reasons": bool(vis_ok)}


def _arm_containment():
    """S37D-4: the vectorised matcher equals name_match.contains on 10,000 random cases."""
    from scipy import sparse
    rng = np.random.default_rng([SEED_D, 4])
    pool = ["art", "apartment", "road", "railroad", "wall", "stone", "stonewall", "fence", "wooden", "red", "roof", "bus", "stop",
            "car", "parked", "tree", "green", "sky", "cloud", "house", "white", "window", "door", "hedge", "path", "river"]
    voc = sorted({" ".join(rng.choice(pool, int(rng.integers(1, 4)), replace=False)) for _ in range(900)} | {"x'y", "art-deco"})
    tid = {u: j for j, u in enumerate(voc)}
    sets = [set(rng.choice(voc, int(rng.integers(0, 9)), replace=False).tolist()) for _ in range(10000)]
    names = [(" ".join(rng.choice(pool, int(rng.integers(1, 4)), replace=False)) if rng.random() < 0.6 else str(rng.choice(voc)))
             for _ in range(10000)]
    r = [i for i, s in enumerate(sets) for _ in s]; c = [tid[u] for s in sets for u in s]
    P = sparse.csr_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(len(sets), len(voc))).tocsc()
    m = Matcher(voc); agree_n = 0
    for i, (s, t) in enumerate(zip(sets, names)):
        cols = m.cols(t)
        v = bool(P[i, cols].sum() > 0) if len(cols) else False
        agree_n += v == contains(s, t)
    dec = m.cols("art").tolist(), m.cols("road").tolist()
    decoy_ok = all("art" in voc[j].split() for j in dec[0]) and all("road" in voc[j].split() for j in dec[1]) \
        and not any(voc[j] == "apartment" for j in dec[0]) and not any(voc[j] == "railroad" for j in dec[1])
    res = {"cases": 10000, "agree": int(agree_n), "substring_decoys_rejected": bool(decoy_ok)}
    return {"S37D-4": res}, {"S37D-4_equals_name_match_contains": agree_n == 10000, "S37D-4_substring_decoys_rejected": bool(decoy_ok)}


def _arm_band():
    """S37D-5: derangement band — planted leaders above, random leaders rarely, the hub 'iconic' at 30 % never."""
    from scipy import sparse
    rng = np.random.default_rng([SEED_D, 5])
    V, n_ctrl, n_on, A = 400, 1000, 100, 150
    voc = [f"t{i:03d}" for i in range(V - 1)] + ["iconic"]; hub = V - 1
    base = np.clip(rng.gamma(0.5, 0.04, V), 1e-3, 0.3); base[hub] = 0.30
    blocks = [rng.random((n_ctrl, V)) < base[None, :]]
    names2, kind = {}, {}
    for a in range(A):
        r = base.copy()
        if a < 50:
            j = int(rng.integers(0, V - 1)); r[j] = 0.5; names2[a] = [voc[j]]; kind[a] = "planted"
        elif a < 100:
            names2[a] = [voc[int(rng.integers(0, V - 1))]]; kind[a] = "random"
        else:
            names2[a] = ["iconic"]; kind[a] = "hub"
        blocks.append(rng.random((n_on, V)) < r[None, :])
    X = sparse.csr_matrix(np.vstack(blocks).astype(np.uint8)); n = X.shape[0]
    atom_crops = {a: np.arange(n_ctrl + a * n_on, n_ctrl + (a + 1) * n_on) for a in range(A)}
    is_ctrl = np.r_[np.ones(n_ctrl, bool), np.zeros(n - n_ctrl, bool)]
    df = family_tables("f", X, np.ones(n, bool), np.ones(V, bool), is_ctrl, np.zeros(n, np.int8), voc, Matcher(voc), atom_crops, names2, {})
    lead = df[df.is_lead].set_index("atom")
    share = {k_: float(np.mean([bool(lead.loc[a, "above_band"]) for a in range(A) if kind[a] == k_])) for k_ in ("planted", "random", "hub")}
    res = {"above_band_share": share, "band_n": int(lead.band_n.min())}
    return {"S37D-5": res}, {"S37D-5_planted_above_band_ge_95pct": share["planted"] >= 0.95,
                             "S37D-5_random_above_band_le_10pct": share["random"] <= 0.10,
                             "S37D-5_hub_not_above_band": share["hub"] <= 0.05}


def run_battery():
    t0 = time.time(); results, gates = {}, {}
    for arm in (_arm_source2, _arm_noncircular, _arm_families, _arm_containment, _arm_band, _arm_longtail):
        r, g = arm(); results.update(r); gates.update(g)
        log(f"{arm.__name__}: {sum(g.values())}/{len(g)} gates pass")
    ok = all(gates.values()); os.makedirs(OUT, exist_ok=True)
    json.dump({"pass": ok, "gates": gates, "results": C._canon(results), "code_sha": code_sha(), "secs": round(time.time() - t0),
               "when": time.strftime("%F %H:%M")}, open(BATTERY, "w"), indent=2, default=str)
    for k_, v in gates.items():
        print(f"GATE {k_}: {'PASS' if v else 'FAIL'}", flush=True)
    log(f"battery {'PASS' if ok else 'FAIL'} ({sum(gates.values())}/{len(gates)} gates, {time.time() - t0:.0f} s) -> {BATTERY}")
    return 0 if ok else 3


def battery_ok():
    if not os.path.exists(BATTERY):
        return False
    j = json.load(open(BATTERY)); return bool(j.get("pass")) and j.get("code_sha") == code_sha()


# ------------------------------------------------------------------------------------------ run
def cmd_run():
    if not battery_ok():
        raise SystemExit("[s37d] REFUSE: battery not passed for this code sha")
    p = C.store_paths()
    if not os.path.exists(p["captions_done"]):
        raise SystemExit("[s37d] REFUSE: the crop caption pass is not DONE — nothing to measure yet")
    if not os.path.exists(S37C_MARKER):
        raise SystemExit("[s37d] REFUSE: no s37c marker")
    try:
        mk = json.load(open(S37C_MARKER))
    except Exception:
        raise SystemExit("[s37d] REFUSE: the s37c marker is not JSON (pre-2026-09-21 instrument)")
    if mk.get("schema") != C.MARKER_SCHEMA or mk.get("code_sha") != C.code_sha():
        raise SystemExit(f"[s37d] REFUSE: s37c marker schema {mk.get('schema')} / code sha differs from the current s37c")
    if sorted(mk.get("families", [])) != sorted(list(FAMILIES) + ["union"]):
        raise SystemExit(f"[s37d] REFUSE: s37c marker families {mk.get('families')}")
    prep = C.prepare(p, list(FAMILIES), floor=1)
    if mk.get("term_cache_sha1") != prep.cache_sha1 or mk.get("approval_sha1") != prep.approval_sha1:
        raise SystemExit("[s37d] REFUSE: the terms cache or the discard approval changed since s37c ran")
    chb = C.load_channel_b_ranking(p["chb_ranking"], p["chb_meta"], p["select_report"])
    if chb["sha1"] != mk.get("channel_b_sha1"):
        raise SystemExit("[s37d] REFUSE: the channel-B ranking changed since s37c ran")
    m3 = json.load(open(os.path.join(OUT, "region_crop_terms_meta.json")))
    if m3.get("vocab_sha1") != mk.get("vocab_sha1"):
        raise SystemExit("[s37d] REFUSE: s37c meta and marker disagree")
    d3 = pd.read_parquet(os.path.join(OUT, "atom_terms_region_crops.parquet"))
    atoms = sorted(int(a) for a in pd.read_parquet(p["atoms_selected"], columns=["atom"]).atom)
    on = C.atom_on_lists(prep, atoms)
    names2 = {a: chb["terms"].get(a, [])[:K_NAMES] for a in atoms}
    matcher = Matcher(prep.voc)
    reasons = {}
    for f in prep.fams_all:
        rr = {}
        for g in ([f] if f != "union" else list(prep.fams)):
            for t, c in prep.approval["discard"][g].items():
                rr.setdefault(t, set()).update(c)
        reasons[f] = {t: "+".join(sorted(c)) for t, c in rr.items()}
    out, summary = [], {}
    for f in prep.fams_all:
        tops = {int(a): ([str(x) for x in t0], [str(x) for x in t1]) for a, t0, t1 in zip(d3.atom, d3[f"{f}_top_half0"], d3[f"{f}_top_half1"])}
        df = family_tables(f, prep.P[f], prep.valid[f], prep.keep[f], prep.is_control, prep.seq_half, prep.voc, matcher, on, names2, tops,
                           reasons[f])
        out.append(df); summary[f] = summarise(df, f)
        log(f"{f}: {json.dumps(summary[f])}")
    allp = pd.concat(out, ignore_index=True)
    allp.to_parquet(os.path.join(OUT, "name_precision.parquet"), index=False)
    L = [f"# Precision of channel-B ranked terms and crop terms on the region-crop captions (run {time.strftime('%F %H:%M')})", "",
         "Descriptive and exploratory. precision = share of the atom's valid crops whose caption terms contain the term "
         "(name_match word rule); base = the same over valid control crops without the atom's own crops; "
         f"'precise' = precision >= {PREC_MIN}, lift >= {LIFT_MIN}, n >= {MIN_CROPS} (registered, descriptive). Channel B is "
         "read by rank (top 10). Crop terms are measured on the capture half that did NOT select them. The derangement band is "
         f"the precision of {N_BAND} other core atoms' channel-B leaders on the same crops. Vocabulary columns set aside by the "
         "approved discard are not counted; every row carries what they would change (precision_incl_set_aside, "
         "changed_by_set_aside, set_aside_reasons).", ""]
    for f, v in summary.items():
        la = v["lead_above_band"]
        L.append(f"- **{f}**: atoms {v['atoms']:,}; leading channel-B term above its derangement band "
                 f"{la['n']:,} of {v['atoms_powered_lead']:,} ({(la['share'] or 0):.1%}, 95 % CI {la['wilson95'][0]:.1%}-{la['wilson95'][1]:.1%}); "
                 f"lead precise {(v['lead_precise_share'] or 0):.1%}; crop terms precise on the other half: "
                 f"{json.dumps({k_: (w['precise_share'] if isinstance(w, dict) else w) for k_, w in v['crop_terms_non_circular'].items()})}; "
                 f"rows changed by the approved discard {v['rows_changed_by_set_aside']:,} (channel-B rows precise only with the "
                 f"set-aside columns: {v['channel_b_rows_precise_only_with_set_aside']:,})")
    open(os.path.join(OUT, "name_precision_report.md"), "w").write("\n".join(L) + "\n")
    meta = {"summary": summary, "code_sha": code_sha(), "s37c_code_sha": C.code_sha(), "s37c_marker_sha1": C.sha1_file(S37C_MARKER),
            "term_cache_sha1": prep.cache_sha1, "channel_b_sha1": chb["sha1"], "approval_sha1": prep.approval_sha1,
            "families": prep.fams_all, "params": {"PREC_MIN": PREC_MIN, "LIFT_MIN": LIFT_MIN, "MIN_CROPS": MIN_CROPS, "N_BAND": N_BAND, "K": K_NAMES},
            "when": time.strftime("%F %H:%M")}
    json.dump(meta, open(os.path.join(OUT, "name_precision_meta.json"), "w"), indent=2)
    open(MARKER, "w").write(json.dumps({k_: meta[k_] for k_ in ("code_sha", "s37c_code_sha", "s37c_marker_sha1", "term_cache_sha1",
                                                               "channel_b_sha1", "approval_sha1", "families", "when")}, indent=2))
    log("DONE")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("battery", "run"):
        raise SystemExit("usage: s37d_name_precision.py battery | run")
    sys.exit(run_battery() if sys.argv[1] == "battery" else cmd_run())
