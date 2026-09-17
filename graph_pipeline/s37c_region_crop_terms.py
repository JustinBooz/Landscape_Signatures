#!/usr/bin/env python
"""s37c_region_crop_terms — SOURCE 3 statistic (prereg `v2/region_crop_captions_prereg.md`): element names from
prompt-free captions of region CROPS, against a crop-level control vocabulary, with the certified contrastive statistic.

Per family (molmo2, gemma4) and their union; vocabulary = terms present in >= VOCAB_FLOOR crops of the store
(crop-level, deterministic order, sha-stamped). Per target atom:
  ON  = the atom's crops, OFF = the CONTROL crops (uniform random regions); P = term presence (crop x term)
  z   = Fightin'-Words log-odds z (pole_terms.fw_z algebra unchanged; the Dirichlet mass a0 = n_ON instead of channel
        A's fixed 1000: with ON sets of 100 crops a mass of 1000 shrinks every ON count toward the prior (a 30 % vs 2 %
        planted term reached z 2.5, below the maxT bar — battery-caught 2026-09-15); the mass is apportioned by crop frequency
  null = maxT over terms under a permutation of the ON/OFF labels over crops (N_PERM draws, vectorised) -> per-term
         family-wise p per atom; validated names = p <= 0.05 and z > 0, ranked by z. Capture structure is handled in
         the DESIGN (at most 2 crops per capture sequence per atom, s37c select) and reported as a badge (top sequence
         share of the ON crops), not by the null: a block permutation over 5-km blocks is degenerate here (blocks of
         unequal size are never swapped by the registered S32 permutation, so with 100 ON crops the null collapses).
  badge = split-half reproducibility: z on each capture-sequence half of the ON crops (each vs OFF) — a validated
          term is `reproduced` when it is top-10 by z in both halves
  second contrast (decision 3c, 2026-09-17) = the pooled crops of the OTHER target atoms in the store (≤ N_OFF2 drawn,
          crops carrying this atom excluded): a term is validated_strict when it clears the maxT bar against BOTH the
          random crops and the other-atom crops; a term that clears only the random bar is badged `random_only` (a
          word of the atom's scene type, not of the element)
  agreement with source 2 = a validated crop term matching one of the atom's validated DINO.txt terms under the shared
          word-level rule (name_match.agree) — the two-witness name
Battery (synthetic, before first real-data use): planted atoms (100 crops, 3 terms lifted from a 2 % base rate to
30 %) recover >= 1 planted term at >= 95 % and null atoms (100 crops from the base rate) carry a false name in <= 5 %;
a weak-signal arm (lift to 10 %) reports power at N = 100 (informational).
Usage: python s37c_region_crop_terms.py battery | run [--n-perm 200]
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s37_region_terms as S37            # noqa: E402  (channel_a_one, fw_matrix — the certified statistic)
import s37c_region_crop_select as SEL     # noqa: E402  (STORE)
from name_match import agree               # noqa: E402  (the ONE containment rule, shared with s37d)

STORE = SEL.STORE
OUT = os.path.join(STORE, "terms")
VOCAB_FLOOR, N_PERM, ALPHA, K, SEED = 20, 200, 0.05, 10, 20260915
N_OFF2 = 5000                              # second contrast: crops of the other target atoms drawn per atom
BATTERY = os.path.join(OUT, "s37c_battery.json")
MARKER = os.path.join(OUT, "REGION_CROP_TERMS_DONE.marker")


def log(m):
    print(f"[s37c-terms {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12]


def one_atom(P, on_idx, off_idx, n_perm, rng, halves=None):
    """P (n, V) uint8 over ON ∪ OFF crops; returns z, p, sig over terms (maxT label-permutation null, vectorised:
    counts under every permutation are one matmul) and the split-half top-K sets."""
    import pole_terms as PT
    rows = np.concatenate([on_idx, off_idx]); n_a, n_b = float(len(on_idx)), float(len(off_idx))
    Pr = P[rows].astype(np.float32)
    prior_p = np.maximum(Pr.mean(0), 1e-5); prior_p /= prior_p.sum()
    tot = Pr.sum(0)
    y_a = Pr[: len(on_idx)].sum(0)
    a0 = n_a
    z = PT.fw_z(y_a, n_a, tot - y_a, n_b, prior_p, a0=a0)
    O = np.zeros((n_perm, len(rows)), np.float32)
    for p_ in range(n_perm):
        O[p_, rng.choice(len(rows), len(on_idx), replace=False)] = 1.0
    ya_null = O @ Pr
    z_null = PT.fw_z(ya_null, n_a, tot[None, :] - ya_null, n_b, prior_p[None, :], a0=a0)
    null = np.abs(z_null).max(1)
    pv = (1 + (null[None, :] >= np.abs(z)[:, None]).sum(1)) / (n_perm + 1)
    sig = (pv <= ALPHA) & (z > 0)
    tops = None
    if halves is not None:
        tops = []
        for h in (0, 1):
            sel = on_idx[halves == h]
            if len(sel) < 10:
                tops.append(set()); continue
            r2 = np.concatenate([sel, off_idx]); o2 = np.zeros(len(r2), np.float32); o2[: len(sel)] = 1.0
            z2 = PT.fw_z(P[sel].astype(np.float32).sum(0), float(len(sel)), P[off_idx].astype(np.float32).sum(0), n_b, prior_p, a0=float(len(sel)))
            tops.append(set(np.argsort(-z2)[:K].tolist()))
    return z, pv, sig, tops


# ----------------------------------------------------------------------------------------------------------------
def run_battery(n_perm=100):
    rng = np.random.default_rng(SEED)
    V, n_ctrl, n_crop, n_pl, n_nl, n_weak = 2000, 5000, 100, 30, 30, 30
    base = np.clip(rng.gamma(0.5, 0.04, V), 1e-4, 0.5)                      # skewed crop-term base rates (mean ≈ 2 %)
    SCENE = V - 1                                                            # a scene word: 30 % in EVERY target atom, base rate in random crops
    ctrl = (rng.random((n_ctrl, V)) < base[None, :]).astype(np.uint8)
    atoms, P_rows = [], [ctrl]
    off_idx = np.arange(n_ctrl); nxt = n_ctrl
    for i in range(n_pl + n_nl + n_weak):
        kind = "planted" if i < n_pl else ("null" if i < n_pl + n_nl else "weak")
        planted = rng.choice(V - 1, 3, replace=False) if kind != "null" else np.array([], int)
        p = base.copy(); p[planted] = 0.30 if kind == "planted" else 0.10; p[SCENE] = 0.30
        X = (rng.random((n_crop, V)) < p[None, :]).astype(np.uint8)
        atoms.append((kind, planted, np.arange(nxt, nxt + n_crop)))
        P_rows.append(X); nxt += n_crop
    P = np.concatenate(P_rows)
    all_target = np.concatenate([idx for _, _, idx in atoms])
    rec = []
    for kind, planted, idx in atoms:
        z, pv, sig, _ = one_atom(P, idx, off_idx, n_perm, rng)
        off2 = rng.choice(np.setdiff1d(all_target, idx), min(N_OFF2, len(all_target) - len(idx)), replace=False)
        z2, pv2, sig2, _ = one_atom(P, idx, off2, n_perm, rng)
        found = set(np.flatnonzero(sig).tolist()); strict = set(np.flatnonzero(sig & sig2).tolist()); pl_set = set(planted.tolist())
        rec.append({"kind": kind, "n_sig": len(found - {SCENE}), "hit": (len(found & pl_set) >= 1) if kind != "null" else None,
                    "false": len(found - pl_set - {SCENE}), "scene_random": SCENE in found, "scene_strict": SCENE in strict,    # the scene word is counted separately: passing the random bar is the KNOWN behaviour the strict contrast exists to catch
                    "hit_strict": (len(strict & pl_set) >= 1) if kind != "null" else None, "n_strict": len(strict)})
    df = pd.DataFrame(rec); pl = df[df.kind == "planted"]; nl = df[df.kind == "null"]; wk = df[df.kind == "weak"]
    res = {"planted_recovered": float(pl.hit.mean()), "planted_n_sig_median": float(pl.n_sig.median()),
           "null_any_false_name": float((nl.n_sig > 0).mean()), "planted_false_terms_median": float(pl["false"].median()),
           "weak_10pct_power": float(wk.hit.mean()),
           "scene_word_passes_random_only": float(df.scene_random.mean()), "scene_word_passes_strict": float(df.scene_strict.mean()),
           "planted_recovered_strict": float(pl.hit_strict.mean()), "null_any_false_name_strict": float((nl.n_strict > 0).mean()),
           "substring_decoy_agree": len(agree(["art", "road"], ["apartment", "railroad"]))}
    gates = {"planted_recovered": res["planted_recovered"] >= 0.95, "null_fwer": res["null_any_false_name"] <= 0.05,
             "scene_word_rejected_strict": res["scene_word_passes_strict"] <= 0.05, "scene_word_seen_random": res["scene_word_passes_random_only"] >= 0.95,
             "planted_recovered_strict": res["planted_recovered_strict"] >= 0.95, "null_fwer_strict": res["null_any_false_name_strict"] <= 0.05,
             "substring_decoys_rejected": res["substring_decoy_agree"] == 0}
    ok = all(gates.values()); os.makedirs(OUT, exist_ok=True)
    json.dump({"pass": ok, "gates": gates, "results": res, "n_perm": n_perm, "code_sha": code_sha(), "when": time.strftime("%F %H:%M")},
              open(BATTERY, "w"), indent=2)
    log(f"battery {'PASS' if ok else 'FAIL'}: {json.dumps(res)}")
    return 0 if ok else 3


def battery_ok():
    if not os.path.exists(BATTERY):
        return False
    b = json.load(open(BATTERY)); return bool(b.get("pass")) and b.get("code_sha") == code_sha()


# ----------------------------------------------------------------------------------------------------------------
def build_presence(cache, crop_ids, families):
    """Crop x term presence per family and for the union; vocabulary = terms in >= VOCAB_FLOOR crops (union)."""
    import collections
    cache = cache[cache.model.isin(families)]
    terms_by = collections.defaultdict(lambda: collections.defaultdict(set))
    for u, m, t in zip(cache.image_uid, cache.model, cache.terms):
        terms_by[m][u].update(str(x) for x in t)
    union = collections.defaultdict(set)
    for m in families:
        for u, s in terms_by[m].items():
            union[u].update(s)
    cnt = collections.Counter()
    for u in crop_ids:
        cnt.update(union.get(u, ()))
    voc = sorted(t for t, c in cnt.items() if c >= VOCAB_FLOOR)
    tid = {t: i for i, t in enumerate(voc)}
    cid = {c: i for i, c in enumerate(crop_ids)}
    mats = {}
    for name, src in [(m, terms_by[m]) for m in families] + [("union", union)]:
        P = np.zeros((len(crop_ids), len(voc)), np.uint8)
        for u, s in src.items():
            i = cid.get(u)
            if i is None:
                continue
            for t in s:
                j = tid.get(t)
                if j is not None:
                    P[i, j] = 1
        mats[name] = P
    return voc, mats, {m: len(terms_by[m]) for m in families}


def cmd_run(a):
    if not battery_ok():
        raise SystemExit("[s37c-terms] REFUSE: battery not passed for this code sha")
    if not os.path.exists(os.path.join(STORE, "TARGETED_CAPTIONS_DONE.marker")):
        raise SystemExit("[s37c-terms] REFUSE: the caption pass is not DONE")
    os.makedirs(OUT, exist_ok=True)
    S = pd.read_parquet(os.path.join(STORE, "sample.parquet"))
    M = pd.read_parquet(os.path.join(STORE, "images_manifest.parquet"), columns=["crop_id", "extracted"])
    S = S[S.crop_id.isin(M.crop_id[M.extracted])].reset_index(drop=True)
    cache = pd.read_parquet(os.path.join(STORE, "caption_terms_cache.parquet"))
    families = sorted(cache.model.unique())
    voc, mats, n_by = build_presence(cache, S.crop_id.tolist(), families)
    vs = hashlib.sha1("\n".join(voc).encode()).hexdigest()
    log(f"{len(S):,} captioned crops ({int(S.is_control.sum()):,} control); families {n_by}; vocabulary {len(voc):,} terms (>= {VOCAB_FLOOR} crops)")
    pd.DataFrame({"term_id": np.arange(len(voc)), "term": voc, "n_crops": mats["union"].sum(0)}).to_parquet(os.path.join(OUT, "vocabulary.parquet"), index=False)
    halves = S.seq_half.to_numpy(); seqs = S.seq_key.to_numpy()
    off_idx = np.flatnonzero(S.is_control.to_numpy())
    atom_rows = {}
    for i, ats in enumerate(S.atoms):
        for at in ats:
            atom_rows.setdefault(int(at), []).append(i)
    val = pd.read_parquet(os.path.join(S37.OUT, "atom_terms_channel_b_validation.parquet")) if os.path.exists(os.path.join(S37.OUT, "atom_terms_channel_b_validation.parquet")) else None
    src2 = dict(zip(val.atom, val.validated_terms)) if val is not None else {}
    all_target = np.flatnonzero(~S.is_control.to_numpy())
    rng = np.random.default_rng(SEED); recs = []; t0 = time.time()
    for n, (at, rows) in enumerate(sorted(atom_rows.items())):
        on_idx = np.asarray(rows)
        pool2 = np.setdiff1d(all_target, on_idx); off2 = rng.choice(pool2, min(N_OFF2, len(pool2)), replace=False)   # second contrast
        top_seq = float(pd.Series(seqs[on_idx]).value_counts(normalize=True).iloc[0]) if len(on_idx) else 1.0
        rec = {"atom": at, "n_crops": int(len(on_idx)), "underpowered": len(on_idx) < SEL.MIN_CROP,
               "n_sequences": int(len(np.unique(seqs[on_idx]))), "top_sequence_share": top_seq, "single_drive": top_seq > 0.5}
        for fam, P in mats.items():
            z, pv, sig, tops = one_atom(P, on_idx, off_idx, a.n_perm, rng, halves=halves[on_idx])
            z2, pv2, sig2, _ = one_atom(P, on_idx, off2, a.n_perm, rng)
            order = np.argsort(-z); s_ids = [int(j) for j in order if sig[j]]
            both = tops[0] & tops[1] if tops else set()
            rec[f"{fam}_validated_terms"] = [voc[j] for j in s_ids]
            rec[f"{fam}_validated_z"] = [float(z[j]) for j in s_ids]
            rec[f"{fam}_z_vs_other_atoms"] = [float(z2[j]) for j in s_ids]
            rec[f"{fam}_random_only"] = [not bool(sig2[j]) for j in s_ids]              # cleared the random bar but not the other-atom bar
            rec[f"{fam}_validated_strict_terms"] = [voc[j] for j in s_ids if sig2[j]]
            rec[f"{fam}_reproduced"] = [voc[j] in {voc[b] for b in both} for j in s_ids]
            rec[f"{fam}_top_terms"] = [voc[j] for j in order[:K]]
            rec[f"{fam}_n_validated"] = len(s_ids); rec[f"{fam}_n_validated_strict"] = int(sum(sig2[j] for j in s_ids))
        v2 = [str(t) for t in src2.get(at, [])]
        agreed = agree(rec["union_validated_strict_terms"], v2)                        # two-witness on the STRICT set, shared word-level rule
        rec["source2_terms"] = v2; rec["two_witness_terms"] = agreed; rec["two_witness"] = len(agreed) > 0
        recs.append(rec)
        if (n + 1) % 200 == 0:
            log(f"  atoms {n + 1}/{len(atom_rows)}, {(time.time() - t0) / 60:.1f} min")
    df = pd.DataFrame(recs)
    df.to_parquet(os.path.join(OUT, "atom_terms_region_crops.parquet"), index=False)
    pw = df[~df.underpowered]
    lines = [f"# Source 3 — element names from region-crop captions (run {time.strftime('%F %H:%M')})", "",
             f"{len(S):,} crops captioned ({int(S.is_control.sum()):,} control), families {families}, vocabulary {len(voc):,} crop terms; "
             f"{len(df):,} atoms ({int(df.underpowered.sum()):,} underpowered < {SEL.MIN_CROP} crops; {int(df.single_drive.sum()):,} single-drive badges); label-permutation maxT null, {a.n_perm} draws, alpha {ALPHA}; second contrast = {N_OFF2} crops of the other target atoms per atom (a name that clears only the random bar is `random_only`: a scene word).", ""]
    for fam in list(mats):
        nv = int((pw[f"{fam}_n_validated"] > 0).sum()); nvs = int((pw[f"{fam}_n_validated_strict"] > 0).sum())
        rep = int(sum(any(r) for r in pw[f"{fam}_reproduced"]))
        lines.append(f"- **{fam}**: atoms with >= 1 validated name vs random crops {nv:,} / {len(pw):,} ({nv / max(len(pw), 1):.1%}); "
                     f"**vs random AND other-atom crops (strict) {nvs:,} ({nvs / max(len(pw), 1):.1%})**; names per named atom median "
                     f"{pw[pw[f'{fam}_n_validated'] > 0][f'{fam}_n_validated'].median() if nv else 0:.0f}; atoms with a split-half-reproduced name {rep:,}")
    lines.append(f"- **two-witness names (crop caption agrees with a validated DINO.txt term)**: {int(pw.two_witness.sum()):,} atoms "
                 f"of {int(pw.source2_terms.map(len).gt(0).sum()):,} with a source-2 name")
    lines += ["", "## Examples (union; first 80 atoms with a two-witness name, then validated-only)", ""]
    show = pd.concat([pw[pw.two_witness], pw[(~pw.two_witness) & (pw.union_n_validated > 0)]]).head(80)
    for r in show.itertuples():
        nm = " · ".join(f"{t} (z {z:.1f}{'*' if rp else ''})" for t, z, rp in zip(r.union_validated_terms[:8], r.union_validated_z[:8], r.union_reproduced[:8]))
        lines.append(f"- a{r.atom} (n {r.n_crops}){' ✓ ' + ' / '.join(r.two_witness_terms[:3]) if r.two_witness else ''}: {nm}")
    lines += ["", "`*` = top-10 in both capture-sequence halves; ✓ = two-witness name (source 2 agreement)."]
    open(os.path.join(OUT, "region_crop_terms_report.md"), "w").write("\n".join(lines) + "\n")
    meta = {"code_sha": code_sha(), "vocab_sha1": vs, "n_crops": int(len(S)), "n_control": int(S.is_control.sum()), "families": families, "n_terms": len(voc),
            "n_atoms": int(len(df)), "n_perm": a.n_perm, "alpha": ALPHA, "battery": json.load(open(BATTERY)), "when": time.strftime("%F %H:%M")}
    json.dump(meta, open(os.path.join(OUT, "region_crop_terms_meta.json"), "w"), indent=2)
    open(MARKER, "w").write(json.dumps({"when": meta["when"], "code_sha": meta["code_sha"]}))
    log("DONE")
    return 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery").add_argument("--n-perm", type=int, default=100)
    sub.add_parser("run").add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args()
    return run_battery(a.n_perm) if a.cmd == "battery" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
