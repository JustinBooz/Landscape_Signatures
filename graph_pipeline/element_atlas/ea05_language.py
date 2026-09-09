#!/usr/bin/env python
"""ea05 — element -> measured language: for every element with enough firing
frames in the identity-screened caption sample, the caption TERMS (all four
models, all terms, presence per caption) contrastively salient in its top
firing frames vs 3x strata-matched (zone_k39 x source) non-firing frames —
Fightin'-Words z per model, consensus = min z over the models present. Family:
"the element has an associated term" = max consensus z vs a 200-redraw
strata-matched null (positives replaced by random matched frames); ONE BH
family over elements. No prompts, no names: terms are caption terms verbatim.
Outputs <atlas>/terms.parquet (element x term, z per model, consensus),
language.parquet (per element: p, q, badge), language_meta.json.
REFUSES without a sha-pinned battery marker."""
from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse

from ea_common import REPO, atlas_dir, bh_q, load_registration, log, require_battery

STEP = "ea05"


def term_matrices(cache, uids, models):
    """Per model: (CSR presence n_frames x V, vocab). Frames absent for a model
    are all-zero rows and excluded from that model's counts (n_a/n_b)."""
    pos = pd.Series(np.arange(len(uids)), index=uids)
    out = {}
    for m in models:
        c = cache[cache.model == m]
        r = pos.reindex(c.image_uid.to_numpy()).to_numpy()
        ok = np.isfinite(r)
        c = c[ok]; r = r[ok].astype(np.int64)
        lens = c.terms.map(len).to_numpy()
        rows = np.repeat(r, lens)
        flat = np.concatenate([np.asarray(t, dtype=object) for t in c.terms]) if len(c) else np.array([], object)
        vocab, col = np.unique(flat.astype(str), return_inverse=True)
        T = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, col)),
                              shape=(len(uids), len(vocab)))
        T.data[:] = 1.0                                  # presence, not count
        T.sum_duplicates(); T.data[:] = 1.0
        present = np.zeros(len(uids), bool); present[r] = True
        out[m] = (T, vocab, present)
    return out


def matched_draws(strata, pos_idx, pool_mask, k, D, rng, pool_by=None):
    """D independent draws of k matched frames per positive (same stratum,
    from the pool; sampled WITH replacement — duplicates within a draw collapse
    in the indicator, so n_a/n_b may fall marginally short of the nominal).
    Strata exhausted in the pool fall back to any pool frame (count returned).
    Returns (idx (n_pos*k, D) int64, n_fallback_positives)."""
    if pool_by is None:
        pool_by = {}
    any_pool = np.flatnonzero(pool_mask)
    if len(any_pool) == 0:
        raise ValueError("empty pool")
    out = np.empty((len(pos_idx) * k, D), np.int64)
    n_fallback = 0
    ps = strata[pos_idx]
    for s in np.unique(ps):
        if s not in pool_by:
            pool_by[s] = np.flatnonzero(pool_mask & (strata == s))
        cand = pool_by[s]
        where = np.flatnonzero(ps == s)
        slots = (where[:, None] * k + np.arange(k)[None, :]).ravel()
        if len(cand) >= k:
            out[slots] = cand[rng.integers(0, len(cand), size=(len(slots), D))]
        else:
            n_fallback += len(where)
            out[slots] = any_pool[rng.integers(0, len(any_pool), size=(len(slots), D))]
    return out, n_fallback


def fw_block(T, present, ind, prior_p, a0):
    """Fightin'-Words z for ALL terms and ALL draws at once. ind: n_frames x D
    dense with +1 (positives) / -1 (negatives) / 0 per column. Returns z (V x D)."""
    from pole_terms import fw_z
    pos = (ind > 0).astype(np.float32) * present[:, None]
    neg = (ind < 0).astype(np.float32) * present[:, None]
    ya = np.asarray(T.T @ pos); yb = np.asarray(T.T @ neg)         # V x D
    na = pos.sum(0)[None, :]; nb = neg.sum(0)[None, :]
    return fw_z(ya, na, yb, nb, prior_p[:, None], a0=a0)


def run(variant, reg, force=False, synthetic_root=None, adir=None, inputs=None,
        limit=None, n_perm=None, battery_mode=False, min_family_positives=0):
    adir = adir or atlas_dir(variant)
    out_p = os.path.join(adir, "language.parquet")
    if os.path.exists(out_p) and not force:
        log(STEP, f"SKIP (exists) {out_p}"); return 0
    if not battery_mode:                 # the battery certifies; it cannot require itself
        require_battery(STEP, synthetic_root)
    t0 = time.time()
    L = reg["families"]["language"]; models = reg["language"]["caption_models"]
    n_perm = int(n_perm or L["n_perm"])
    a0 = float(reg["language"].get("fw_a0", 10.0))
    if inputs is None:
        codes = sparse.load_npz(os.path.join(adir, "fields", "caption_codes.npz")).tocsc()
        uids = np.load(os.path.join(adir, "fields", "caption_uids.npy"), allow_pickle=True).astype(str)
        cache = pd.read_parquet(os.path.join(REPO, "v2_data", "caption_campaign",
                                             "caption_terms_cache.parquet"))
        fr = pd.read_parquet(os.path.join(REPO, "v2_data", "caption_campaign", "frames.parquet"))
        fr = fr.set_index("image_uid").reindex(uids)
        strata_cols = [fr[c].astype(str).to_numpy() for c in L["match_strata"]]
    else:
        codes, uids, cache, strata_cols = inputs
        codes = codes.tocsc()
    el = pd.read_parquet(os.path.join(adir, "elements.parquet"))
    strata = pd.factorize(pd.Series(["|".join(t) for t in zip(*strata_cols)]))[0]
    TM = term_matrices(cache, uids, models)
    priors = {m: (np.asarray(TM[m][0].sum(0)).ravel() + 0.5) / (TM[m][2].sum() + 1.0)
              for m in models}
    n_fr = codes.shape[0]
    fire_n = np.diff(codes.indptr)
    elig = np.flatnonzero(fire_n >= int(L["min_positives"]))
    if limit:
        elig = elig[:limit]
    log(STEP, f"{len(elig):,} elements with >= {L['min_positives']} firing caption frames "
              f"of {n_fr:,}; models {models}; n_perm {n_perm}")
    rng = np.random.default_rng(int(reg["torus_null"]["seed"]) + 7)
    term_rows, lang_rows, null_store = [], [], []
    for j, a in enumerate(elig):
        col = codes.getcol(a)
        fr_idx = col.indices; act = col.data
        top = fr_idx[np.argsort(-act)[:int(L["top_positives"])]]
        pool = np.ones(n_fr, bool); pool[fr_idx] = False        # non-firing pool
        pool_by = {}
        neg, nfb = matched_draws(strata, top, pool, int(L["neg_per_pos"]), 1, rng, pool_by)
        neg = neg[:, 0]
        # null draws: positives replaced by strata-matched random frames (same
        # stratum multiset as the observed positives), each with its own matched negatives
        ind = np.zeros((n_fr, n_perm + 1), np.float32)
        ind[top, 0] = 1; ind[neg, 0] = -1
        fake, _ = matched_draws(strata, top, np.ones(n_fr, bool), 1, n_perm, rng, {})
        for d in range(n_perm):
            fneg, _ = matched_draws(strata, fake[:, d], pool, int(L["neg_per_pos"]), 1, rng, pool_by)
            ind[fake[:, d], d + 1] = 1; ind[fneg[:, 0], d + 1] = -1
        cons = None; per_model = {}; skipped = []
        for m in models:
            T, vocab, present = TM[m]
            if present.sum() == 0:
                continue
            # A family enters the MIN-consensus only if it actually captioned enough of THIS element's positives.
            # (2026-09-10: with the targeted caption store — one family over 70,655 frames — the other three families
            #  had ~9 captioned positives per element, contributed z ≈ 0 and the min erased the real signal. Absence
            #  was never counted as depletion, the `present` mask handles that; the defect was min-over-underpowered.)
            if min_family_positives:
                n_cap_pos = int(present[top].sum())
                if n_cap_pos < int(min_family_positives):
                    skipped.append((m, n_cap_pos)); continue
            z = fw_block(T, present, ind, priors[m], a0)          # V x (1+n_perm)
            per_model[m] = (z, vocab)
        # consensus on the union vocabulary: min over models present (term absent
        # from a model's vocabulary = not attested there -> that model contributes 0)
        if not per_model:                      # every family underpowered -> keep the best-covered one, flagged
            best = max(models, key=lambda mm: int(TM[mm][2][top].sum()))
            T, vocab, present = TM[best]
            if present[top].sum() == 0:
                continue
            per_model[best] = (fw_block(T, present, ind, priors[best], a0), vocab)
            skipped = [(m, n) for m, n in skipped if m != best]
        vocab_u = np.unique(np.concatenate([v for _, v in per_model.values()]))
        Z = np.full((len(vocab_u), n_perm + 1, len(per_model)), 0.0, np.float32)
        for k, (m, (z, vocab)) in enumerate(per_model.items()):
            Z[np.searchsorted(vocab_u, vocab), :, k] = z
        cons = Z.min(2)                                             # V x (1+n_perm)
        obs_max = float(np.nanmax(cons[:, 0])); null_max = np.nanmax(cons[:, 1:], 0)
        null_store.append(null_max.astype(np.float32))
        keep = np.flatnonzero(cons[:, 0] >= float(reg["language"]["report_z_min"]))
        order = keep[np.argsort(-cons[keep, 0])][:50]
        for t in order:
            row = {"element": el.element.iloc[a], "atom": int(el.atom.iloc[a]),
                   "term": str(vocab_u[t]), "z_consensus": float(cons[t, 0]),
                   "null_q99_max": float(np.quantile(null_max, 0.99))}
            for m, (z, vocab) in per_model.items():
                i = np.searchsorted(vocab, vocab_u[t])
                row[f"z_{m}"] = float(z[i, 0]) if i < len(vocab) and vocab[i] == vocab_u[t] else np.nan
            term_rows.append(row)
        lang_rows.append({"element": el.element.iloc[a], "atom": int(el.atom.iloc[a]),
                          "n_positives": int(len(top)), "n_negatives": int(len(neg)),
                          "n_fallback_negatives": int(nfb), "n_models": len(per_model),
                          "models_used": "+".join(per_model.keys()),
                          "models_underpowered": "+".join(f"{m}:{n}" for m, n in skipped),
                          "single_family": bool(len(per_model) == 1),
                          "max_consensus_z": obs_max, "null_max_mean": float(null_max.mean()),
                          "null_max_q99": float(np.quantile(null_max, 0.99)),
                          "top_term": str(vocab_u[int(np.nanargmax(cons[:, 0]))])})
        if j % 200 == 0:
            log(STEP, f"{j}/{len(elig)} ({time.time()-t0:.0f}s)")
    lang = pd.DataFrame(lang_rows)
    if len(lang):
        # pooled standardised permutation p (the Amendment-5 idiom): each
        # element's max-consensus-z is standardised by ITS OWN null moments and
        # compared with the pooled standardised null of all tested elements —
        # resolution 1/(n_perm * n_tested + 1) instead of 1/(n_perm + 1), which
        # the ONE BH family at q = 0.01 needs.
        NM = np.stack(null_store)                                  # E x n_perm
        mu = NM.mean(1); sd = np.maximum(NM.std(1), 1e-6)
        t_obs = (lang.max_consensus_z.to_numpy() - mu) / sd
        t_null = np.sort(((NM - mu[:, None]) / sd[:, None]).ravel())
        n_pool = len(t_null)
        ge = n_pool - np.searchsorted(t_null, t_obs, side="left")
        lang["t_std"] = t_obs
        lang["p"] = (ge + 1.0) / (n_pool + 1.0)
        lang["q"] = bh_q(lang.p.to_numpy())
        lang["nameable"] = lang.q <= float(L["q"])
        lang["badge"] = np.where(lang.nameable, "term-associated", "unnamed (tested)")
    terms = pd.DataFrame(term_rows)
    # elements not eligible: underpowered badge
    under = el[["element", "atom"]][~el.atom.isin(elig)].copy()
    under["badge"] = "underpowered (< min_positives caption frames)"
    lang = pd.concat([lang, under], ignore_index=True)
    lang.to_parquet(out_p, index=False)
    terms.to_parquet(os.path.join(adir, "terms.parquet"), index=False)
    meta = {"variant": variant, "n_tested": int(len(elig)),
            "n_term_associated": int(lang.nameable.fillna(False).sum()) if len(lang) else 0,
            "n_perm": n_perm, "models": models, "family": L,
            "vocab_sizes": {m: int(len(TM[m][1])) for m in models},
            "seconds": time.time() - t0}
    with open(os.path.join(adir, "language_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(STEP, f"tested {meta['n_tested']:,}; term-associated {meta['n_term_associated']:,} "
              f"({meta['seconds']:.0f}s) -> {out_p}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-perm", type=int, default=None)
    a = ap.parse_args()
    reg = load_registration()
    return run(a.variant or reg["anchor_variant"], reg, a.force, limit=a.limit, n_perm=a.n_perm)


if __name__ == "__main__":
    raise SystemExit(main())
