#!/usr/bin/env python
"""s42_dinotxt_atom_pass — the DINO.txt ATOM PASS on the certified 7B CLS
dictionary (bridge prereg `v2/dinotxt_bridge_prereg.md` rule 4, frame-level;
Deviation annex 3, 2026-09-06: full-corpus scope; user ruling 2026-09-06 ~21:30
— the fourth naming route for the 414 zone-specific atoms).

Per atom (fixed dictionary, never refit — rule 1):
  * top-N (1,000) selector-kept frames by code value = the atom's ON set;
  * atom direction a = mean of their ViT-L DINO.txt GLOBAL vectors (2048-d,
    L2-normed per frame; `outputs_v2_vitl/cls_gather/global_by_7b_row.f16.mmap`,
    rows by 7B row) minus the corpus mean over a 300,000-frame kept sample;
  * statistic = the covariance-weighted correlation of s38c (Amendment 3b):
    corr(t, a) = tᵀΣa / sqrt(tᵀΣt · aᵀΣa), Σ the centred image covariance
    (rank 512), z against 500 random directions in Σ (hub-corrected);
    a term is significant at corr ≥ 0.3 and z ≥ 3 (the registered convention);
    top-5 by z reported, measured vocabulary only (rule 2: the 11,571-term
    inventory embedded by the released text tower, `region_terms/vocabulary.parquet`
    + `text_full_matrix.npy`). Ø: no prompts; terms verbatim; static audit.
  * agreement with the certified caption channel A (rule 5; `regional_atoms/
    terms.parquet`, `language.parquet`): overlap@10 and Spearman ρ over the
    atom's channel-A terms, published as distributions; DECOY NULL = channel-A
    term lists shuffled across atoms within deciles of atom firing frequency
    (500 draws) — an atom's agreement is `beats_null` if above its 95th quantile.
    Disagreements are listed, never reconciled.
Certification (photograph content only — user directive 2026-09-01; no geodata):
  `battery` plants 24 pseudo-atoms whose ON set = the caption frames where ANY
  lineage named a term (frequency spread as the bridge certify), scores them by
  the same path and requires the planted term's rank: median ≤ 5 AND ≥ 75 % of
  terms within the top-10 (pre-stated). Marker `DINOTXT_ATOM_PASS_CERTIFIED.marker`
  (sha-pinned); `run` refuses without it.
Outputs: outputs_v2_7b/interrogation/dinotxt_atom_pass/{atom_terms.parquet,
  atom_summary.parquet, agreement_null.json, report.md, meta.json, pass_stats.npz}.
CLI: battery | run [--top 1000] [--limit N]     (CPU; gate ≥ 40 G for `run`)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = "/home/jubooz/landscape_signatures"
B7 = os.path.join(HERE, "outputs_v2_7b")
VITL = os.path.join(HERE, "outputs_v2_vitl")
OUT = os.path.join(B7, "interrogation", "dinotxt_atom_pass")
CODES = os.path.join(B7, "interrogation", "sae_native4096_m32768_k64_codes.npz")
GLOBAL = os.path.join(VITL, "cls_gather", "global_by_7b_row.f16.mmap")
PRESENT = os.path.join(VITL, "cls_gather", "present_global.npy")
VOCAB = os.path.join(VITL, "region_terms", "vocabulary.parquet")
TEXT = os.path.join(VITL, "region_terms", "text_full_matrix.npy")
TERMS_A = os.path.join(B7, "regional_atoms", "terms.parquet")
LANG_A = os.path.join(B7, "regional_atoms", "language.parquet")
ATOM_CLASS = os.path.join(B7, "regional_atoms", "atom_layer_class.parquet")
CAPTION = os.path.join(R, "v2_data", "caption_campaign")
BRIDGE_MARKER = os.path.join(B7, "dinotxt_bridge", "DINOTXT_BRIDGE_CERTIFIED.marker")
MARKER = os.path.join(OUT, "DINOTXT_ATOM_PASS_CERTIFIED.marker")
D = 2048
TOP_N, MIN_TEST, POWERED = 1000, 100, 1000
SAMPLE_N, COV_RANK, N_NULL, Z_SIG, CORR_FLOOR, TOP = 300_000, 512, 500, 3.0, 0.3, 5
N_DECOY, SEED = 500, 20260906
CHUNK = 250_000


def log(m):
    print(f"[s42 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


def unit(A, axis=1):
    A = np.asarray(A, np.float32)
    return A / np.maximum(np.linalg.norm(A, axis=axis, keepdims=True), 1e-12)


def global_mmap():
    n = len(np.load(PRESENT))
    assert os.path.getsize(GLOBAL) == n * D * 2
    return np.memmap(GLOBAL, dtype=np.float16, mode="r", shape=(n, D))


def vocabulary():
    voc = pd.read_parquet(VOCAB)
    T = unit(np.load(TEXT).astype(np.float32), axis=1)
    assert len(T) == len(voc) == int(voc.term_id.max()) + 1, (T.shape, len(voc))
    assert (voc.term_id.to_numpy() == np.arange(len(voc))).all()
    return voc.term.to_numpy().astype(str), T


def pass_stats(force=False):
    """corpus mean + Σ^½ (rank COV_RANK) of the L2-normed global vectors over a
    seeded 300k sample of the 7B selector-kept rows; cached."""
    p = os.path.join(OUT, "pass_stats.npz")
    if os.path.exists(p) and not force:
        z = np.load(p)
        return z["mu"], z["cov_sqrt"]
    from interrogation import sae_fitpath as FP
    mask, _ = FP.train_selector("7b_v2")
    kept = np.flatnonzero(mask)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(kept, SAMPLE_N, replace=False))
    G = global_mmap()
    X = np.empty((len(idx), D), np.float32)
    for s in range(0, len(idx), 50_000):
        X[s:s + 50_000] = unit(np.asarray(G[idx[s:s + 50_000]], np.float32))
    mu = X.mean(0, dtype=np.float64)
    C = np.zeros((D, D), np.float64)
    for s in range(0, len(X), 50_000):
        Bm = X[s:s + 50_000].astype(np.float64) - mu
        C += Bm.T @ Bm
    C /= len(X) - 1
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 0, None)
    cs = (V[:, -COV_RANK:] * np.sqrt(w[-COV_RANK:])[None, :])
    os.makedirs(OUT, exist_ok=True)
    np.savez(p, mu=mu, cov_sqrt=cs, sample_rows=idx, n_kept=len(kept))
    log(f"pass stats: mu + Σ^½ rank {COV_RANK} from {len(idx):,} kept rows (of {len(kept):,})")
    return mu, cs


def direction_scores(T, A, cov_sqrt, rng, n_null=N_NULL):
    """s38c Amendment 3b statistic, verbatim in form: corr (V, K) and z vs random directions."""
    Tw = T.astype(np.float64) @ cov_sqrt                      # (V, r)
    Aw = np.asarray(A, np.float64).T @ cov_sqrt               # (K, r)
    tn = np.maximum(np.linalg.norm(Tw, axis=1), 1e-12)
    an = np.maximum(np.linalg.norm(Aw, axis=1), 1e-12)
    corr = (Tw @ Aw.T) / np.outer(tn, an)
    Rw = rng.standard_normal((cov_sqrt.shape[1], n_null))
    Rw /= np.maximum(np.linalg.norm(Rw, axis=0), 1e-12)
    null = np.abs(Tw @ Rw) / tn[:, None]
    z = corr / np.maximum(null.std(1), 1e-9)[:, None]
    return corr.astype(np.float32), z.astype(np.float32)


def score_directions(terms, T, A, mu, cs, rng):
    """A: (K, D) raw mean vectors -> centred directions -> per-atom top terms."""
    Ad = (np.asarray(A, np.float64) - mu[None, :]).T           # (D, K)
    corr, z = direction_scores(T, Ad, cs, rng)
    return corr, z


def top_terms(terms, corr_k, z_k, top=TOP):
    order = np.argsort(-z_k, kind="stable")
    sig = (corr_k >= CORR_FLOOR) & (z_k >= Z_SIG)
    rows = [{"rank": r + 1, "term": str(terms[i]), "corr": float(corr_k[i]), "z": float(z_k[i]),
             "sig": bool(sig[i])} for r, i in enumerate(order[:top])]
    return rows, int(sig.sum())


# ----------------------------------------------------------------------------- battery
def caption_frames_by_term():
    cache = pd.read_parquet(os.path.join(CAPTION, "caption_terms_cache.parquet"))
    fr = pd.read_parquet(os.path.join(CAPTION, "frames.parquet"), columns=["image_uid", "row"])
    uid2row = dict(zip(fr.image_uid.astype(str), fr.row.astype(int)))
    seen = {}
    for r in cache.itertuples():
        row = uid2row.get(str(r.image_uid))
        if row is None:
            continue
        for t in r.terms:
            seen.setdefault(t, set()).add(row)
    return seen


def cmd_battery(a):
    os.makedirs(OUT, exist_ok=True)
    terms, T = vocabulary()
    vocab = set(terms)
    mu, cs = pass_stats()
    seen = caption_frames_by_term()
    ranked = [t for t, s in sorted(seen.items(), key=lambda kv: -len(kv[1])) if len(s) >= 120 and len(t) > 2 and t in vocab]
    CAND = ranked[:6] + ranked[len(ranked) // 4:len(ranked) // 4 + 6] + ranked[len(ranked) // 2:len(ranked) // 2 + 6] + ranked[-6:]
    log(f"battery: {len(ranked):,} vocabulary terms named on >= 120 caption frames; planted {len(CAND)}: {CAND}")
    G = global_mmap()
    A = np.zeros((len(CAND), D), np.float64)
    for j, t in enumerate(CAND):
        rows = np.array(sorted(seen[t]))[:TOP_N]
        A[j] = unit(np.asarray(G[rows], np.float32)).mean(0)
    rng = np.random.default_rng(SEED)
    corr, z = score_directions(terms, T, A, mu, cs, rng)
    tid = {t: i for i, t in enumerate(terms)}
    res = []
    for j, t in enumerate(CAND):
        order = np.argsort(-z[:, j], kind="stable")
        rank = int(np.flatnonzero(order == tid[t])[0]) + 1
        res.append({"term": t, "n_frames": len(seen[t]), "rank": rank, "z": float(z[tid[t], j]),
                    "corr": float(corr[tid[t], j]), "top5": [str(terms[i]) for i in order[:5]]})
    ranks = np.array([r["rank"] for r in res])
    verdict = {"median_rank": float(np.median(ranks)), "frac_top10": float((ranks <= 10).mean()),
               "gate": "median rank <= 5 AND >= 75 % within top-10",
               "pass": bool(np.median(ranks) <= 5 and (ranks <= 10).mean() >= 0.75)}
    rep = {"planted": res, "verdict": verdict, "code_sha1": _sha(), "n_terms": int(len(terms)),
           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(OUT, "battery_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    if verdict["pass"]:
        with open(MARKER, "w") as f:
            json.dump({"code_sha1": _sha(), "verdict": verdict, "at": rep["at"]}, f, indent=1)
        log(f"BATTERY PASS {verdict} — marker written")
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    log(f"BATTERY FAIL {verdict}")
    for r in res:
        log(f"  {r['term']}: rank {r['rank']} top5 {r['top5']}")
    return 2


def marker_valid():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("code_sha1") == _sha()


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    if not marker_valid():
        log("REFUSED: atom-pass battery marker missing/stale — run `battery` first"); return 2
    if not os.path.exists(BRIDGE_MARKER):
        log(f"REFUSED: bridge certification marker missing ({BRIDGE_MARKER})"); return 2
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    terms, T = vocabulary()
    mu, cs = pass_stats()
    from interrogation import sae_fitpath as FP
    mask, sel_prov = FP.train_selector("7b_v2")
    log("loading 7B codes (CSR -> CSC)")
    codes = sparse.load_npz(CODES).tocsr()
    n_rows, n_atoms = codes.shape
    # zero-out non-kept rows via a row mask, then CSC for per-atom column access
    keep = mask.astype(np.float32)
    codes = sparse.diags(keep) @ codes
    codes.eliminate_zeros()
    codes = codes.tocsc()
    fire = np.diff(codes.indptr)
    atoms = np.flatnonzero(fire >= MIN_TEST)
    if a.limit:
        atoms = atoms[:a.limit]
    log(f"{n_atoms:,} atoms; {len(atoms):,} with >= {MIN_TEST} kept firing frames; "
        f"{int((fire >= POWERED).sum()):,} powered (>= {POWERED})")
    # top-N rows per atom -> membership matrix M (rows x atoms), one sequential pass over the mmap
    r_idx, a_idx = [], []
    for j in atoms:
        s, e = codes.indptr[j], codes.indptr[j + 1]
        rows, vals = codes.indices[s:e], codes.data[s:e]
        if len(rows) > a.top:
            sel = np.argpartition(-vals, a.top - 1)[:a.top]
            rows = rows[sel]
        r_idx.append(rows); a_idx.append(np.full(len(rows), j, np.int64))
    r_idx = np.concatenate(r_idx); a_idx = np.concatenate(a_idx)
    n_top = np.bincount(a_idx, minlength=n_atoms)
    M = sparse.csr_matrix((np.ones(len(r_idx), np.float32), (r_idx, a_idx)), shape=(n_rows, n_atoms))
    del codes
    log(f"membership {M.nnz:,} (row, atom) pairs over {len(np.unique(r_idx)):,} distinct rows; streaming the global gather")
    G = global_mmap()
    S = np.zeros((n_atoms, D), np.float64)
    need = np.zeros(n_rows, bool); need[r_idx] = True
    for s in range(0, n_rows, CHUNK):
        e = min(s + CHUNK, n_rows)
        if not need[s:e].any():
            continue
        sub = np.flatnonzero(need[s:e]) + s
        X = unit(np.asarray(G[sub], np.float32))
        Ms = M[sub]                                                 # (n_sub, atoms)
        S += (Ms.T @ X).astype(np.float64)
        if (s // CHUNK) % 8 == 0:
            log(f"  rows {e:,}/{n_rows:,}")
    A = S[atoms] / np.maximum(n_top[atoms], 1)[:, None]
    del S, M
    log(f"directions for {len(atoms):,} atoms ({time.time() - t0:.0f}s); scoring")
    rng = np.random.default_rng(SEED)
    corr = np.zeros((len(terms), len(atoms)), np.float32); z = np.zeros_like(corr)
    for s in range(0, len(atoms), 4096):
        c_, z_ = score_directions(terms, T, A[s:s + 4096], mu, cs, np.random.default_rng(SEED))
        corr[:, s:s + 4096] = c_; z[:, s:s + 4096] = z_
    # channel A for agreement + the zone-specific flag
    TA = pd.read_parquet(TERMS_A, columns=["atom", "term", "z_consensus"]) if os.path.exists(TERMS_A) else None
    LA = pd.read_parquet(LANG_A, columns=["atom", "badge", "top_term"]).set_index("atom") if os.path.exists(LANG_A) else None
    zs_atoms = set()
    if os.path.exists(ATOM_CLASS):
        al = pd.read_parquet(ATOM_CLASS)
        zs_atoms = set(al[(al.layer == "zone_k48") & (al.geo_class == "zone-specific")].atom.astype(int))
    chanA = {int(k): g.sort_values("z_consensus", ascending=False).term.astype(str).tolist() for k, g in TA.groupby("atom")} if TA is not None else {}
    tid = {t: i for i, t in enumerate(terms)}
    rows_t, rows_s = [], []
    from scipy.stats import spearmanr
    for jj, j in enumerate(atoms):
        tt, n_sig = top_terms(terms, corr[:, jj], z[:, jj])
        for r in tt:
            rows_t.append({"atom": int(j), **r})
        rec = {"atom": int(j), "n_firing_kept": int(fire[j]), "n_top": int(n_top[j]), "powered": bool(fire[j] >= POWERED),
               "top_term": tt[0]["term"], "top_z": tt[0]["z"], "top_corr": tt[0]["corr"], "n_sig": n_sig,
               "named": n_sig >= 1, "zone_specific": int(j) in zs_atoms,
               "chanA_badge": str(LA.badge.get(int(j), "")) if LA is not None else "", "chanA_top": str(LA.top_term.get(int(j), "")) if LA is not None else ""}
        al_ = chanA.get(int(j))
        if al_:
            bridge10 = [r["term"] for r in sorted(tt, key=lambda r: r["rank"])]
            order = np.argsort(-z[:, jj], kind="stable")[:10]
            bridge10 = [str(terms[i]) for i in order]
            rec["overlap10"] = len(set(bridge10) & set(al_[:10])) / 10.0
            ids = [tid[t] for t in al_ if t in tid]
            if len(ids) >= 5:
                rho = spearmanr(z[ids, jj], np.arange(len(ids))[::-1]).correlation
                rec["spearman"] = float(rho) if np.isfinite(rho) else np.nan
        rows_s.append(rec)
    ST = pd.DataFrame(rows_t); SS = pd.DataFrame(rows_s)
    # decoy null on the agreement: shuffle channel-A lists across atoms within firing deciles
    agree = SS.dropna(subset=["overlap10"]) if "overlap10" in SS else SS.iloc[0:0]
    null_rep = {}
    if len(agree) >= 20:
        rng2 = np.random.default_rng(SEED + 1)
        dec = pd.qcut(agree.n_firing_kept.rank(method="first"), 10, labels=False).to_numpy()
        pos = {int(j): jj for jj, j in enumerate(atoms)}
        lists = [chanA[int(j)][:10] for j in agree.atom]
        top10 = {int(j): set(str(terms[i]) for i in np.argsort(-z[:, pos[int(j)]], kind="stable")[:10]) for j in agree.atom}
        null = np.zeros((N_DECOY, len(agree)), np.float32)
        for d in range(N_DECOY):
            perm = np.arange(len(agree))
            for q in range(10):
                ix = np.flatnonzero(dec == q); perm[ix] = rng2.permutation(ix)
            for i, j in enumerate(agree.atom):
                null[d, i] = len(top10[int(j)] & set(lists[perm[i]])) / 10.0
        q95 = np.quantile(null, 0.95, axis=0)
        SS.loc[agree.index, "overlap_null_q95"] = q95
        SS.loc[agree.index, "beats_null"] = agree.overlap10.to_numpy() > q95
        null_rep = {"n_atoms_with_chanA": int(len(agree)), "n_decoy": N_DECOY,
                    "overlap10_median": float(agree.overlap10.median()), "overlap10_mean": float(agree.overlap10.mean()),
                    "null_overlap10_mean": float(null.mean()), "frac_beats_null_q95": float((agree.overlap10.to_numpy() > q95).mean()),
                    "spearman_median": float(agree.spearman.median()) if "spearman" in agree else None}
    emitted = ST.term.tolist()
    try:
        import s37_region_terms as S37
        aud = S37.o_audit(__file__, emitted, set(terms))
    except Exception as e:  # the audit function is the certified one; record if unavailable
        aud = {"error": str(e)[:200], "emitted_outside_inventory": int(len(set(emitted) - set(terms)))}
    ST.to_parquet(os.path.join(OUT, "atom_terms.parquet"), index=False)
    SS.to_parquet(os.path.join(OUT, "atom_summary.parquet"), index=False)
    with open(os.path.join(OUT, "agreement_null.json"), "w") as f:
        json.dump(null_rep, f, indent=1)
    zs = SS[SS.zone_specific]
    meta = {"top_n": a.top, "min_test": MIN_TEST, "powered": POWERED, "n_atoms_tested": int(len(SS)),
            "n_powered": int(SS.powered.sum()), "n_named": int(SS.named.sum()),
            "n_named_powered": int((SS.named & SS.powered).sum()),
            "zone_specific": {"n": int(len(zs)), "named": int(zs.named.sum()), "powered": int(zs.powered.sum())},
            "statistic": "covariance-weighted correlation (s38c Amendment 3b); corr >= 0.3 & z >= 3; rank 512; 500 null directions",
            "vocabulary": {"n_terms": int(len(terms)), "text_matrix": os.path.relpath(TEXT, HERE)},
            "selector": str(sel_prov)[:300], "agreement": null_rep, "o_audit": aud, "code_sha1": _sha(),
            "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    lines = [f"# DINO.txt atom pass — 7B CLS dictionary ({meta['at']})",
             f"\nTested {meta['n_atoms_tested']:,} atoms (>= {MIN_TEST} kept firing frames; {meta['n_powered']:,} powered >= {POWERED}); "
             f"named (>= 1 significant term) {meta['n_named']:,} ({meta['n_named_powered']:,} of the powered). "
             f"Zone-specific atoms: {meta['zone_specific']['named']} of {meta['zone_specific']['n']} named.",
             f"\nAgreement with caption channel A: {json.dumps(null_rep)}",
             "\n| atom | fire | top-5 (z) | n sig | channel A top | badge |", "|---|---|---|---|---|---|"]
    for r in SS[SS.zone_specific].sort_values("top_z", ascending=False).head(60).itertuples():
        t5 = " · ".join(f"{x.term} ({x.z:.1f})" for x in ST[ST.atom == r.atom].sort_values("rank").itertuples())
        lines.append(f"| a{r.atom} | {r.n_firing_kept:,} | {t5} | {r.n_sig} | {r.chanA_top} | {r.chanA_badge} |")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(lines) + "\n")
    log(f"DONE: {json.dumps({k: v for k, v in meta.items() if k not in ('selector', 'vocabulary')})}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "run"])
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    return cmd_battery(a) if a.cmd == "battery" else cmd_run(a)


if __name__ == "__main__":
    raise SystemExit(main())
