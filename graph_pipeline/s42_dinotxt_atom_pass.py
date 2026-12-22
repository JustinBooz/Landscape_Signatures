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
  * statistic = the certified bridge's frame-level CONTRAST (dinotxt_bridge.annotate,
    verbatim in form): d_t = cos(t, mean ON frame) - cos(t, corpus reference), the
    reference = the mean over a 300,000-frame kept sample; RANKING by the hub-
    corrected z_t = d_t / sd_null_t(N) where sd_null_t(N) is the per-term spread of
    d_t over random kept frame sets of the same size N (the per-term reference the
    channel-B hygiene amendment introduced; hub terms with large corpus-wide
    similarity get their own scale). Significant at z >= 3 (registered convention);
    top-5 by z reported; raw d_t kept beside it. Measured vocabulary only (rule 2:
    the 11,571-term inventory embedded by the released text tower,
    `region_terms/vocabulary.parquet` + `text_full_matrix.npy`). Ø: no prompts;
    terms verbatim; static audit.
  * agreement with the certified caption channel A (rule 5; `regional_atoms/
    terms.parquet`, `language.parquet`): overlap@10 and Spearman ρ over the
    atom's channel-A terms, published as distributions; DECOY NULL = channel-A
    term lists shuffled across atoms within deciles of atom firing frequency
    (500 draws) — an atom's agreement is `beats_null` if above its 95th quantile.
    Disagreements are listed, never reconciled.
Certification (photograph content only — user directive 2026-09-01; no geodata).
  The INSTRUMENT (cos(term, DINO.txt global) on the measured vocabulary) is the
  certified bridge's — its marker is required. `battery` certifies the atom-pass
  CODE PATH and calibrates its null, and CHARACTERISES (never gates) the resolving
  power at atom level:
   gate A  planted-by-cosine pseudo-atoms (ON = the 1,000 caption frames closest to
           t): median rank of t <= 25 and >= 75 % of the 24 terms within the top-100
           (a scrambled pairing gives ~5,000 — F17); the rank distribution itself is
           published as the resolving power, not gated;
   gate B  null calibration — over 200 random 1,000-frame kept sets the fraction
           of (set, term) pairs at z >= 3 must be <= 1 % (0.13 % under normality);
   report  ANY-lineage pseudo-atoms (ON = caption frames where any lineage named
           the term, OFF = none did): per-term AUC of cos(term, frame) and the
           term's rank under z_t, for the bridge's registered draw (terms named on
           >= 120 frames incl. the ubiquitous head) and a specific draw (120 frames
           .. 10 % of the caption frames) — the instrument's power at atom level,
           published with the results ("characterize, don't gate").
  Marker `DINOTXT_ATOM_PASS_CERTIFIED.marker` (sha-pinned); `run` refuses without it.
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
TEXT_DIR = os.environ.get("S42_TEXT_DIR", os.path.join(VITL, "region_terms"))   # F17: fingerprinted matrices only (see vocabulary())
TERMS_A = os.path.join(B7, "regional_atoms", "terms.parquet")
LANG_A = os.path.join(B7, "regional_atoms", "language.parquet")
ATOM_CLASS = os.path.join(B7, "regional_atoms", "atom_layer_class.parquet")
CAPTION = os.path.join(R, "v2_data", "caption_campaign")
BRIDGE_MARKER = os.path.join(B7, "dinotxt_bridge", "DINOTXT_BRIDGE_CERTIFIED.marker")
MARKER = os.path.join(OUT, "DINOTXT_ATOM_PASS_CERTIFIED.marker")
D = 2048
TOP_N, MIN_TEST, POWERED = 1000, 100, 1000
SAMPLE_N, N_NULL_SETS, Z_SIG, TOP = 300_000, 200, 3.0, 5
NULL_SIZES = (100, 1000)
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


def _vocab_sha1(terms):
    # recipe shared with s37 (patch session, 2026-09-06): sha1 of "\n".join(terms), utf-8, no trailing newline
    return hashlib.sha1("\n".join(str(t) for t in terms).encode("utf-8")).hexdigest()


def vocabulary():
    """The measured vocabulary + its text matrix. Audit F17 (2026-09-06): a text
    matrix is consumable ONLY with a meta carrying the sha of the vocabulary it was
    built for (region_terms' matrices were kept across a vocabulary rebuild and
    their rows pointed at other terms). Reads OUT/text_full_matrix.npy (built by
    scripts/one_off/build_text_matrix.py) and refuses on any mismatch."""
    voc = pd.read_parquet(VOCAB)
    assert (voc.term_id.to_numpy() == np.arange(len(voc))).all()
    terms = voc.term.to_numpy().astype(str)
    tp = os.path.join(TEXT_DIR, "text_full_matrix.npy"); mp = os.path.join(TEXT_DIR, "text_full_matrix_meta.json")
    if not (os.path.exists(tp) and os.path.exists(mp)):
        raise SystemExit(f"REFUSED: no vocabulary-fingerprinted text matrix at {tp} (region_terms `text-matrices`, "
                         f"or scripts/one_off/build_text_matrix.py --vocab {VOCAB} --out {TEXT_DIR})")
    meta = json.load(open(mp))
    if meta.get("vocab_sha1") != _vocab_sha1(terms):
        raise SystemExit("REFUSED: text matrix was built for a different vocabulary order/content "
                         f"(meta sha {str(meta.get('vocab_sha1'))[:12]} != current) — rebuild it")
    T = unit(np.load(tp).astype(np.float32), axis=1)
    assert len(T) == len(voc), (T.shape, len(voc))
    return terms, T


def text_matrix_path():
    return os.path.join(TEXT_DIR, "text_full_matrix.npy")


def pass_stats(force=False):
    """corpus reference mu, per-term corpus mean/sd of cos(t, x), and the per-term
    null spread of the contrast d_t over random kept sets of sizes NULL_SIZES —
    all on a seeded 300k sample of the 7B selector-kept rows; cached."""
    p = os.path.join(OUT, "pass_stats.npz")
    if os.path.exists(p) and not force:
        z = np.load(p)
        if "sd_null" in z:
            return {k: z[k] for k in z.files}
    from interrogation import sae_fitpath as FP
    terms, T = vocabulary()
    mask, _ = FP.train_selector("7b_v2")
    kept = np.flatnonzero(mask)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(kept, SAMPLE_N, replace=False))
    G = global_mmap()
    X = np.empty((len(idx), D), np.float32)
    for s in range(0, len(idx), 50_000):
        X[s:s + 50_000] = unit(np.asarray(G[idx[s:s + 50_000]], np.float32))
    mu = X.mean(0, dtype=np.float64)
    s1 = np.zeros(len(terms)); s2 = np.zeros(len(terms))
    for s in range(0, len(X), 20_000):
        C = X[s:s + 20_000] @ T.T
        s1 += C.sum(0, dtype=np.float64); s2 += (C.astype(np.float64) ** 2).sum(0)
    m_t = s1 / len(X); sd_t = np.sqrt(np.maximum(s2 / len(X) - m_t ** 2, 1e-12))
    # null sets: random kept sets of size n -> contrast d_t; per-term sd over N_NULL_SETS sets
    sd_null = np.zeros((len(NULL_SIZES), len(terms)))
    for k, n in enumerate(NULL_SIZES):
        Dm = np.empty((N_NULL_SETS, D), np.float64)
        for j in range(N_NULL_SETS):
            Dm[j] = X[rng.choice(len(X), n, replace=False)].mean(0, dtype=np.float64) - mu
        Cn = Dm @ T.T.astype(np.float64)                       # (sets, V)
        sd_null[k] = np.maximum(Cn.std(0), 1e-12)
    os.makedirs(OUT, exist_ok=True)
    out = {"mu": mu, "m_t": m_t, "sd_t": sd_t, "sd_null": sd_null, "null_sizes": np.array(NULL_SIZES),
           "sample_rows": idx, "n_kept": np.array(len(kept))}
    np.savez(p, **out)
    log(f"pass stats: mu, per-term reference and null-set spreads (sizes {NULL_SIZES}, {N_NULL_SETS} sets) "
        f"from {len(idx):,} kept rows (of {len(kept):,}); sd ratio 100/1000 median "
        f"{np.median(sd_null[0] / sd_null[1]):.2f} (sqrt(10) = 3.16 if 1/sqrt(N))")
    return out


def sd_null_for(ps, n):
    """per-term null sd of d_t for an ON set of size n: 1/sqrt(N) scaling anchored on
    the nearest measured size (validated by the 100 vs 1000 ratio in pass_stats)."""
    sizes = ps["null_sizes"]; k = int(np.argmin(np.abs(np.log(sizes) - np.log(max(n, 1)))))
    return ps["sd_null"][k] * np.sqrt(sizes[k] / max(n, 1))


def score_sets(T, A, n_top, ps):
    """A: (K, D) mean ON vectors; n_top: (K,) set sizes -> d (V, K) raw contrast, z (V, K)."""
    Dm = (np.asarray(A, np.float64) - ps["mu"][None, :])           # (K, D)
    d = (Dm @ T.T.astype(np.float64)).T                            # (V, K)
    z = np.empty_like(d)
    for j in range(d.shape[1]):
        z[:, j] = d[:, j] / sd_null_for(ps, int(n_top[j]))
    return d.astype(np.float32), z.astype(np.float32)


def top_terms(terms, d_k, z_k, top=TOP):
    order = np.argsort(-z_k, kind="stable")
    sig = z_k >= Z_SIG
    rows = [{"rank": r + 1, "term": str(terms[i]), "d": float(d_k[i]), "z": float(z_k[i]),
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


def _auc(sp, sn):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([sp, sn]))
    return float((r[:len(sp)].sum() - len(sp) * (len(sp) + 1) / 2) / (len(sp) * len(sn)))


def _planted_sets(seen, all_rows, draw, n_cap):
    ranked = [t for t, s in sorted(seen.items(), key=lambda kv: -len(kv[1]))
              if len(s) >= 120 and len(t) > 2 and (draw == "bridge" or len(s) <= 0.10 * n_cap)]
    return ranked[:6] + ranked[len(ranked) // 4:len(ranked) // 4 + 6] + ranked[len(ranked) // 2:len(ranked) // 2 + 6] + ranked[-6:]


def cmd_battery(a):
    os.makedirs(OUT, exist_ok=True)
    terms, T = vocabulary()
    vocab = set(terms); tid = {t: i for i, t in enumerate(terms)}
    ps = pass_stats()
    G = global_mmap()
    seen = {t: s for t, s in caption_frames_by_term().items() if t in vocab}
    fr = pd.read_parquet(os.path.join(CAPTION, "frames.parquet"), columns=["row"])
    cap_rows = np.sort(fr.row.to_numpy(np.int64)); all_rows = set(int(r) for r in cap_rows)
    n_cap = len(cap_rows)
    Xc = unit(np.asarray(G[cap_rows], np.float32))                       # caption frames (pilot scope)
    rng = np.random.default_rng(SEED)
    rep = {"code_sha1": _sha(), "n_terms_vocab": int(len(terms)), "n_caption_frames": int(n_cap),
           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    # ---- gate A (code path): planted-by-cosine pseudo-atoms — ON = the 1,000 caption frames with the
    # highest cos to t; the pipeline must put t near the top. Bar: median rank <= 25 AND >= 75 % of the 24
    # planted terms within the top-100 (a scrambled term<->row pairing gives ranks ~5,000; F17). The exact
    # rank distribution is the instrument's resolving power at atom level and is published, not gated.
    cand = _planted_sets(seen, all_rows, "specific", n_cap); n_top = np.full(len(cand), TOP_N)
    Ac = np.zeros((len(cand), D), np.float64)
    for j, t in enumerate(cand):
        top = np.argsort(-(Xc @ T[tid[t]]))[:TOP_N]
        Ac[j] = Xc[top].mean(0)
    dc, zc = score_sets(T, Ac, n_top, ps)
    ranksA = np.array([int(np.flatnonzero(np.argsort(-zc[:, j], kind="stable") == tid[t])[0]) + 1 for j, t in enumerate(cand)])
    rep["gate_A_planted_by_cos"] = {"terms": cand, "ranks": ranksA.tolist(), "median_rank": float(np.median(ranksA)),
                                    "frac_top10": float((ranksA <= 10).mean()), "frac_top100": float((ranksA <= 100).mean()),
                                    "bar": "median rank <= 25 AND >= 75 % within top-100",
                                    "pass": bool(np.median(ranksA) <= 25 and (ranksA <= 100).mean() >= 0.75)}
    # ---- gate B: null calibration on random kept sets ----
    z_ = np.load(os.path.join(OUT, "pass_stats.npz"))["sample_rows"]
    Xs_idx = z_[rng.choice(len(z_), 200 * 1000, replace=True)]
    fracs = []
    Bm = np.zeros((200, D), np.float64)
    for j in range(200):
        rows = np.sort(Xs_idx[j * 1000:(j + 1) * 1000])
        Bm[j] = unit(np.asarray(G[rows], np.float32)).mean(0)
    dn, zn = score_sets(T, Bm, np.full(200, 1000), ps)
    frac_sig = float((zn >= Z_SIG).mean())
    rep["gate_B_null_calibration"] = {"n_sets": 200, "set_size": 1000, "frac_z_ge_3": frac_sig,
                                      "z_sd": float(zn.std()), "pass": bool(frac_sig <= 0.01)}
    # ---- characterisation: ANY-lineage pseudo-atoms, both draws ----
    char = {}
    for draw in ("bridge", "specific"):
        cand = _planted_sets(seen, all_rows, draw, n_cap)
        A = np.zeros((len(cand), D), np.float64); n_top = np.zeros(len(cand), int); aucs = []
        for j, t in enumerate(cand):
            on = np.array(sorted(seen[t])); on = on[rng.permutation(len(on))[:TOP_N]]
            off_pool = np.array(sorted(all_rows - seen[t]))
            if len(off_pool) < 50:
                aucs.append(np.nan); n_top[j] = len(on); A[j] = unit(np.asarray(G[np.sort(on)], np.float32)).mean(0); continue
            off = off_pool[rng.permutation(len(off_pool))[:TOP_N]]
            Xon = unit(np.asarray(G[np.sort(on)], np.float32)); Xoff = unit(np.asarray(G[np.sort(off)], np.float32))
            A[j] = Xon.mean(0); n_top[j] = len(on)
            aucs.append(_auc(Xon @ T[tid[t]], Xoff @ T[tid[t]]))
        d, z = score_sets(T, A, n_top, ps)
        res = []
        for j, t in enumerate(cand):
            order = np.argsort(-z[:, j], kind="stable")
            res.append({"term": t, "n_frames": len(seen[t]), "auc": aucs[j],
                        "rank_z": int(np.flatnonzero(order == tid[t])[0]) + 1, "z": float(z[tid[t], j]),
                        "top5_z": [str(terms[i]) for i in order[:5]]})
        au = np.array([r["auc"] for r in res], float); rk = np.array([r["rank_z"] for r in res])
        char[draw] = {"terms": res, "median_auc": float(np.nanmedian(au)), "frac_auc_gt_055": float(np.nanmean(au > 0.55)),
                      "rank_median": float(np.median(rk)), "frac_rank_le_10": float((rk <= 10).mean()),
                      "frac_rank_le_50": float((rk <= 50).mean()),
                      "bridge_gate_would_pass": bool(np.nanmedian(au) > 0.65 and np.nanmean(au > 0.55) >= 0.75)}
        log(f"characterisation [{draw}]: median AUC {char[draw]['median_auc']:.3f}, AUC>0.55 {char[draw]['frac_auc_gt_055']:.2f}, "
            f"rank median {char[draw]['rank_median']:.0f}, top-10 {char[draw]['frac_rank_le_10']:.2f}, top-50 {char[draw]['frac_rank_le_50']:.2f}")
    rep["characterisation"] = char
    ok = rep["gate_A_planted_by_cos"]["pass"] and rep["gate_B_null_calibration"]["pass"]
    rep["verdict"] = {"pass": bool(ok), "gates": ["A planted-by-cos: median rank <= 25 & >= 75 % top-100", "B null frac z>=3 <= 1 %"],
                      "characterisation_is_non_gating": True}
    with open(os.path.join(OUT, "battery_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    log(f"gate A planted-by-cos ranks {ranksA.tolist()} (median {np.median(ranksA):.0f}, top-100 {(ranksA <= 100).mean():.2f}); gate B frac z>=3 {frac_sig:.4f} (z sd {zn.std():.2f})")
    if ok:
        with open(MARKER, "w") as f:
            json.dump({"code_sha1": _sha(), "verdict": rep["verdict"], "at": rep["at"]}, f, indent=1)
        log("BATTERY PASS — marker written")
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    log("BATTERY FAIL")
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
    ps = pass_stats()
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
    corr = np.zeros((len(terms), len(atoms)), np.float32); z = np.zeros_like(corr)   # corr := raw contrast d
    for s in range(0, len(atoms), 4096):
        c_, z_ = score_sets(T, A[s:s + 4096], n_top[atoms[s:s + 4096]], ps)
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
               "top_term": tt[0]["term"], "top_z": tt[0]["z"], "top_d": tt[0]["d"], "n_sig": n_sig,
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
            "n_powered": int(SS.powered.sum()), "n_named_z3_vacuous_at_N1000": int(SS.named.sum()),
            "n_named_powered": int((SS.named & SS.powered).sum()),
            "zone_specific": {"n": int(len(zs)), "named": int(zs.named.sum()), "powered": int(zs.powered.sum())},
            "statistic": "bridge frame-level contrast d_t = cos(t, mean ON) - cos(t, corpus reference); z_t = d_t / per-term null sd over random kept sets of size N (200 sets at 100 and 1000, 1/sqrt(N) scaling); z >= 3",
            "vocabulary": {"n_terms": int(len(terms)), "text_matrix": os.path.relpath(text_matrix_path(), HERE),
                           "vocab_sha1": _vocab_sha1(terms)},
            "selector": str(sel_prov)[:300], "agreement": null_rep, "o_audit": aud, "code_sha1": _sha(),
            "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    lines = [f"# DINO.txt atom pass — 7B CLS dictionary ({meta['at']})",
             f"\nTested {meta['n_atoms_tested']:,} atoms (>= {MIN_TEST} kept firing frames; {meta['n_powered']:,} powered >= {POWERED}); "
             # 2026-09-20: the key was renamed to `n_named_z3_vacuous_at_N1000` (the bar clears every atom, so the
             # count is not naming evidence) and this report line was not updated, so the module raised KeyError at
             # its last statement on every run after the rename. Same number, current name; nothing statistical moved.
             f"named (>= 1 significant term; VACUOUS — the bar clears every atom) {meta['n_named_z3_vacuous_at_N1000']:,} ({meta['n_named_powered']:,} of the powered). "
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
