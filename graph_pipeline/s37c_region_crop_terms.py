#!/usr/bin/env python
"""s37c_region_crop_terms — SOURCE 3 (prereg `v2/region_crop_captions_prereg.md`; its Amendment 1, drafted 2026-09-21,
awaits the user's approval): TERMS DESCRIBING EACH ATOM'S CROP SET, from prompt-free captions of region crops.

Output labelling (2026-09-21): "Terms describing each atom's crop set (enriched in the atom's crops vs random crops;
exact test on one crop per capture sequence, within capture strata), placed against the same test on random-dictionary
crops (lattice8_vitl_m32768_k64_s0_random)". A distinctive term is a word the captioners use more often for these crops
than for random crops of the same capture strata; it is not evidence that the atom IS that element. The per-term
family-wise p is NOMINAL (it assumes distinct capture sequences are independent); the number of distinctive terms is
read only against the random-dictionary band. Both caption families were read by exploratory pilots on 2026-09-21, so
every result is EXPLORATORY; only the registered held-out test (assessment Step 4) may produce a validated result.

Per atom (atoms_selected.parquet, every core atom gets a row) and captioner family f in {molmo2, gemma4, union}:
  validity   the last `type == caption` record per image_uid (legc_corpus_extract supersession); a caption is excluded
             from ON and OFF alike when s30_refusal_readout.classify() says degenerate / unreadable / refusal_prose (J1,
             registered; 'disclaimer' stays in) or when the whole caption is one JSON block, closed or cut off by
             the token limit (J2), each per the approval file. union = crops with a valid caption in BOTH families;
             union presence = OR of the two families.
  units      the test runs on CAPTURE-SEQUENCE UNITS: one crop per seq_key, the crop with the lowest sha1(crop_id) among
             the valid crops of that sequence (a caption-independent choice). ON = the atom's units; OFF = one valid
             control crop per control sequence, minus every sequence the atom's crops come from (ON and OFF share no
             sequence). Reason (review 2026-09-21, measured on gemma4): two crops of one atom from one sequence (75 % the
             same frame) share rare words 39.9x more often than chance, so crop-level permutations let a null atom pick
             up 'distinctive' rare terms from the pairing alone (25 % of null atoms at the measured strength). All valid
             crops are still reported descriptively (n_on_valid, on_rate_all_crops, top2_sequence_share).
             Vocabulary = terms present in >= 20 crops with a valid caption (either family), sorted, sha-stamped.
  test       exact one-sided enrichment: Y_w = sum over capture strata s (source x image_type) of Hypergeometric(N_s, K_sw,
             n_s) (labels permuted within strata; S = 1 is the one-sided Fisher test); s_w = -log P(Y_w >= y_w);
             Westfall-Young single-step minP over B = 200 within-stratum permutations of the units shared by all terms,
             one family for the kept vocabulary and one for the user-approved discard vocabulary; distinctive =
             p_FWER <= 0.05 AND delta > 0, p_FWER reported as p_fwer_nominal. Effect size delta = Haldane-Anscombe log
             odds ratio (+1/2 per cell = Jeffreys), full Woolf SE, delta_lo95 = delta - 1.6449 SE (reported). Terms are
             ORDERED by the test's own exact score s_w (then term id). No corpus prior, no a0, np.abs nowhere.
  capture_mix_only  distinctive with ONE stratum but not within the capture strata (reported separately).
  second contrast   the same test against <= 5,000 units (one valid crop per sequence) of other atoms' crops, outside the
             atom's sequences: distinctive_vs_other_atoms; a term distinctive only against random crops is `scene_level`.
  capture halves    per seq_half, the atom's units of that half against OFF, ranked by the exact stratified score s_w
             among kept terms with delta > 0 that occur in the half; top-10 stored as {f}_top_half0 / {f}_top_half1
             (s37d measures their precision on the OTHER half); a distinctive term in both is
             reproduced_across_capture_halves. (Ranking by delta_lo95, used until 2026-09-21 evening, favoured terms seen
             in 1-2 crops and 0 controls: 1 of 50 vs 0 of 5,000 gives delta_lo95 3.02, above a planted 30 %-vs-2 % term
             at 2.53; battery S37C-20 checks the exact-score ranking on the measured long-tail spectrum.)
  channel B  the channel-B RANKING, atom_terms_channel_b.parquet, ranked_terms[:10], read by rank only (n_sig, sig_terms
             and z_top are never read: its bar clears 32,768 of 32,768 atoms); identity-checked against the store's
             dictionary config. agrees_with_channel_b_ranking = name_match.agree (unchanged) on each family's
             distinctive_vs_other_atoms set, shown beside a derangement band (the same rule on 50 other atoms' rankings);
             agrees_in_both_families; the union version is descriptive only. {f}_agrees_with_channel_b_ranking_via_
             filtered_terms lists agreements that exist only through terms the approved discard set aside.
  band       the same unit test on in-pool random-dictionary crop sets (s37c_random_band; arm 'in_pool', INTERIM, likely
             upward-biased): per atom and family the 50 nearest random sets on z-scored (n_test_units, coherence,
             top_sequence_share, ugc_share) give band_q05 / q50 / q95 / percentile / extrapolated for n_distinctive and
             n_distinctive_vs_other_atoms; each term carries h(w), its hit rate among random sets (a badge, never a filter).
  discard    terms the USER approved for discard (config/s37c_discard_approved_<store>.yaml, scoped to one store by
             name and realpath, sha-matched to terms/discard/discard_candidates.parquet from s37c_discard_candidates.py;
             only terms the criteria proposed under the approved caption-exclusion outcome can be set aside, with the
             criteria of the candidates file as reasons) are tested in their own family-wise family and reported in
             {f}_filtered_terms / {f}_filtered_reasons; nothing is deleted.

CHANGES 2026-09-21 (user: "fix it. that includes filtering/correcting the analysis to discard generic/junk/capture-
nuissance terms"; defects recorded as results_1_audit F30):
  1. Source 2 no longer reads atom_terms_channel_b_validation.parquet (the split-half bar F20 withdrew, regenerated by the
     F26 run); the channel-B ranking is read by rank only; the silent `{}` fallback is gone (a missing file refuses).
  2. The Fightin'-Words z (pole_terms.fw_z) with a0 = n_ON and the two-sided |z| maxT bar is replaced by the exact
     stratified minP test above (local to this file; pole_terms is no longer imported). The old bar was set by common
     terms' large negative z under a0 = n_ON; the earlier attribution to 'image' was wrong (an A5 stop word).
  3. Presence is sparse (scipy CSR) instead of dense crops x vocab uint8 (~21-38 GB); atoms run in S37C_WORKERS (4)
     forked single-threaded workers; per-unit RNG default_rng([SEED, atom, family, contrast]).
  4. ON and OFF are disjoint; the union uses only crops valid in both families; refusal / JSON-only captions are out.
  5. The atom list is atoms_selected.parquet (an atom without crops gets a row, reason 'no_crops').
  6. Discard list applied only after the user's approval, reported separately; random-dictionary band; --out interim
     runs; JSON marker; code_sha pins every file the statistic uses; battery rewritten (S37C-1..20, plus a
     discard-helper arm and a constants arm), deterministic and self-contained (measured rates are in-code literals).
  7. Renames: validated -> distinctive; validated_strict -> distinctive_vs_other_atoms; random_only -> scene_level;
     reproduced -> reproduced_across_capture_halves; two_witness -> agrees_with_channel_b_ranking; source2_terms ->
     channel_b_rank_terms. The report never uses the words name / validated name / two-witness name / certified name.
  8. New subcommand `band` (the random-dictionary band as its own resumable step); the final run also refuses while
     terms/HOLD_S37C_TERMS exists.
  Second review, same day (evening): capture-sequence units (above; battery S37C-19 at the measured pair dependence);
  exact-score ranking of the half top-10s and of the displayed terms (S37C-20); the approval refuses a discard of a
  term the criteria never proposed and takes its reasons from the candidates file; the approval is scoped per store;
  a store that does not meet the input contract (the s40c masked-crop store) refuses with the missing columns / files;
  agreements that exist only through set-aside terms are listed; marker schema 3.
Usage (from graph_pipeline/, CUDA_VISIBLE_DEVICES=; S37C_WORKERS, default 4):
  python s37c_region_crop_terms.py battery
  python s37c_region_crop_terms.py band [--out DIR] [--families molmo2,gemma4]   (after s37c_random_band.py select)
  python s37c_region_crop_terms.py run  [--out DIR] [--families molmo2,gemma4] [--n-perm 200]
A run with --out is INTERIM: it never writes into STORE/terms, never writes the marker, and refuses a DIR inside
STORE/terms. A final run (no --out) refuses unless the HOLD file is gone, the battery passed for this code sha,
TARGETED_CAPTIONS_DONE exists, both families are present with >= 98 % of the control crops captioned, and the discard
approval and the band are valid for the current code, vocabulary and approval.
"""
from __future__ import annotations
import os
import sys

if __name__ == "__main__":                      # single-threaded BLAS in the parent and every forked worker
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"

import argparse          # noqa: E402
import ast               # noqa: E402
import hashlib           # noqa: E402
import inspect           # noqa: E402
import json              # noqa: E402
import re                # noqa: E402
import time              # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.special import gammaln  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from name_match import agree                              # noqa: E402  (the ONE containment rule, unchanged)
from s30_refusal_readout import classify                  # noqa: E402  (the registered refusal classifier)
import s37c_discard_candidates as DC                      # noqa: E402  (candidate criteria; applied only after approval)
import s37c_random_band as RB                             # noqa: E402  (random sets + matching features; no test here)

STORE = os.environ.get("CAPTION_STORE", os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_crops"))
OUT = os.path.join(STORE, "terms")
VITL = os.path.join(HERE, "outputs_v2_vitl")
CHB_DIR = os.path.join(VITL, "region_terms")               # = s37_region_terms.OUT (S37_ALLOW_PARTIAL unset)
CHB_RANKING = os.path.join(CHB_DIR, "atom_terms_channel_b.parquet")
CHB_META = os.path.join(CHB_DIR, "channel_b_meta.json")
LEGC_MODULE = os.path.join(HERE, "legc_caption_concept.py")
LEGC_MARKER = os.path.join(HERE, "outputs_synthetic", "caption_concept_battery", "CAPTION_CONCEPT_BATTERY_CERTIFIED.marker")
N_CROP, SEQ_CAP, MIN_CROP, N_CONTROL = 100, 2, 30, 5000   # = s37c_region_crop_select (asserted by AST in the battery)
VOCAB_FLOOR, B_PERM, ALPHA, K, SEED = 20, 200, 0.05, 10, 20260915
C_PRIOR, Z95 = 0.5, 1.6449
N_OFF2, N_BAND_MATCH, N_DERANGE = 5000, 50, 50
CTRL_COVERAGE_MIN = 0.98
FAMILIES = ("molmo2", "gemma4")
ALL_FAMS = ("molmo2", "gemma4", "union")
STATISTIC = "exact-stratified-minP-sequence-units-v2"
MARKER_SCHEMA = 3
EXCLUDED_CLASSES = ("degenerate", "unreadable", "refusal_prose")
BAND_STATS = ("n_distinctive", "n_distinctive_vs_other_atoms")
CODE_FILES = ("s37c_region_crop_terms.py", "s37c_discard_candidates.py", "s37c_random_band.py", "name_match.py",
              "s30_refusal_readout.py", "s37c_region_crop_select.py")
SAMPLE_COLUMNS = ("crop_id", "is_control", "atoms", "source", "image_type", "seq_key", "seq_half", "region_row")
TITLE = ("Terms describing each atom's crop set (enriched in the atom's crops vs random crops; exact test on one crop per "
         "capture sequence, within capture strata), placed against the same test on random-dictionary crops "
         "(lattice8_vitl_m32768_k64_s0_random)")


def log(m):
    print(f"[s37c-terms {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha1_file(path):
    return RB.sha1_file(path)


def code_sha():
    """sha1 over every file the statistic uses: this file, the two helpers, name_match, s30_refusal_readout, the
    registered _degenerate_output source, s38's capture_partition source (used by the helper) and the selector."""
    import vlm_ablation
    h = hashlib.sha1()
    for f in CODE_FILES:
        h.update(f.encode() + b"\0" + open(os.path.join(HERE, f), "rb").read() + b"\0")
    h.update(inspect.getsource(vlm_ablation._degenerate_output).encode())
    h.update(DC.capture_partition_source().encode())
    return h.hexdigest()


# ============================================================================================ the statistic (local)
def effect(y_on, y_off, n_on, n_off, c=C_PRIOR):
    """Haldane-Anscombe log odds ratio (+c per cell) with the full Woolf SE -> delta, se, delta_lo95, z."""
    y_on = np.asarray(y_on, np.float64); y_off = np.asarray(y_off, np.float64)
    a, b, d, e = y_on + c, n_on - y_on + c, y_off + c, n_off - y_off + c
    delta = np.log(a) - np.log(b) - np.log(d) + np.log(e)
    se = np.sqrt(1 / a + 1 / b + 1 / d + 1 / e)
    return delta, se, delta - Z95 * se, delta / se


def _lnC(a, b):
    ok = (b >= 0) & (b <= a)
    out = gammaln(a + 1.0) - gammaln(np.where(ok, b, 0) + 1.0) - gammaln(np.where(ok, a - b, 0) + 1.0)
    return np.where(ok, out, -np.inf)


def _pmf(K, N, n):
    y = np.arange(n + 1, dtype=np.float64)[None, :]; K = np.asarray(K, np.float64)[:, None]
    return np.exp(_lnC(K, y) + _lnC(N - K, n - y) - _lnC(float(N), float(n)))


def hyper_log_sf(K_s, N_s, n_s):
    """T[w, y] = log P(Y_w >= y); K_s (S, V), N_s (S,), n_s (S,); S = 1 is the unstratified one-sided Fisher tail.
    Several strata = the exact conditional law given the stratum margins (convolution), once per distinct pattern."""
    K_s = np.atleast_2d(np.asarray(K_s, np.int64)); N_s = np.atleast_1d(N_s); n_s = np.atleast_1d(n_s)
    keep = n_s > 0; K_s, N_s, n_s = K_s[keep], N_s[keep], n_s[keep]
    pat, inv = np.unique(K_s.T, axis=0, return_inverse=True)
    out = None
    for s in range(len(n_s)):
        q = _pmf(pat[:, s], int(N_s[s]), int(n_s[s]))
        if out is None:
            out = q; continue
        new = np.zeros((len(pat), out.shape[1] + q.shape[1] - 1))
        for k in range(q.shape[1]):
            new[:, k:k + out.shape[1]] += out * q[:, k:k + 1]
        out = new
    sf = np.cumsum(out[:, ::-1], axis=1)[:, ::-1]
    return np.log(np.clip(sf, 1e-300, 1.0))[np.asarray(inv).ravel()]


def perm_on_counts(P, on_mask, sc, B, rng):
    """(B, V) ON counts under B within-stratum label permutations, the same draws for every term."""
    N = P.shape[0]; O = np.zeros((N, B), np.float32)
    groups = [np.flatnonzero(sc == s) for s in np.unique(sc)]
    for b in range(B):
        for g in groups:
            k = int(on_mask[g].sum())
            if k:
                O[rng.choice(g, k, replace=False), b] = 1.0
    return np.rint(np.asarray(P.T @ O).T).astype(np.int64)


def fwer_p(s_null_sel, s_obs_sel, B):
    """Single-step minP: p = (1 + #{b : max_w s_null[b, w] >= s_obs}) / (B + 1); ties count against (conservative)."""
    m = np.sort(s_null_sel.max(1))
    return (1.0 + B - np.searchsorted(m, s_obs_sel, side="left")) / (B + 1.0)


def _empty_result(n_on, n_off):
    z = np.zeros(0)
    return dict(term_idx=np.zeros(0, np.int64), y_on=np.zeros(0, np.int64), K=np.zeros(0, np.int64), n_on=n_on, n_off=n_off,
                log10p_exact=z, p_fwer=z, delta=z, se=z, delta_lo95=z, z=z, kept=np.zeros(0, bool), sig=np.zeros(0, bool),
                null_argmax=None)


def enrichment(P, on_mask, strata, keep_col, B, rng, diag=False):
    """P: CSR (n_on + n_off, V) 0/1 of ONE family over ON u OFF; strata: codes (all equal = unstratified); keep_col (V,)
    bool = not on the APPROVED discard list. Kept and discarded terms are separate family-wise families sharing the same
    B draws. Returns per live term (K > 0): counts, -log10 exact p, family-wise p, effect sizes, `sig`.
    log10p_exact is -log10 P(Y >= y) (positive)."""
    P = sparse.csr_matrix(P, dtype=np.float32)
    on_mask = np.asarray(on_mask, bool); n_on = int(on_mask.sum()); n_off = int((~on_mask).sum())
    K = np.rint(np.asarray(P.sum(0)).ravel()).astype(np.int64); live = np.flatnonzero(K > 0)
    if n_on == 0 or len(live) == 0:
        return _empty_result(n_on, n_off)
    P = P[:, live].tocsr(); K = K[live]; kc = np.asarray(keep_col, bool)[live]
    y_on = np.rint(np.asarray(P[on_mask].sum(0)).ravel()).astype(np.int64)
    lev, sc = np.unique(np.asarray(strata), return_inverse=True); sc = np.asarray(sc).ravel()
    G = sparse.csr_matrix((np.ones(len(sc)), (sc, np.arange(len(sc)))), shape=(len(lev), len(sc)))
    K_s = np.rint((G @ P).toarray()).astype(np.int64)
    N_s = np.bincount(sc, minlength=len(lev)); n_s = np.bincount(sc, weights=on_mask.astype(float), minlength=len(lev)).astype(np.int64)
    T = hyper_log_sf(K_s, N_s, n_s)                                   # (V_live, n_on + 1)
    w = np.arange(len(live)); s_obs = -T[w, y_on]
    Y = perm_on_counts(P, on_mask, sc, B, rng); s_null = -T[w[None, :], Y]
    p_fwer = np.ones(len(live))
    for sel in (kc, ~kc):
        if sel.any():
            p_fwer[sel] = fwer_p(s_null[:, sel], s_obs[sel], B)     # signed, one-sided; never np.abs
    arg = live[np.flatnonzero(kc)[s_null[:, kc].argmax(1)]] if (diag and kc.any()) else None
    delta, se, lo, z = effect(y_on, K - y_on, n_on, n_off)
    return dict(term_idx=live, y_on=y_on, K=K, n_on=n_on, n_off=n_off, log10p_exact=s_obs / np.log(10), p_fwer=p_fwer,
                delta=delta, se=se, delta_lo95=lo, z=z, kept=kc, sig=(p_fwer <= ALPHA) & (delta > 0), null_argmax=arg)


def wilson(k, n, z=1.96):
    if not n:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float((c - h) / d), float((c + h) / d))


def crop_priority(crop_ids):
    """A deterministic, caption-independent order of the crops: the rank of sha1(crop_id) (ties by position)."""
    h = np.fromiter((int.from_bytes(hashlib.sha1(str(c).encode()).digest()[:8], "big") for c in crop_ids),
                    dtype=np.uint64, count=len(crop_ids))
    o = np.lexsort((np.arange(len(h)), h))
    pr = np.empty(len(h), np.int64); pr[o] = np.arange(len(h))
    return pr


def seq_representatives(idx, seq_key, prio):
    """One crop per capture sequence among the crop indices `idx`: the one with the lowest priority. Sorted indices."""
    idx = np.asarray(idx, np.int64)
    if len(idx) == 0:
        return idx
    s = np.asarray(seq_key)[idx]; o = np.lexsort((np.asarray(prio)[idx], s))
    so = s[o]
    return np.sort(idx[o][np.r_[True, so[1:] != so[:-1]]])


# ============================================================================================ inputs
def store_key(store):
    """The store's name for store-scoped files: the basename of its realpath (region_crops, region_segments, ...)."""
    return os.path.basename(os.path.realpath(store).rstrip(os.sep))


def approval_path(store):
    return os.path.join(REPO, "config", f"s37c_discard_approved_{store_key(store)}.yaml")


def store_contract(p):
    """The inputs s37c / s37d need from a store; returns what is missing (empty = ok)."""
    import pyarrow.parquet as pq
    why = []
    if not os.path.exists(p["sample"]):
        why.append("sample.parquet missing")
    else:
        names = set(pq.read_schema(p["sample"]).names)
        miss = [c for c in SAMPLE_COLUMNS if c not in names]
        if miss:
            why.append(f"sample.parquet lacks columns {miss}")
    for k_ in ("atoms_selected", "select_report"):
        if not os.path.exists(p[k_]):
            why.append(f"{os.path.basename(p[k_])} missing")
    return why


def check_store_contract(p):
    why = store_contract(p)
    if why:
        raise SystemExit(f"[s37c-terms] REFUSE: store {p['store']} does not meet the s37c input contract ({'; '.join(why)}). "
                         "The s40c masked-crop (segment) store needs either s40c to write image_type, region_row, "
                         "atoms_selected.parquet and select_report.json, or its own adapter (strata = source only, no in-pool "
                         "band) registered by a dated amendment of the s40c / native-seeds / activation-seeded preregs")


def store_paths(store=None, out=None, **over):
    store = over.pop("store", None) or store or STORE
    terms = os.path.join(store, "terms")
    p = {"store": store, "terms": terms, "interim": out is not None, "out": out if out is not None else terms,
         "sample": os.path.join(store, "sample.parquet"), "atoms_selected": os.path.join(store, "atoms_selected.parquet"),
         "select_report": os.path.join(store, "select_report.json"), "captions": os.path.join(store, "captions"),
         "cache": os.path.join(store, "caption_terms_cache.parquet"),
         "cache_prov": os.path.join(store, "caption_terms_cache.provenance.json"),
         "captions_done": os.path.join(store, "TARGETED_CAPTIONS_DONE.marker"), "hold": os.path.join(terms, "HOLD_S37C_TERMS"),
         "candidates": os.path.join(terms, "discard", "discard_candidates.parquet"), "approval": approval_path(store),
         "random_sets_dir": os.path.join(terms, "band"),
         "band_dir": os.path.join(out, "band") if out is not None else os.path.join(terms, "band"),
         "battery": os.path.join(terms, "s37c_battery.json"), "marker": os.path.join(terms, "REGION_CROP_TERMS_DONE.marker"),
         "chb_ranking": CHB_RANKING, "chb_meta": CHB_META, "legc_marker": LEGC_MARKER, "legc_module": LEGC_MODULE}
    p.update(over)
    return p


def resolve_out(out, store=None):
    """--out DIR: refuse a DIR that resolves inside STORE/terms (interim results never land beside the registered ones)."""
    if out is None:
        return None
    terms = os.path.realpath(os.path.join(store or STORE, "terms")); real = os.path.realpath(out)
    if real == terms or real.startswith(terms + os.sep):
        raise SystemExit(f"[s37c-terms] REFUSE: --out {out} resolves inside {terms}")
    return real


def parse_families(s):
    fams = [f for f in (s.split(",") if s else FAMILIES) if f]
    bad = [f for f in fams if f not in FAMILIES]
    if bad or not fams:
        raise SystemExit(f"[s37c-terms] REFUSE: unknown families {bad}")
    return [f for f in FAMILIES if f in fams]


def load_channel_b_ranking(path=None, meta_path=None, select_report=None, k=K):
    """The channel-B RANKING, top-k ranked_terms per atom, read by rank only. Refuses a '_validation' path (F20
    withdrew that file), a missing file, or a channel-B config that differs from the store's dictionary config."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    path = path or CHB_RANKING; meta_path = meta_path or CHB_META
    select_report = select_report or os.path.join(STORE, "select_report.json")
    for q in (path, meta_path):
        if "_validation" in str(q):
            raise SystemExit(f"[s37c-terms] REFUSE: {q} is a channel-B VALIDATION file (withdrawn by F20); read the ranking")
    for q in (path, meta_path, select_report):
        if not os.path.exists(q):
            raise SystemExit(f"[s37c-terms] REFUSE: {q} missing")
    meta = json.load(open(meta_path)); sel = json.load(open(select_report))
    if meta.get("config") != sel.get("config"):
        raise SystemExit(f"[s37c-terms] REFUSE: channel-B config {meta.get('config')} != store config {sel.get('config')}")
    t = pq.read_table(path, columns=["atom", "ranked_terms"])
    cols = sorted(t.column_names)
    if cols != ["atom", "ranked_terms"]:
        raise SystemExit(f"[s37c-terms] REFUSE: channel-B read returned columns {cols}")
    rt = pc.list_slice(t["ranked_terms"], 0, k).to_pylist()
    terms = {int(a): [str(x) for x in (r or [])] for a, r in zip(t["atom"].to_pylist(), rt)}
    return {"terms": terms, "sha1": sha1_file(path), "at": meta.get("at"), "config": meta.get("config"),
            "columns_read": cols, "path": path, "k": k}


JSON_FENCED = re.compile(r"^```[a-zA-Z]*\s*[\[{][\s\S]*[\]}]\s*```$")
JSON_FENCE_OPEN = re.compile(r"^```[a-zA-Z]*\s*[\[{]")


def is_json_only(text):
    """J2: the whole stripped caption is one fenced JSON block, or a JSON fence that is never closed (a pointing list cut
    off at the token limit: 458 gemma4 captions on 2026-09-21, which the spec's measured 29,971 includes and its literal
    regex misses), or unfenced text starting with [ or { that parses."""
    s = (text or "").strip()
    if JSON_FENCED.match(s):
        return True
    if JSON_FENCE_OPEN.match(s) and s.count("```") == 1:
        return True
    if s[:1] in ("[", "{"):
        try:
            json.loads(s); return True
        except Exception:
            return False
    return False


def caption_class(text):
    """s30_refusal_readout.classify() label, with 'json_only' for a caption that is only JSON (after the registered
    classes, which take precedence)."""
    c = classify(text)
    if c in EXCLUDED_CLASSES:
        return c
    return "json_only" if is_json_only(text) else c


def read_caption_classes(path, keep_text_for=None, on_json_only=None):
    """{image_uid: class} over the LAST `type == caption` record per uid (legc_corpus_extract supersession), streamed;
    texts kept only for uids in keep_text_for. on_json_only(uid, text) is called for every json_only record (a later
    record of the same uid supersedes it; callers that count must key by uid)."""
    classes, texts = {}, {}
    if not os.path.exists(path):
        return classes, texts
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") != "caption":
                continue
            u = str(r["image_uid"]); t = r.get("text", "")
            classes[u] = caption_class(t)
            if on_json_only is not None and classes[u] == "json_only":
                on_json_only(u, t)
            if keep_text_for is not None and u in keep_text_for:
                texts[u] = t if t is not None else ""
    return classes, texts


def check_cache(p, fams):
    """Cache identity: the provenance extractor sha1 equals the (valid) A5 marker's module sha1, and the cache is newer
    than every arm file it summarises. Returns the cache sha1."""
    for q in (p["cache"], p["cache_prov"], p["legc_marker"]):
        if not os.path.exists(q):
            raise SystemExit(f"[s37c-terms] REFUSE: {q} missing (the terms cache is built by driver stage [4])")
    prov = json.load(open(p["cache_prov"])); mk = json.load(open(p["legc_marker"]))
    if mk.get("module_sha1") != sha1_file(p["legc_module"]):
        raise SystemExit("[s37c-terms] REFUSE: the caption-concept (A5) marker is stale for legc_caption_concept.py")
    if prov.get("extractor_sha1") != mk.get("module_sha1"):
        raise SystemExit(f"[s37c-terms] REFUSE: cache extractor {prov.get('extractor_sha1')} != A5 marker {mk.get('module_sha1')}")
    for f in fams:
        a = os.path.join(p["captions"], f"arm-empty_{f}.jsonl")
        if os.path.exists(a) and os.path.getmtime(p["cache"]) <= os.path.getmtime(a):
            raise SystemExit(f"[s37c-terms] REFUSE: the terms cache is older than {a}")
    return sha1_file(p["cache"])


def build_presence(cache_path, crop_ids, valid, floor):
    """Sparse crop x term presence per family from the cache (pyarrow: list_flatten + list_parent_indices, one shared
    dictionary encoding). Only rows with a valid caption of that family are filled. Vocabulary = terms present in
    >= floor crops of the union of valid rows (a crop counted once), sorted. Refuses when a valid caption is missing
    from the cache. Returns (vocabulary list, {family: CSR uint8 (n_crops, V)}, df over the vocabulary)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tbl = pq.read_table(cache_path, columns=["image_uid", "model", "terms"])
    index = pd.Index(np.asarray(crop_ids, dtype=object)); n = len(crop_ids)
    parts = []
    for f, vmask in valid.items():
        sub = tbl.filter(pc.equal(tbl["model"], f))
        rix = index.get_indexer(np.asarray(sub["image_uid"].to_pylist(), dtype=object))
        inc = np.zeros(n, bool); inc[rix[rix >= 0]] = True
        miss = int((vmask & ~inc).sum())
        if miss:
            raise SystemExit(f"[s37c-terms] REFUSE: {miss} valid {f} captions have no row in the terms cache")
        ok = rix >= 0
        ok[ok] = vmask[rix[ok]]
        terms = sub["terms"].combine_chunks() if isinstance(sub["terms"], pa.ChunkedArray) else sub["terms"]
        par = pc.list_parent_indices(terms).to_numpy(zero_copy_only=False)
        flat = pc.list_flatten(terms)
        k = ok[par]
        parts.append((f, rix[par][k].astype(np.int64), flat.filter(pa.array(k))))
    arrs = [pt[2].cast(pa.large_string()) for pt in parts]
    allt = pa.concat_arrays(arrs) if arrs else pa.array([], pa.large_string())
    enc = pc.dictionary_encode(allt)
    codes = enc.indices.to_numpy(zero_copy_only=False).astype(np.int64); dic = enc.dictionary; nc = len(dic)
    offs = np.cumsum([0] + [len(a) for a in arrs])
    full = {}
    for i, (f, rows, _) in enumerate(parts):
        M = sparse.csr_matrix((np.ones(len(rows), np.int32), (rows, codes[offs[i]:offs[i + 1]])), shape=(n, nc))
        M.sum_duplicates(); M.data[:] = 1
        full[f] = M
    U = None
    for M in full.values():
        U = M.copy() if U is None else U + M
    if U is None:
        return [], {}, np.zeros(0, np.int64)
    U.sum_duplicates(); U.data[:] = 1
    df = np.bincount(U.indices, minlength=nc)
    keep_codes = np.flatnonzero(df >= floor)
    tk = np.asarray(dic.take(pa.array(keep_codes)).to_pylist(), dtype=object)
    o = np.argsort(tk, kind="stable")
    voc = [str(x) for x in tk[o]]; cols = keep_codes[o]
    mats = {f: sparse.csr_matrix(M[:, cols], dtype=np.uint8) for f, M in full.items()}
    return voc, mats, df[cols]


def load_approval(path, candidates_path, families, store=None):
    """The USER's discard decisions for ONE store. Refuses unless the file exists, approved_by == 'user', its `store`
    equals realpath(store), and for every family run: candidates_sha1 equals the sha1 of the current candidates
    parquet, both caption exclusions are decided (approved | rejected), no term decision is pending, every term decided
    is a candidate of that family (the criteria proposed it; a hand-added term refuses), every criterion the file lists
    for a term is one the candidates file gives it, and every candidate term of the approved caption-exclusion outcome
    (exclusion_scenario, DC.scenario_key) has a decision. Reasons are taken from the candidates file, never from the
    yaml. A discard of a term that is a candidate only under the OTHER exclusion outcome is recorded, not applied."""
    import yaml
    if not os.path.exists(path):
        raise SystemExit(f"[s37c-terms] REFUSE: no discard approval at {path} (the user's per-term decisions are required)")
    if not os.path.exists(candidates_path):
        raise SystemExit(f"[s37c-terms] REFUSE: no discard candidates at {candidates_path}")
    y = yaml.safe_load(open(path)) or {}
    if y.get("approved_by") != "user":
        raise SystemExit("[s37c-terms] REFUSE: the discard approval is not approved_by: user")
    if store is not None and os.path.realpath(str(y.get("store", ""))) != os.path.realpath(store):
        raise SystemExit(f"[s37c-terms] REFUSE: the discard approval is for store {y.get('store')!r}, not {os.path.realpath(store)}")
    csha = sha1_file(candidates_path)
    cand = pd.read_parquet(candidates_path)
    if "exclusion_scenario" not in cand.columns:
        raise SystemExit("[s37c-terms] REFUSE: the candidates file has no exclusion_scenario column (pre-2026-09-21-evening helper)")
    cand = cand[["family", "term", "criterion", "exclusion_scenario"]].astype(str)
    fams = y.get("families") or {}
    out = {"sha1": sha1_file(path), "candidates_sha1": csha, "discard": {}, "exclusions": {}, "scenario": {},
           "ignored_other_scenario": {}}
    for f in families:
        e = fams.get(f)
        if not e:
            raise SystemExit(f"[s37c-terms] REFUSE: the discard approval has no section for {f}")
        if e.get("candidates_sha1") != csha:
            raise SystemExit(f"[s37c-terms] REFUSE: {f} candidates_sha1 {e.get('candidates_sha1')} != current {csha}")
        ce = e.get("caption_exclusions") or {}
        ex = {}
        for k_ in ("registered_refusal", "json_only"):
            if ce.get(k_) not in ("approved", "rejected"):
                raise SystemExit(f"[s37c-terms] REFUSE: {f} caption exclusion {k_} is {ce.get(k_)!r} (pending / missing)")
            ex[k_] = ce[k_] == "approved"
        scen = DC.scenario_key(ex["registered_refusal"], ex["json_only"])
        cf = cand[cand.family == f]
        crit_any = cf.groupby("term").criterion.agg(lambda x: set(x)).to_dict()
        rel = cf[cf.exclusion_scenario == scen]
        crit_rel = rel.groupby("term").criterion.agg(lambda x: sorted(set(x))).to_dict()
        dec = {}
        for t in e.get("terms") or []:
            term = str(t.get("term"))
            if t.get("decision") not in ("discard", "keep"):
                raise SystemExit(f"[s37c-terms] REFUSE: {f} term {term!r} decision {t.get('decision')!r}")
            if term not in crit_any:
                raise SystemExit(f"[s37c-terms] REFUSE: {f} term {term!r} is not in the candidates file (a decision may only "
                                 "concern a term the criteria proposed)")
            listed = {str(c) for c in (t.get("criteria") or [])}
            if not listed <= crit_any[term]:
                raise SystemExit(f"[s37c-terms] REFUSE: {f} term {term!r} lists criteria {sorted(listed - crit_any[term])} "
                                 "that the candidates file does not give it")
            dec[term] = t["decision"]
        missing = set(crit_rel) - set(dec)
        if missing:
            raise SystemExit(f"[s37c-terms] REFUSE: {len(missing)} {f} candidate terms (exclusions {scen}) have no decision "
                             f"(e.g. {sorted(missing)[:3]})")
        out["discard"][f] = {t: crit_rel[t] for t, d in sorted(dec.items()) if d == "discard" and t in crit_rel}
        out["ignored_other_scenario"][f] = sorted(t for t, d in dec.items() if d == "discard" and t not in crit_rel)
        out["exclusions"][f] = ex; out["scenario"][f] = scen
    return out


def prepare(p, fams, floor=VOCAB_FLOOR, need_approval=True):
    """Everything a run needs, from the store: crops, strata, validity, cache identity, sparse presence, approval."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    check_store_contract(p)
    t = pq.read_table(p["sample"], columns=list(SAMPLE_COLUMNS))
    crop_ids = np.asarray([str(x) for x in t["crop_id"].to_pylist()], dtype=object); n = len(crop_ids)
    is_control = t["is_control"].to_numpy(zero_copy_only=False).astype(bool)
    src = ["NA" if x is None else str(x) for x in t["source"].to_pylist()]
    itp = ["NA" if x is None else str(x) for x in t["image_type"].to_pylist()]
    s_lev, strata = np.unique(np.asarray([f"{a}|{b}" for a, b in zip(src, itp)], dtype=object), return_inverse=True)
    appr = load_approval(p["approval"], p["candidates"], fams, p["store"]) if need_approval else None
    valid, captioned, excl, rates = {}, {}, {}, {}
    for f in fams:
        cls, _ = read_caption_classes(os.path.join(p["captions"], f"arm-empty_{f}.jsonl"))
        arr = np.asarray([cls.get(u, "") for u in crop_ids], dtype=object)
        ex = appr["exclusions"][f] if appr else {"registered_refusal": True, "json_only": True}
        ref = np.isin(arr, EXCLUDED_CLASSES) & ex["registered_refusal"]; js = (arr == "json_only") & ex["json_only"]
        captioned[f] = arr != ""
        valid[f] = captioned[f] & ~ref & ~js
        excl[f] = {"refusal": ref, "json": js}
        vc = pd.Series(arr[captioned[f]]).value_counts().to_dict(); vcc = pd.Series(arr[captioned[f] & is_control]).value_counts().to_dict()
        rates[f] = {"n_captioned": int(captioned[f].sum()), "classes": {str(k_): int(v) for k_, v in vc.items()},
                    "n_controls": int(is_control.sum()), "n_controls_captioned": int((captioned[f] & is_control).sum()),
                    "classes_controls": {str(k_): int(v) for k_, v in vcc.items()},
                    "excluded_refusal": int(ref.sum()), "excluded_json": int(js.sum()),
                    "refusal_rate": float(ref.sum() / max(captioned[f].sum(), 1)), "json_rate": float(js.sum() / max(captioned[f].sum(), 1)),
                    "bar": 0.01}
    cache_sha = check_cache(p, fams)
    voc, mats, df_voc = build_presence(p["cache"], crop_ids, {f: valid[f] for f in fams}, floor)
    fams_all = list(fams)
    if len(fams) == 2:
        vu = valid[fams[0]] & valid[fams[1]]
        U = mats[fams[0]].astype(np.int16) + mats[fams[1]].astype(np.int16)
        U = sparse.diags(vu.astype(np.int16), dtype=np.int16) @ U
        U = sparse.csr_matrix(U); U.eliminate_zeros(); U.data[:] = 1
        mats["union"] = sparse.csr_matrix(U, dtype=np.uint8); valid["union"] = vu; fams_all.append("union")
    vocarr = np.asarray(voc, dtype=object)
    keep = {}
    for f in fams:
        keep[f] = ~np.isin(vocarr, list(appr["discard"][f])) if appr else np.ones(len(voc), bool)
    if "union" in fams_all:
        keep["union"] = keep[fams[0]] & keep[fams[1]]
    af = pc.list_flatten(t["atoms"]).to_numpy(zero_copy_only=False).astype(np.int64)
    apar = pc.list_parent_indices(t["atoms"]).to_numpy(zero_copy_only=False).astype(np.int64)
    return SimpleNamespace(
        crop_ids=crop_ids, n=n, is_control=is_control, strata=np.asarray(strata).ravel().astype(np.int64), strata_levels=list(s_lev),
        prio=crop_priority(crop_ids),
        ugc=np.isin(np.asarray(src, dtype=object), RB.UGC_SOURCES),
        seq_key=t["seq_key"].to_numpy(zero_copy_only=False).astype(np.int64),
        seq_half=t["seq_half"].to_numpy(zero_copy_only=False).astype(np.int8),
        region_row=t["region_row"].to_numpy(zero_copy_only=False).astype(np.int64),
        atom_flat=af, atom_parent=apar, fams=list(fams), fams_all=fams_all, valid=valid, captioned=captioned, excl=excl,
        rates=rates, voc=voc, vocab_sha1=hashlib.sha1("\n".join(voc).encode()).hexdigest(), df_voc=df_voc, P=mats,
        keep=keep, approval=appr, approval_sha1=appr["sha1"] if appr else None, cache_sha1=cache_sha)


# ============================================================================================ units (forked workers)
_CTX = {}


def set_ctx(prep, B, debug=False, main_only=False):
    """Shared state of the forked workers. ctrl / pool2 are the OFF unit pools: one valid crop per capture sequence
    (seq_representatives) among the controls / among the other atoms' crops. main_only (battery only) skips the second
    contrast."""
    _CTX.clear()
    seq, pr = prep.seq_key, prep.prio
    _CTX.update(fams=list(prep.fams_all), P=prep.P, valid=prep.valid, keep=prep.keep, strata=prep.strata, prio=pr,
                seq_key=seq, seq_half=prep.seq_half, captioned=prep.captioned, excl=prep.excl, B=int(B), debug=debug,
                main_only=bool(main_only),
                ctrl={f: seq_representatives(np.flatnonzero(prep.valid[f] & prep.is_control), seq, pr) for f in prep.fams_all},
                pool2={f: seq_representatives(np.flatnonzero(prep.valid[f] & ~prep.is_control), seq, pr) for f in prep.fams_all})


def _rng(kind, uid, fi, ci):
    return np.random.default_rng([SEED, int(uid), int(fi), int(ci)] + ([1] if kind == "random" else []))


def test_units(fam, on_all):
    """(valid ON crops, ON units, OFF units, the unit's sequences) of one family for one crop set: ON units = one valid
    crop per sequence; OFF units = the control units outside every sequence of the crop set."""
    C = _CTX; seq = C["seq_key"]
    on_v = on_all[C["valid"][fam][on_all]]
    on = seq_representatives(on_v, seq, C["prio"])
    own = np.unique(seq[on_all])
    ctrl = C["ctrl"][fam]
    return on_v, on, ctrl[~np.isin(seq[ctrl], own)], own


def _order(ti, score, idx):
    """Display / ranking order: the test's exact score (descending), then term id."""
    return idx[np.lexsort((ti[idx], -score[idx]))]


def _top_half(P, on, off, keep, seq_half, h, strata=None):
    """Top-K kept terms of one capture half: the half's ON units against OFF, ranked by the exact one-sided score
    s_w = -log P(Y_w >= y_w) (within `strata`; None = one stratum) among terms that occur in the half with delta > 0."""
    on_h = on[seq_half[on] == h]
    if len(on_h) < 10:
        return []
    yh = np.rint(np.asarray(P[on_h].sum(0)).ravel()).astype(np.int64)
    cand = np.flatnonzero(np.asarray(keep, bool) & (yh > 0))
    if len(cand) == 0:
        return []
    rows = np.r_[on_h, off]
    Pc = sparse.csr_matrix(P[rows][:, cand], dtype=np.float32)
    st = np.zeros(len(rows), np.int64) if strata is None else np.asarray(strata)[rows]
    lev, sc = np.unique(st, return_inverse=True); sc = np.asarray(sc).ravel()
    G = sparse.csr_matrix((np.ones(len(sc)), (sc, np.arange(len(sc)))), shape=(len(lev), len(sc)))
    K_s = np.rint((G @ Pc).toarray()).astype(np.int64)
    N_s = np.bincount(sc, minlength=len(lev)); n_s = np.bincount(sc[:len(on_h)], minlength=len(lev))
    y = yh[cand]
    T = hyper_log_sf(K_s, N_s, n_s)
    score = -T[np.arange(len(cand)), y]
    d = effect(y, K_s.sum(0) - y, len(on_h), len(off))[0]
    ok = np.flatnonzero(d > 0)
    return cand[_order(cand, score, ok)][:K].tolist()


def _unit_family(kind, uid, on_all, fam):
    C = _CTX; fi = ALL_FAMS.index(fam); B = C["B"]
    P = C["P"][fam]; keep = C["keep"][fam]; strata = C["strata"]; seq = C["seq_key"]
    on_v, on, off, own = test_units(fam, on_all)
    o = {"n_on_valid": int(len(on_v)), "n_test_units": int(len(on))}
    if fam in C["excl"]:
        cap = C["captioned"][fam][on_all]; ref = C["excl"][fam]["refusal"][on_all]; js = C["excl"][fam]["json"][on_all]
        o.update(n_on_captioned=int(cap.sum()), n_on_excluded_refusal=int(ref.sum()), n_on_excluded_json=int(js.sum()),
                 refusal_share_on=float(ref.sum() / cap.sum()) if cap.sum() else float("nan"))
    o["n_off"] = int(len(off)); o["tested"] = bool(len(on) and len(off))
    if C.get("debug"):
        o["_off"] = off.tolist(); o["_on"] = on.tolist()
    if not o["tested"]:
        o.update(terms=[], vs_other=[], n_distinctive=0, n_distinctive_vs_other_atoms=0)
        return o
    rows = np.r_[on, off]; on_mask = np.r_[np.ones(len(on), bool), np.zeros(len(off), bool)]
    Pr = P[rows]
    rng0 = _rng(kind, uid, fi, 0)
    r = enrichment(Pr, on_mask, strata[rows], keep, B, rng0)
    sig2 = set(); o["n_off2"] = 0
    if not C.get("main_only"):
        rng1 = _rng(kind, uid, fi, 1)
        p2 = C["pool2"][fam]; pool = p2[~np.isin(seq[p2], own)]
        if len(pool):
            off2 = np.sort(rng1.choice(pool, min(N_OFF2, len(pool)), replace=False))
            rows2 = np.r_[on, off2]; m2 = np.r_[np.ones(len(on), bool), np.zeros(len(off2), bool)]
            r2 = enrichment(P[rows2], m2, strata[rows2], keep, B, rng1)
            sig2 = set(r2["term_idx"][r2["sig"]].tolist())
        o["n_off2"] = int(min(N_OFF2, len(pool)))
    ti = r["term_idx"]; sig = r["sig"]; kept = r["kept"]; sc = r["log10p_exact"]
    ks = _order(ti, sc, np.flatnonzero(sig & kept))
    vs = [int(t) in sig2 for t in ti[ks]]
    o.update(terms=ti[ks].tolist(), vs_other=vs, n_distinctive=int(len(ks)), n_distinctive_vs_other_atoms=int(sum(vs)))
    if kind != "atom":
        return o
    yall = np.rint(np.asarray(P[on_v].sum(0)).ravel()).astype(np.int64)
    st = lambda idx: {"on_rate": (r["y_on"][idx] / r["n_on"]).tolist(), "control_rate": ((r["K"][idx] - r["y_on"][idx]) / r["n_off"]).tolist(),
                      "on_rate_all_crops": (yall[ti[idx]] / max(len(on_v), 1)).tolist(),
                      "log_odds": r["delta"][idx].tolist(), "log_odds_lo95": r["delta_lo95"][idx].tolist(),
                      "p_fwer_nominal": r["p_fwer"][idx].tolist(), "neglog10p_exact": r["log10p_exact"][idx].tolist()}
    o["stats"] = st(ks)
    fs = _order(ti, sc, np.flatnonzero(sig & ~kept))
    o["filtered"] = ti[fs].tolist(); o["filtered_stats"] = st(fs); o["filtered_vs_other"] = [int(t) in sig2 for t in ti[fs]]
    r0 = enrichment(Pr, on_mask, np.zeros(len(rows), np.int64), keep, B, rng0)
    if not np.array_equal(r0["term_idx"], ti):
        raise RuntimeError("capture_mix_only: live columns differ")
    cm = _order(ti, r0["log10p_exact"], np.flatnonzero(r0["sig"] & ~sig & kept))
    o["capture_mix_only"] = ti[cm].tolist()
    t0h, t1h = (_top_half(P, on, off, keep, C["seq_half"], h, strata) for h in (0, 1))
    o["top_half0"], o["top_half1"] = t0h, t1h
    rep = set(t0h) & set(t1h)
    o["reproduced"] = [int(t) in rep for t in ti[ks]]
    Pon = P[on_v].tocsc(); sk = seq[on_v]; ts = []
    for t in ti[ks]:
        rr = Pon[:, int(t)].indices
        if len(rr):
            _, cnt = np.unique(sk[rr], return_counts=True); ts.append(float(np.sort(cnt)[::-1][:2].sum() / len(rr)))
        else:
            ts.append(float("nan"))
    o["top2_sequence_share"] = ts
    return o


def _unit(task):
    kind, uid, on_all = task
    on_all = np.asarray(on_all, np.int64)
    return {"kind": kind, "unit": int(uid), **{fam: _unit_family(kind, int(uid), on_all, fam) for fam in _CTX["fams"]}}


def _worker_init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def run_units(tasks, workers=None, what="units", every=200):
    import multiprocessing as mp
    workers = int(os.environ.get("S37C_WORKERS", "4")) if workers is None else int(workers)
    out, t0 = {}, time.time()
    if workers <= 1:
        it = map(_unit, tasks); pool = None
    else:
        pool = mp.get_context("fork").Pool(workers, initializer=_worker_init)
        it = pool.imap_unordered(_unit, tasks, chunksize=2)
    try:
        for i, r in enumerate(it):
            out[(r["kind"], r["unit"])] = r
            if every and (i + 1) % every == 0:
                el = time.time() - t0
                log(f"  {what} {i + 1:,}/{len(tasks):,}, {el / 60:.1f} min, ETA {el / (i + 1) * (len(tasks) - i - 1) / 60:.1f} min")
    finally:
        if pool is not None:
            pool.close(); pool.join()
    return out


def atom_on_lists(prep, atoms):
    by = {}
    for c, a in zip(prep.atom_parent, prep.atom_flat):
        by.setdefault(int(a), []).append(int(c))
    return {int(a): np.unique(np.asarray(by.get(int(a), []), np.int64)) for a in atoms}


def make_reader(p):
    return p["reader_factory"]() if "reader_factory" in p else RB.Fit8Reader(p.get("fit8", RB.FIT8), p.get("chb_ref", RB.CHB_REF))


# ============================================================================================ band
def band_status(p, prep, B):
    """The band output is valid when its meta matches the current code sha, vocabulary sha, approval sha, B, alpha,
    families, arm, results sha and random-sets sha."""
    dirs = [p["band_dir"]] + ([os.path.join(p["terms"], "band")] if p["interim"] else [])
    why = ["no band output"]
    for d in dirs:
        mp_, rp = os.path.join(d, "band_meta.json"), os.path.join(d, "band_results.parquet")
        if not (os.path.exists(mp_) and os.path.exists(rp)):
            continue
        m = json.load(open(mp_)); why = []
        if m.get("code_sha") != code_sha():
            why.append("code sha")
        if m.get("vocab_sha1") != prep.vocab_sha1:
            why.append("vocabulary sha")
        if m.get("approval_sha1") != prep.approval_sha1:
            why.append("approval sha")
        if m.get("B") != B or m.get("alpha") != ALPHA:
            why.append("B / alpha")
        if m.get("results_sha1") != sha1_file(rp):
            why.append("results sha")
        rs = os.path.join(m.get("random_sets_dir", ""), "random_sets.parquet")
        if not os.path.exists(rs) or sha1_file(rs) != m.get("random_sets_sha1"):
            why.append("random sets sha")
        if not set(prep.fams_all) <= set(m.get("families", [])):
            why.append("families")
        if m.get("arm") != RB.ARM:
            why.append("arm")
        if not why:
            return {"ok": True, "dir": d, "meta": m, "sha1": m["results_sha1"], "arm": m["arm"]}
    return {"ok": False, "why": why}


def cmd_band(a):
    over = dict(getattr(a, "_over", {}) or {})
    store = over.get("store", STORE)
    p = store_paths(out=resolve_out(a.out, store), **over)
    fams = parse_families(a.families); B = int(getattr(a, "n_perm", B_PERM) or B_PERM)
    if not p["interim"] and not battery_ok(p):
        raise SystemExit("[s37c-terms] REFUSE: battery not passed for this code sha")
    check_store_contract(p)
    prep = prepare(p, fams)
    src = p["band_dir"] if os.path.exists(os.path.join(p["band_dir"], "random_sets.parquet")) else p["random_sets_dir"]
    rs, rs_sha = RB.load_random_sets(src)
    idx = pd.Index(prep.crop_ids)
    tasks = []
    for ra, cids in zip(rs.random_atom, rs.crop_ids):
        ii = idx.get_indexer(np.asarray([str(c) for c in cids], dtype=object))
        if (ii < 0).any():
            raise SystemExit(f"[s37c-terms] REFUSE: random set {ra} holds crops outside the store")
        tasks.append(("random", int(ra), np.unique(ii)))
    set_ctx(prep, B)
    log(f"band: {len(tasks):,} random sets x {prep.fams_all}, B {B}")
    res = run_units(tasks, getattr(a, "workers", None), what="random sets")
    feats = RB.unit_features([t[2] for t in tasks], {f: prep.valid[f] for f in prep.fams_all}, prep.seq_key, prep.ugc,
                             prep.region_row, make_reader(p))
    rows = []
    for i, (_, ra, _) in enumerate(tasks):
        r = res[("random", ra)]
        for f in prep.fams_all:
            o = r[f]
            rows.append({"random_atom": ra, "family": f, **{k_: float(feats[f][k_][i]) for k_ in RB.FEATURES},
                         "tested": bool(o["tested"]), "n_on_valid": int(o["n_on_valid"]), "n_distinctive": int(o["n_distinctive"]),
                         "n_distinctive_vs_other_atoms": int(o["n_distinctive_vs_other_atoms"]),
                         "distinctive_term_idx": [int(x) for x in o["terms"]]})
    os.makedirs(p["band_dir"], exist_ok=True)
    rp = os.path.join(p["band_dir"], "band_results.parquet")
    pd.DataFrame(rows).to_parquet(rp, index=False)
    meta = {"code_sha": code_sha(), "vocab_sha1": prep.vocab_sha1, "approval_sha1": prep.approval_sha1, "B": B, "alpha": ALPHA,
            "families": prep.fams_all, "arm": RB.ARM, "arm_label": "in_pool (interim)", "random_sets_dir": os.path.realpath(src),
            "random_sets_sha1": rs_sha, "results_sha1": sha1_file(rp), "n_sets": len(tasks), "statistic": STATISTIC,
            "interim": p["interim"], "when": time.strftime("%F %H:%M")}
    json.dump(meta, open(os.path.join(p["band_dir"], "band_meta.json"), "w"), indent=2)
    log(f"band DONE -> {rp}")
    return 0


# ============================================================================================ run
def battery_ok(p=None):
    b = (p or store_paths())["battery"]
    if not os.path.exists(b):
        return False
    j = json.load(open(b)); return bool(j.get("pass")) and j.get("code_sha") == code_sha()


def final_run_refusals(p, prep, fams, B, check_battery=True):
    why = []
    if os.path.exists(p["hold"]):
        why.append(f"held by {p['hold']}")
    if check_battery and not battery_ok(p):
        why.append("battery not passed for this code sha")
    if not os.path.exists(p["captions_done"]):
        why.append("TARGETED_CAPTIONS_DONE.marker missing")
    if sorted(fams) != sorted(FAMILIES):
        why.append(f"both families required (got {fams})")
    if prep is not None:
        for f in fams:
            nc = int(prep.is_control.sum()); cc = int((prep.captioned[f] & prep.is_control).sum())
            if cc < CTRL_COVERAGE_MIN * nc:
                why.append(f"{f} captioned {cc} of {nc} control crops (< {CTRL_COVERAGE_MIN:.0%})")
        bs = band_status(p, prep, B)
        if not bs["ok"]:
            why.append("band invalid: " + ", ".join(bs["why"]))
    return why


def _hit_rates(band_meta_dir, prep):
    """h(w) per family: share of powered random sets (n_test_units >= MIN_CROP) in which term w is distinctive."""
    bd = pd.read_parquet(os.path.join(band_meta_dir, "band_results.parquet"))
    out, sets = {}, {}
    for f in prep.fams_all:
        s = bd[(bd.family == f) & bd.tested & (bd.n_test_units >= MIN_CROP)]
        c = np.zeros(len(prep.voc))
        for idx in s.distinctive_term_idx:
            c[np.asarray(idx, np.int64)] += 1
        out[f] = c / max(len(s), 1); sets[f] = s
    return out, sets


def cmd_run(a):
    over = dict(getattr(a, "_over", {}) or {})
    store = over.get("store", STORE)
    p = store_paths(out=resolve_out(a.out, store), **over)
    fams = parse_families(a.families); B = int(a.n_perm or B_PERM)
    check_store_contract(p)
    if not p["interim"]:
        pre = final_run_refusals(p, None, fams, B)
        if pre:
            raise SystemExit("[s37c-terms] REFUSE (final run): " + "; ".join(pre))
    prep = prepare(p, fams)
    if not p["interim"]:
        pre = final_run_refusals(p, prep, fams, B)
        if pre:
            raise SystemExit("[s37c-terms] REFUSE (final run): " + "; ".join(pre))
    chb = load_channel_b_ranking(p["chb_ranking"], p["chb_meta"], p["select_report"])
    atoms = [int(x) for x in pd.read_parquet(p["atoms_selected"], columns=["atom"]).atom]
    on_by = atom_on_lists(prep, atoms)
    tasks = [("atom", at, on_by[at]) for at in sorted(atoms) if len(on_by[at])]
    os.makedirs(p["out"], exist_ok=True)
    log(f"{prep.n:,} crops ({int(prep.is_control.sum()):,} control); families {prep.fams_all}; vocabulary {len(prep.voc):,} terms "
        f"(>= {VOCAB_FLOOR} valid crops); {len(atoms):,} atoms ({len(atoms) - len(tasks)} without crops); B {B}; "
        f"{'INTERIM -> ' + p['out'] if p['interim'] else 'final'}")
    set_ctx(prep, B)
    res = run_units(tasks, getattr(a, "workers", None), what="atoms")
    bs = band_status(p, prep, B)
    hw, bsets, feats = None, None, None
    if bs["ok"]:
        hw, bsets = _hit_rates(bs["dir"], prep)
        feats = RB.unit_features([on_by[at] for at in sorted(atoms)], {f: prep.valid[f] for f in prep.fams_all},
                                 prep.seq_key, prep.ugc, prep.region_row, make_reader(p))
    df = assemble(prep, sorted(atoms), on_by, res, chb, bs, hw, bsets, feats)
    voc_df = pd.DataFrame({"term_id": np.arange(len(prep.voc)), "term": prep.voc, "n_valid_crops": prep.df_voc})
    voc_df.to_parquet(os.path.join(p["out"], "vocabulary.parquet"), index=False)
    df.to_parquet(os.path.join(p["out"], "atom_terms_region_crops.parquet"), index=False)
    meta = {"schema": MARKER_SCHEMA, "code_sha": code_sha(), "statistic": STATISTIC, "vocab_sha1": prep.vocab_sha1,
            "term_cache_sha1": prep.cache_sha1, "channel_b_sha1": chb["sha1"], "channel_b_config": chb["config"],
            "channel_b_at": chb["at"], "channel_b_k": chb["k"], "approval_sha1": prep.approval_sha1,
            "band_sha1": bs.get("sha1"), "band_arm": bs.get("arm", "not run"), "band_status": bs,
            "families": prep.fams_all, "B": B, "alpha": ALPHA, "n_crops": prep.n, "n_control": int(prep.is_control.sum()),
            "n_terms": len(prep.voc), "vocab_floor": VOCAB_FLOOR, "n_atoms": len(atoms), "strata": prep.strata_levels,
            "caption_validity": prep.rates, "interim": p["interim"], "exploratory": True, "when": time.strftime("%F %H:%M")}
    if not p["interim"]:
        meta["battery"] = json.load(open(p["battery"]))
    json.dump(meta, open(os.path.join(p["out"], "region_crop_terms_meta.json"), "w"), indent=2, default=str)
    write_report(os.path.join(p["out"], "region_crop_terms_report.md"), df, prep, meta)
    if not p["interim"]:
        mk = {k_: meta[k_] for k_ in ("schema", "code_sha", "statistic", "vocab_sha1", "term_cache_sha1", "channel_b_sha1",
                                     "channel_b_config", "approval_sha1", "band_sha1", "band_arm", "families", "B", "alpha")}
        mk["when"] = meta["when"]
        open(p["marker"], "w").write(json.dumps(mk, indent=2))
    log(f"DONE -> {p['out']}")
    return 0


def assemble(prep, atoms, on_by, res, chb, bs, hw, bsets, feats):
    voc = prep.voc; fams_all = prep.fams_all
    appr = prep.approval
    reasons = {}
    for f in fams_all:
        srcs = [f] if f != "union" else list(prep.fams)
        rr = {}
        for g in srcs:
            for t, c in (appr["discard"][g].items() if appr else []):
                rr.setdefault(t, set()).update(c)                  # criteria from the candidates file (load_approval)
        reasons[f] = {t: "+".join(sorted(c)) for t, c in rr.items()}
    recs = []
    for i, at in enumerate(atoms):
        on = on_by[at]; n = len(on)
        if n:
            _, cnt = np.unique(prep.seq_key[on], return_counts=True); tss = float(cnt.max() / n); nseq = int(len(cnt))
        else:
            tss, nseq = float("nan"), 0
        rec = {"atom": at, "n_crops": n, "n_sequences": nseq, "top_sequence_share": tss, "single_drive": bool(n and tss > 0.5),
               "underpowered": nseq < MIN_CROP, "reason": "no_crops" if n == 0 else ("underpowered" if nseq < MIN_CROP else ""),
               "channel_b_rank_terms": list(chb["terms"].get(at, []))}
        r = res.get(("atom", at))
        # derangement band: the same agreement rule on N_DERANGE other core atoms' rankings (seeded per atom)
        if len(atoms) > 1:
            jj = np.random.default_rng([SEED, at, 7]).choice(len(atoms) - 1, min(N_DERANGE, len(atoms) - 1), replace=False)
            der = [atoms[j + (j >= i)] for j in jj]
        else:
            der = []
        for f in fams_all:
            o = r[f] if r else {"n_on_valid": 0, "n_test_units": 0, "n_off": 0, "tested": False, "terms": [], "vs_other": []}
            nv = int(o.get("n_on_valid", 0)); nu = int(o.get("n_test_units", 0))
            rec[f"{f}_n_on_valid"] = nv; rec[f"{f}_n_test_units"] = nu; rec[f"{f}_n_off"] = int(o.get("n_off", 0))
            rec[f"{f}_underpowered"] = nu < MIN_CROP
            if f != "union":
                for k_ in ("n_on_excluded_refusal", "n_on_excluded_json"):
                    rec[f"{f}_{k_}"] = int(o.get(k_, 0))
                rec[f"{f}_refusal_share_on"] = float(o.get("refusal_share_on", float("nan")))
            terms = [voc[j] for j in o.get("terms", [])]
            vs = list(o.get("vs_other", []))
            stt = o.get("stats", {})
            rec[f"{f}_terms"] = terms
            for k_ in ("on_rate", "on_rate_all_crops", "control_rate", "log_odds", "log_odds_lo95", "p_fwer_nominal", "neglog10p_exact"):
                rec[f"{f}_terms_{k_}"] = [float(x) for x in stt.get(k_, [])]
            rec[f"{f}_terms_random_hit_rate"] = [float(hw[f][j]) for j in o.get("terms", [])] if hw is not None else [float("nan")] * len(terms)
            rec[f"{f}_terms_top2_sequence_share"] = [float(x) for x in o.get("top2_sequence_share", [])]
            rec[f"{f}_terms_distinctive_vs_other_atoms"] = [bool(x) for x in vs]
            rec[f"{f}_terms_scene_level"] = [not bool(x) for x in vs]
            rec[f"{f}_terms_reproduced_across_capture_halves"] = [bool(x) for x in o.get("reproduced", [])]
            strict = [t for t, x in zip(terms, vs) if x]
            rec[f"{f}_distinctive_vs_other_atoms_terms"] = strict
            rec[f"{f}_n_distinctive"] = len(terms); rec[f"{f}_n_distinctive_vs_other_atoms"] = len(strict)
            rec[f"{f}_n_reproduced_across_capture_halves"] = int(sum(o.get("reproduced", [])))
            rec[f"{f}_top_half0"] = [voc[j] for j in o.get("top_half0", [])]
            rec[f"{f}_top_half1"] = [voc[j] for j in o.get("top_half1", [])]
            rec[f"{f}_capture_mix_only_terms"] = [voc[j] for j in o.get("capture_mix_only", [])]
            ft = [voc[j] for j in o.get("filtered", [])]
            fvs = [bool(x) for x in o.get("filtered_vs_other", [])]
            rec[f"{f}_filtered_terms"] = ft
            rec[f"{f}_filtered_reasons"] = [reasons[f].get(t, "") for t in ft]
            rec[f"{f}_filtered_on_rate"] = [float(x) for x in o.get("filtered_stats", {}).get("on_rate", [])]
            rec[f"{f}_filtered_control_rate"] = [float(x) for x in o.get("filtered_stats", {}).get("control_rate", [])]
            rec[f"{f}_filtered_terms_distinctive_vs_other_atoms"] = fvs
            ag = agree(strict, rec["channel_b_rank_terms"])
            rec[f"{f}_agrees_with_channel_b_ranking_terms"] = ag
            rec[f"{f}_agrees_with_channel_b_ranking"] = bool(ag)
            # agreements that exist only through terms the approved discard set aside (so a discard is visible here)
            rec[f"{f}_agrees_with_channel_b_ranking_via_filtered_terms"] = agree([t for t, x in zip(ft, fvs) if x],
                                                                               rec["channel_b_rank_terms"])
            rec[f"{f}_agrees_derangement_rate"] = (float(np.mean([bool(agree(strict, chb["terms"].get(x, []))) for x in der]))
                                                   if (der and strict) else (0.0 if der else float("nan")))
        if len(prep.fams) == 2:
            rec["agrees_in_both_families"] = bool(rec[f"{prep.fams[0]}_agrees_with_channel_b_ranking"] and rec[f"{prep.fams[1]}_agrees_with_channel_b_ranking"])
        recs.append(rec)
    df = pd.DataFrame(recs)
    for f in fams_all:
        for st in BAND_STATS:
            for c in ("band_q05", "band_q50", "band_q95", "band_percentile"):
                df[f"{f}_{st}_{c}"] = np.nan
            df[f"{f}_{st}_band_n_matched"] = 0; df[f"{f}_{st}_band_extrapolated"] = False
        df[f"{f}_band_arm"] = "in_pool (interim)" if bs["ok"] else "not run"
        df[f"{f}_out_of_pool_band_arm"] = "not run"
        if bs["ok"]:
            s = bsets[f]
            RF = s[list(RB.FEATURES)].to_numpy(np.float64)
            QF = np.column_stack([feats[f][k_] for k_ in RB.FEATURES])
            for k_ in RB.FEATURES:
                df[f"{f}_feature_{k_}"] = feats[f][k_]
            for st in BAND_STATS:
                m = RB.band_match(QF, df[f"{f}_{st}"].to_numpy(np.float64), RF, s[st].to_numpy(np.float64), k=N_BAND_MATCH)
                for c, v in m.items():
                    df[f"{f}_{st}_{c}"] = v
    return df


def write_report(path, df, prep, meta):
    L = [f"# {TITLE}", "",
         f"Run {meta['when']}{' — INTERIM (--out), not the registered output' if meta['interim'] else ''}. **Exploratory**: both "
         "caption families were read by pilots on 2026-09-21 (crude extractor; gemma4 also with a max-df filter); a distinctive "
         "term says the captioners use that word more often for these crops than for random crops of the same capture "
         "strata, not that the atom is that element. Only the registered held-out test may produce a validated result. "
         "The test runs on one crop per capture sequence; its per-term family-wise p is nominal (it assumes distinct "
         "sequences are independent), so the number of distinctive terms is read only against the random-dictionary band.", "",
         f"- {meta['n_crops']:,} crops ({meta['n_control']:,} control); families {meta['families']}; vocabulary {meta['n_terms']:,} "
         f"terms (>= {VOCAB_FLOOR} crops with a valid caption); statistic `{STATISTIC}` (exact one-sided test on one crop "
         f"per capture sequence within {len(meta['strata'])} source x image_type strata, single-step minP over B = {meta['B']} "
         f"shared permutations, alpha {ALPHA} nominal; effect = Haldane-Anscombe log odds ratio; terms ordered by the exact score)",
         f"- channel-B ranking: `{meta['channel_b_config']}` ({meta['channel_b_at']}), top {meta['channel_b_k']} by rank, "
         f"sha1 {str(meta['channel_b_sha1'])[:12]}; discard approval sha1 {str(meta['approval_sha1'])[:12]}; band arm: "
         f"{'in_pool (interim; random sets drawn from regions already in the store, likely upward-biased)' if meta['band_arm'] == 'in_pool' else 'not run'}; "
         "out-of-pool arm: not run", "", "## Caption validity per family (against the registered 1 % per-cell bar)", ""]
    for f, r in meta["caption_validity"].items():
        L.append(f"- **{f}**: {r['n_captioned']:,} captioned crops; excluded as registered refusal {r['excluded_refusal']:,} "
                 f"({r['refusal_rate']:.2%}{' — ABOVE the 1 % bar' if r['refusal_rate'] > 0.01 else ''}), as JSON-only "
                 f"{r['excluded_json']:,} ({r['json_rate']:.2%}); controls captioned {r['n_controls_captioned']:,} of {r['n_controls']:,}")
    pw = lambda f: df[~df[f"{f}_underpowered"]]
    L += ["", "## Store headline: atoms against the matched random-dictionary band", "",
          "Share of powered atoms whose number of distinctive terms exceeds the matched random-dictionary q95. If atoms "
          "behaved like matched random directions this would be about 5 %; 'inside the band' is a possible outcome, stated "
          "in advance.", ""]
    for f in prep.fams_all:
        d = pw(f)
        if meta["band_arm"] == "in_pool" and len(d):
            ab = int((d[f"{f}_n_distinctive"] > d[f"{f}_n_distinctive_band_q95"]).sum()); lo, hi = wilson(ab, len(d))
            L.append(f"- **{f}**: {ab:,} of {len(d):,} powered atoms ({ab / len(d):.1%}, 95 % CI {lo:.1%}-{hi:.1%}) above the "
                     f"in-pool (interim) band; {int(d[f'{f}_n_distinctive_band_extrapolated'].sum()):,} atoms extrapolated")
        else:
            L.append(f"- **{f}**: band not run")
    L += ["", "## Raw counts per family (powered atoms: >= 30 test units; read only against the band above)", ""]
    for f in prep.fams_all:
        d = pw(f); n_ = max(len(d), 1)
        nd = int((d[f"{f}_n_distinctive"] > 0).sum()); ns = int((d[f"{f}_n_distinctive_vs_other_atoms"] > 0).sum())
        nr = int((d[f"{f}_n_reproduced_across_capture_halves"] > 0).sum()); na = int(d[f"{f}_agrees_with_channel_b_ranking"].sum())
        der = float(np.nanmean(d[f"{f}_agrees_derangement_rate"])) if len(d) else float("nan")
        L.append(f"- **{f}**: {len(d):,} powered atoms; >= 1 distinctive term {nd:,} ({nd / n_:.1%}); >= 1 distinctive vs other "
                 f"atoms {ns:,} ({ns / n_:.1%}); >= 1 reproduced across capture halves {nr:,}; agrees with the channel-B ranking "
                 f"{na:,} ({na / n_:.1%}) against a derangement band of {der:.1%}{' (descriptive only)' if f == 'union' else ''}")
    if "agrees_in_both_families" in df:
        L.append(f"- agrees with the channel-B ranking in both families: {int(df.agrees_in_both_families.sum()):,} atoms")
    f0 = "union" if "union" in prep.fams_all else prep.fams_all[0]
    L += ["", f"## Examples ({f0}; the first 40 powered atoms with a distinctive term)", "",
          "term (ON unit rate / control unit rate; log odds ratio, 95 % lower bound; nominal family-wise p; random-dictionary "
          "hit rate h; top-2-sequence share)" + "; `*` reproduced across capture halves; `o` also distinctive vs other atoms", ""]
    ex = pw(f0); ex = ex[ex[f"{f0}_n_distinctive"] > 0].head(40)
    for r in ex.to_dict("records"):
        items = []
        for j, t in enumerate(r[f"{f0}_terms"][:8]):
            items.append(f"{t}{'*' if r[f'{f0}_terms_reproduced_across_capture_halves'][j] else ''}"
                         f"{'o' if r[f'{f0}_terms_distinctive_vs_other_atoms'][j] else ''} ({r[f'{f0}_terms_on_rate'][j]:.2f}/"
                         f"{r[f'{f0}_terms_control_rate'][j]:.3f}; {r[f'{f0}_terms_log_odds'][j]:.1f}, {r[f'{f0}_terms_log_odds_lo95'][j]:.1f}; "
                         f"p {r[f'{f0}_terms_p_fwer_nominal'][j]:.3f}; h {r[f'{f0}_terms_random_hit_rate'][j]:.2f}; "
                         f"{r[f'{f0}_terms_top2_sequence_share'][j]:.2f})")
        ag = r.get(f"{f0}_agrees_with_channel_b_ranking_terms", [])
        L.append(f"- a{r['atom']} (n {r['n_crops']}, valid {r[f'{f0}_n_on_valid']}, units {r[f'{f0}_n_test_units']}){' [agrees with channel-B ranking: ' + ', '.join(ag[:3]) + ']' if len(ag) else ''}: " + " · ".join(items))
    L += ["", "## Terms enriched but set aside by the approved discard criteria", ""]
    for f in prep.fams_all:
        c = pd.Series([t + " [" + rs + "]" for ts, rsn in zip(df[f"{f}_filtered_terms"], df[f"{f}_filtered_reasons"])
                       for t, rs in zip(ts, rsn)]).value_counts().head(40)
        L.append(f"- **{f}**: " + ("; ".join(f"{k_} x{v}" for k_, v in c.items()) if len(c) else "none"))
        nv = int(df[f"{f}_agrees_with_channel_b_ranking_via_filtered_terms"].map(len).gt(0).sum())
        L.append(f"  - atoms whose agreement with the channel-B ranking exists only through a set-aside term: {nv:,}")
    L += ["", "## Terms enriched only when capture strata are ignored (capture_mix_only)", ""]
    for f in prep.fams_all:
        c = pd.Series([t for ts in df[f"{f}_capture_mix_only_terms"] for t in ts]).value_counts().head(40)
        L.append(f"- **{f}**: " + ("; ".join(f"{k_} x{v}" for k_, v in c.items()) if len(c) else "none"))
    open(path, "w").write("\n".join(L) + "\n")


# ============================================================================================ battery
# Measured control prevalences (in-code literals; provenance: v2/review_2026-09-21/s37c_fix/vocab_measurements.json,
# c_control_prevalence, 2026-09-21 16:42; the certified A5 extractor on the valid control captions, gemma4 4,973 and
# molmo2 105). Control strata: source|image_type counts of the 4,881 pure controls (sample.parquet, measured 2026-09-21).
GEMMA4_CTRL_RATES = (0.259, 0.257, 0.257, 0.215, 0.204, 0.203, 0.189, 0.189, 0.182, 0.182, 0.180, 0.174, 0.169, 0.156,
                     0.145, 0.140, 0.137, 0.134, 0.133, 0.121, 0.109, 0.109, 0.108, 0.105, 0.105, 0.104, 0.103, 0.100)
MOLMO2_CTRL_RATES = (0.552, 0.524, 0.457, 0.409, 0.409, 0.400, 0.381, 0.381, 0.371, 0.352, 0.314, 0.314, 0.314, 0.305)
CTRL_STRATA = {"mapillary_expansion|img": 1974, "mapillary_pano_ch|img2": 546, "mapillary_pano_ch|img1": 535, "google|img1": 421,
               "google|img2": 420, "apple|img1": 295, "apple|img2": 270, "mapillary_sequence|img2": 147,
               "mapillary_sequence|img1": 122, "flickr|img": 57, "commons|img": 49, "mapillary_pano|img1": 29, "mapillary_pano|img2": 16}
NUIS_STRATUM = "google|img1"
_BW = {}
KINDS = ("null", "plant", "lift10", "lift20", "lift26", "lift60", "deplete", "weak", "cap_null", "cap_plant", "sc_null", "sc_plant")


def _bmap(fn, items, workers):
    import multiprocessing as mp
    if workers <= 1:
        return [fn(x) for x in items]
    with mp.get_context("fork").Pool(workers, initializer=_worker_init) as pool:
        return pool.map(fn, items, chunksize=4)


def _bw_draw(rng, rates, st, W):
    X = rng.random((len(st), len(rates))) < rates[None, :]
    X[:, W["inuis"]] = rng.random(len(st)) < np.where(st == W["nuis"], 0.30, 0.003)
    return sparse.csr_matrix(X.astype(np.uint8))


def _bw_build(seed=SEED):
    rng = np.random.default_rng([seed, 1])
    base = np.clip(rng.gamma(0.5, 0.04, 2000), 1e-4, 0.5)
    lit = np.r_[GEMMA4_CTRL_RATES, MOLMO2_CTRL_RATES]
    rates = np.r_[base, lit, 0.85, 0.60, 0.0, 0.02]              # 0.85 word; hypothetical 0.60 word (S37C-3); nuisance; scene
    i85 = 2000 + len(lit); i60, inuis, iscene = i85 + 1, i85 + 2, i85 + 3
    names = list(CTRL_STRATA); probs = np.array([CTRL_STRATA[k] for k in names], float); probs /= probs.sum()
    W = {"rates": rates, "i85": i85, "i60": i60, "inuis": inuis, "iscene": iscene, "nuis": names.index(NUIS_STRATUM),
         "S": len(names), "probs": probs, "keep": np.ones(len(rates), bool)}
    W["ctrl_st"] = rng.choice(len(names), 5000, p=probs)
    W["ctrl_X"] = _bw_draw(rng, rates, W["ctrl_st"], W)
    W["plant_pool"] = np.flatnonzero((base >= 0.015) & (base <= 0.025))
    g = 2000
    W["ilift"] = {"lift10": g + 27, "lift20": g + 5, "lift26": g + 0, "lift60": i60}   # 0.100, 0.203, 0.259, 0.60
    W["ilift_to"] = {"lift10": 0.40, "lift20": 0.50, "lift26": 0.60, "lift60": 0.95}
    W["i30"] = g + len(GEMMA4_CTRL_RATES) + 13                                        # molmo2 0.305
    pst = rng.choice(len(names), 20000, p=probs); pr = rates.copy(); pr[iscene] = 0.30
    W["pool_st"] = pst
    W["pool_X"] = sparse.vstack([_bw_draw(rng, pr, pst[s:s + 2000], W) for s in range(0, 20000, 2000)]).tocsr()
    return W


def _bw_unit(spec):
    W = _BW; kind, i = spec; B = W["B"]
    rng = np.random.default_rng([SEED, 77, KINDS.index(kind), i])
    if kind in ("cap_null", "cap_plant"):
        st = np.where(rng.random(100) < 0.8, W["nuis"], rng.choice(W["S"], 100, p=W["probs"]))
    else:
        st = rng.choice(W["S"], 100, p=W["probs"])
    rates = W["rates"].copy(); planted = []
    if kind in ("plant", "sc_plant", "weak"):
        planted = rng.choice(W["plant_pool"], 3, replace=False).tolist(); rates[planted] = 0.10 if kind == "weak" else 0.30
    elif kind == "cap_plant":
        planted = rng.choice(W["plant_pool"], 1, replace=False).tolist(); rates[planted] = 0.30
    elif kind in W["ilift"]:
        planted = [W["ilift"][kind]]; rates[planted] = W["ilift_to"][kind]
    elif kind == "deplete":
        planted = [W["i30"]]; rates[planted] = 0.05
    if kind in ("sc_null", "sc_plant"):
        rates[W["iscene"]] = 0.30
    X = _bw_draw(rng, rates, st, W)
    P = sparse.vstack([X, W["ctrl_X"]]).tocsr(); mask = np.r_[np.ones(100, bool), np.zeros(5000, bool)]
    strata = np.r_[st, W["ctrl_st"]]
    trng = np.random.default_rng([SEED, 78, KINDS.index(kind), i])
    r = enrichment(P, mask, strata, W["keep"], B, trng, diag=(kind == "null"))
    out = {"kind": kind, "i": i, "planted": [int(x) for x in planted], "sig": r["term_idx"][r["sig"]].tolist()}
    if kind == "null":
        out["argmax"] = r["null_argmax"].tolist()
    if kind in ("cap_null", "cap_plant"):
        r0 = enrichment(P, mask, np.zeros(len(strata), np.int64), W["keep"], B, trng)
        out["sig0"] = r0["term_idx"][r0["sig"]].tolist()
    if kind in ("sc_null", "sc_plant"):
        pick = np.sort(trng.choice(W["pool_X"].shape[0], 5000, replace=False))
        P2 = sparse.vstack([X, W["pool_X"][pick]]).tocsr(); st2 = np.r_[st, W["pool_st"][pick]]
        r2 = enrichment(P2, mask, st2, W["keep"], B, trng)
        out["sig2"] = r2["term_idx"][r2["sig"]].tolist()
    return out


def _arm_statistic(B, workers):
    """S37C-1 .. S37C-7 on the realistic measured control spectrum."""
    _BW.clear(); _BW.update(_bw_build()); _BW["B"] = B
    W = _BW
    specs = ([("null", i) for i in range(400)] + [("plant", i) for i in range(60)] +
             [(k_, i) for k_ in ("lift10", "lift20", "lift26", "lift60") for i in range(30)] + [("deplete", i) for i in range(60)] +
             [("weak", i) for i in range(30)] + [("cap_null", i) for i in range(100)] + [("cap_plant", i) for i in range(30)] +
             [("sc_null", i) for i in range(400)] + [("sc_plant", i) for i in range(60)])
    out = _bmap(_bw_unit, specs, workers)
    by = {}
    for o in out:
        by.setdefault(o["kind"], []).append(o)
    res, g = {}, {}
    nl = by["null"]; n_false = sum(bool(o["sig"]) for o in nl)
    am = np.concatenate([np.asarray(o["argmax"]) for o in nl]); top_share = float(np.bincount(am).max() / len(am))
    res["S37C-1"] = {"null_atoms": len(nl), "null_atoms_with_any_false_term": n_false, "null_maxima": int(len(am)),
                     "top_single_term_share_of_null_maxima": top_share, "top_term": int(np.bincount(am).argmax()),
                     "word_085_share_of_null_maxima": float((am == W["i85"]).mean()), "n_terms": int(len(W["rates"]))}
    g["S37C-1_null_fwer_le_31_of_400"] = n_false <= 31
    g["S37C-1_no_term_holds_gt_1pct_of_null_maxima"] = top_share <= 0.01
    pl = by["plant"]
    rec = [len(set(o["sig"]) & set(o["planted"])) >= 1 for o in pl]
    res["S37C-2"] = {"planted_recovered": float(np.mean(rec)), "median_distinctive": float(np.median([len(o["sig"]) for o in pl])),
                     "median_false_terms": float(np.median([len(set(o["sig"]) - set(o["planted"])) for o in pl])),
                     "word_085_distinctive": float(np.mean([W["i85"] in o["sig"] for o in pl]))}
    g["S37C-2_planted_2to30_recovered_ge_95pct"] = res["S37C-2"]["planted_recovered"] >= 0.95
    res["S37C-3"] = {}
    for k_ in ("lift10", "lift20", "lift26", "lift60"):
        v = float(np.mean([o["planted"][0] in o["sig"] for o in by[k_]]))
        res["S37C-3"][k_] = v; g[f"S37C-3_{k_}_recovered_ge_95pct"] = v >= 0.95
    dep = sum(o["planted"][0] in o["sig"] for o in by["deplete"])
    res["S37C-4"] = {"depleted_declared": int(dep), "atoms": len(by["deplete"])}
    g["S37C-4_depleted_term_never_declared"] = dep == 0
    wk = by["weak"]
    res["S37C-5_informational"] = {"power_per_term": float(np.mean([len(set(o["sig"]) & set(o["planted"])) / 3 for o in wk])),
                                   "power_per_atom": float(np.mean([len(set(o["sig"]) & set(o["planted"])) >= 1 for o in wk]))}
    cn, cp = by["cap_null"], by["cap_plant"]
    strat = float(np.mean([W["inuis"] in o["sig"] for o in cn]))
    mix = float(np.mean([(W["inuis"] in o["sig0"]) and (W["inuis"] not in o["sig"]) for o in cn]))
    cpr = float(np.mean([o["planted"][0] in o["sig"] for o in cp]))
    res["S37C-6"] = {"nuisance_distinctive_stratified": strat, "nuisance_in_capture_mix_only": mix, "planted_recovered_same_mix": cpr,
                     "nuisance_distinctive_unstratified": float(np.mean([W["inuis"] in o["sig0"] for o in cn]))}
    g["S37C-6_nuisance_stratified_le_5pct"] = strat <= 0.05
    g["S37C-6_nuisance_capture_mix_only_ge_80pct"] = mix >= 0.80
    g["S37C-6_planted_same_mix_recovered_ge_95pct"] = cpr >= 0.95
    sn, sp = by["sc_null"], by["sc_plant"]; sc = W["iscene"]
    allsc = sn + sp
    seen = float(np.mean([sc in o["sig"] for o in allsc]))
    strict_sc = float(np.mean([(sc in o["sig"]) and (sc in o["sig2"]) for o in allsc]))
    pls = float(np.mean([len(set(o["sig"]) & set(o["sig2"]) & set(o["planted"])) >= 1 for o in sp]))
    nfs = sum(bool(set(o["sig"]) & set(o["sig2"])) for o in sn)
    res["S37C-7"] = {"scene_passes_random": seen, "scene_strict": strict_sc, "planted_strict_recovered": pls,
                     "null_atoms_with_strict_false_term": int(nfs), "null_atoms": len(sn)}
    g["S37C-7_scene_passes_random_ge_95pct"] = seen >= 0.95
    g["S37C-7_scene_strict_le_5pct"] = strict_sc <= 0.05
    g["S37C-7_planted_strict_recovered_ge_95pct"] = pls >= 0.95
    g["S37C-7_strict_null_false_le_31_of_400"] = nfs <= 31
    return res, g


def _mini_prep(seed=SEED, n_ctrl=400, n_atoms=12, n_per=60, V=150):
    """A small in-memory prep (no files) for the unit-level arms: two families with partial, different caption
    coverage; controls in capture sequences (300 singletons, 25 sequences of 4); each atom's crops in same-sequence
    pairs; atom 0's ON includes 3 control crops; atom 1's first pair shares a sequence with the control sequence of
    crops 300-303; one crop carries the same term in both families."""
    rng = np.random.default_rng([seed, 9])
    n = n_ctrl + n_atoms * n_per
    is_control = np.r_[np.ones(n_ctrl, bool), np.zeros(n - n_ctrl, bool)]
    on_by = {a: np.arange(n_ctrl + a * n_per, n_ctrl + (a + 1) * n_per) for a in range(n_atoms)}
    on_by[0] = np.unique(np.r_[on_by[0], [0, 1, 2]])
    seq = np.r_[np.arange(300), 300 + np.arange(n_ctrl - 300) // 4, 1000 + np.arange(n - n_ctrl) // 2].astype(np.int64)
    seq[n_ctrl + 1 * n_per: n_ctrl + 1 * n_per + 2] = seq[300]
    base = np.clip(rng.gamma(0.6, 0.05, V), 0.005, 0.4)
    P, valid, captioned, excl = {}, {}, {}, {}
    for f, cov in (("molmo2", 0.85), ("gemma4", 0.93)):
        R = rng.random((n, V)) < base[None, :]
        for a, idx in on_by.items():
            R[np.ix_(idx[idx >= n_ctrl], [a % V, (a + 7) % V])] |= rng.random((int((idx >= n_ctrl).sum()), 2)) < 0.5
        cap = rng.random(n) < cov; cap[:3] = True
        ref = cap & (rng.random(n) < 0.03); js = cap & ~ref & (rng.random(n) < 0.03)
        ref[:3] = False; js[:3] = False                                  # the three shared controls stay valid
        v = cap & ~ref & ~js
        R[~v] = False; R[5, 3] = v[5]
        P[f] = sparse.csr_matrix(R.astype(np.uint8)); valid[f] = v; captioned[f] = cap; excl[f] = {"refusal": ref, "json": js}
    vu = valid["molmo2"] & valid["gemma4"]
    U = (P["molmo2"].astype(np.int16) + P["gemma4"].astype(np.int16)); U = sparse.diags(vu.astype(np.int16), dtype=np.int16) @ U
    U = sparse.csr_matrix(U); U.eliminate_zeros(); U.data[:] = 1
    P["union"] = sparse.csr_matrix(U, dtype=np.uint8); valid["union"] = vu
    prep = SimpleNamespace(fams=["molmo2", "gemma4"], fams_all=["molmo2", "gemma4", "union"], P=P, valid=valid,
                           keep={f: np.ones(V, bool) for f in ("molmo2", "gemma4", "union")}, strata=rng.integers(0, 3, n),
                           seq_key=seq, seq_half=(seq % 2).astype(np.int8), prio=crop_priority([f"m{i}" for i in range(n)]),
                           captioned=captioned, excl=excl, is_control=is_control, n=n)
    return prep, on_by


def _units_reference(prep, fam, on_all):
    """An independent loop implementation of test_units (S37C-8 / S37C-9)."""
    v, seq, pr = prep.valid[fam], prep.seq_key, prep.prio
    best = {}
    for c in on_all:
        if v[c] and (seq[c] not in best or pr[c] < pr[best[seq[c]]]):
            best[seq[c]] = int(c)
    own = {int(seq[c]) for c in on_all}
    ctrl = {}
    for c in np.flatnonzero(v & prep.is_control):
        if int(seq[c]) in own:
            continue
        if seq[c] not in ctrl or pr[c] < pr[ctrl[seq[c]]]:
            ctrl[seq[c]] = int(c)
    return sorted(best.values()), sorted(ctrl.values())


def _canon(x):
    if isinstance(x, dict):
        return {str(k_): _canon(v) for k_, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 12)
    return x


def _arm_units(B, workers):
    """S37C-8 (sequence units: one crop per sequence, OFF outside the atom's sequences, equal to an independent loop
    reference), S37C-9 (union coverage), S37C-17 (determinism: 1 vs 4 workers, shuffled order)."""
    prep, on_by = _mini_prep()
    set_ctx(prep, B, debug=True)
    res, g = {}, {}
    r = _unit(("atom", 0, on_by[0]))
    o = r["molmo2"]
    on_ref, off_ref = _units_reference(prep, "molmo2", on_by[0])
    seq = prep.seq_key
    one_per_seq = len(set(seq[o["_on"]].tolist())) == len(o["_on"])
    own = set(seq[on_by[0]].tolist())
    disjoint = not (set(seq[o["_off"]].tolist()) & own)
    absent = all(c not in o["_off"] for c in (0, 1, 2))
    rows = np.r_[on_ref, off_ref]; m = np.r_[np.ones(len(on_ref), bool), np.zeros(len(off_ref), bool)]
    ref = enrichment(prep.P["molmo2"][rows], m, prep.strata[rows], prep.keep["molmo2"], B, _rng("atom", 0, 0, 0))
    ks = np.flatnonzero(ref["sig"] & ref["kept"]); ks = ks[np.lexsort((ref["term_idx"][ks], -ref["log10p_exact"][ks]))]
    same = (o["_on"] == on_ref and o["_off"] == off_ref and o["terms"] == ref["term_idx"][ks].tolist()
            and np.allclose(o["stats"]["p_fwer_nominal"], ref["p_fwer"][ks]))
    o1 = _unit(("atom", 1, on_by[1]))["molmo2"]
    shared_excluded = all(c not in o1["_off"] for c in range(300, 304))
    res["S37C-8"] = {"on_units": len(o["_on"]), "on_valid_crops": o["n_on_valid"], "one_crop_per_sequence": bool(one_per_seq),
                     "off_outside_atom_sequences": bool(disjoint), "overlap_controls_absent_from_off": bool(absent),
                     "shared_sequence_controls_excluded": bool(shared_excluded), "equals_loop_reference": bool(same),
                     "n_off": o["n_off"], "n_control_sequences_valid": int(len(set(seq[prep.valid["molmo2"] & prep.is_control].tolist())))}
    g["S37C-8_one_crop_per_sequence_off_outside_atom_sequences"] = bool(one_per_seq and disjoint and absent and shared_excluded)
    g["S37C-8_equals_loop_reference"] = bool(same)
    inter = prep.valid["molmo2"] & prep.valid["gemma4"]
    ok_n = True
    for a, on in on_by.items():
        rr = _unit(("atom", a, on))["union"]
        u_on, u_off = _units_reference(prep, "union", on)
        ok_n &= rr["n_on_valid"] == int(inter[on].sum()) and rr["n_test_units"] == len(u_on) and rr["n_off"] == len(u_off)
        ok_n &= rr["n_test_units"] == len(set(seq[on[inter[on]]].tolist()))
    one_fam = np.flatnonzero(prep.valid["molmo2"] ^ prep.valid["gemma4"])
    absent_rows = (not prep.valid["union"][one_fam].any()) and prep.P["union"][one_fam].nnz == 0
    both_term = bool(prep.P["molmo2"][5, 3] and prep.P["gemma4"][5, 3])
    binary = int(prep.P["union"].data.max()) == 1 and (not both_term or int(prep.P["union"][5, 3]) == 1)
    res["S37C-9"] = {"union_counts_equal_intersection": bool(ok_n), "one_family_crops": int(len(one_fam)),
                     "one_family_crops_absent_from_union": bool(absent_rows), "union_presence_binary": bool(binary),
                     "crop_with_term_in_both_families_checked": both_term}
    g["S37C-9_union_counts_equal_intersection"] = bool(ok_n)
    g["S37C-9_one_family_crops_absent_from_union"] = bool(absent_rows)
    g["S37C-9_two_family_crop_counts_once"] = bool(binary)
    set_ctx(prep, B, debug=False)
    tasks = [("atom", a, on_by[a]) for a in sorted(on_by)]
    r1 = run_units(tasks, 1, every=0)
    sh = list(tasks); np.random.default_rng(3).shuffle(sh)
    r4 = run_units(sh, 4, every=0)
    det = json.dumps(_canon({str(k_): r1[k_] for k_ in sorted(r1)}), sort_keys=True) == json.dumps(_canon({str(k_): r4[k_] for k_ in sorted(r4)}), sort_keys=True)
    res["S37C-17"] = {"identical_1_vs_4_workers_shuffled": bool(det), "units": len(tasks)}
    g["S37C-17_deterministic_across_workers_and_order"] = bool(det)
    return res, g


# ---------------------------------------------------------------------------- the synthetic store (S37C-9/10/11/12/18, S37D-3)
BS_TEXT = {"ok": "A narrow road with a wooden fence, green trees and a white house under a clear sky.",
           "refusal_prose": "I'm sorry, I cannot describe this image.",
           "disclaimer": ("I cannot provide a specific location for this photograph, but the scene shows a quiet village street "
                          "with stone walls, a red roof, a parked car and tall green trees along the edge of the road in daylight."),
           "degenerate": "road road road road road road road road",
           "json_only": "```json\n[{\"point_2d\": [412, 233], \"label\": \"car\"}]\n```",
           "unreadable": "UNREADABLE image"}


def _battery_store(root, seed=SEED):
    """A small synthetic crop store on disk with every input s37c / s37d read, and its ground truth."""
    import yaml
    rng = np.random.default_rng([seed, 18])
    store = os.path.join(root, "store"); chb = os.path.join(root, "chb"); cfg = os.path.join(root, "config"); lg = os.path.join(root, "legc")
    for d in (os.path.join(store, "captions"), os.path.join(store, "terms", "discard"), os.path.join(store, "terms", "band"), chb, cfg, lg):
        os.makedirs(d, exist_ok=True)
    n_ctrl, atoms, n_per = 300, [101, 102, 103, 104, 105, 106], 40
    crop_atoms = [[] for _ in range(n_ctrl)]
    for a in atoms:
        crop_atoms += [[a] for _ in range(n_per)]
    for c in (0, 1, 2):
        crop_atoms[c] = [102]                                            # 3 controls also serve atom 102
    n = len(crop_atoms)
    strata = [("mapillary_expansion", "img"), ("google", "img1"), ("flickr", "img")]
    stc = rng.integers(0, 3, n)
    rr = np.arange(n) * 64 + rng.integers(0, 64, n) + 64 * 1000
    S = pd.DataFrame({"crop_id": [f"r{x}" for x in rr], "region_row": rr, "frame_row": rr // 64, "cell": rr % 64,
                      "cell_r": (rr % 64) // 8, "cell_c": (rr % 64) % 8, "is_control": np.arange(n) < n_ctrl,
                      "atoms": crop_atoms, "n_atoms": [len(x) for x in crop_atoms],
                      "source": [strata[s][0] for s in stc], "image_type": [strata[s][1] for s in stc],
                      "seq_key": rng.integers(0, 400, n), "lv95_easting": rng.uniform(2.5e6, 2.8e6, n),
                      "lv95_northing": rng.uniform(1.1e6, 1.3e6, n)})
    S["seq_half"] = (S.seq_key % 2).astype(np.int8)
    S.to_parquet(os.path.join(store, "sample.parquet"), index=False)
    pd.DataFrame({"atom": atoms + [999], "n_crops": [n_per] * len(atoms) + [0]}).to_parquet(os.path.join(store, "atoms_selected.parquet"), index=False)
    json.dump({"config": "cfg_synthetic"}, open(os.path.join(store, "select_report.json"), "w"))
    bg = [f"bgterm{i:02d}" for i in range(30)]; bgr = np.linspace(0.08, 0.30, 30)
    planted = {101: ["stone wall"], 102: ["wooden fence"], 103: ["discard me", "red roof"], 104: ["bus stop"], 105: ["parked car"], 106: ["hedge"]}
    cls = {f: np.array(["ok"] * n, dtype=object) for f in FAMILIES}
    idx_of = {a: np.flatnonzero([a in x for x in crop_atoms]) for a in atoms}
    a101 = idx_of[101]
    cls["gemma4"][a101[:3]] = "refusal_prose"; cls["gemma4"][a101[3:5]] = "json_only"; cls["gemma4"][a101[5:7]] = "disclaimer"
    cls["gemma4"][idx_of[102][-1]] = "degenerate"
    cls["gemma4"][[10, 11, 12, 13, 14]] = "refusal_prose"; cls["gemma4"][[20, 21, 22, 23]] = "json_only"; cls["gemma4"][30] = "unreadable"
    cls["molmo2"][idx_of[103][:2]] = "refusal_prose"
    captioned = {"gemma4": np.ones(n, bool), "molmo2": np.ones(n, bool)}
    captioned["molmo2"][np.arange(n_ctrl)[rng.random(n_ctrl) < 0.5]] = False     # molmo2 covers ~50 % of the controls
    captioned["molmo2"][[0, 1, 2]] = True
    captioned["molmo2"][idx_of[105][:5]] = False
    cache_rows, now = [], time.time()
    for f in FAMILIES:
        with open(os.path.join(store, "captions", f"arm-empty_{f}.jsonl"), "w") as fh:
            fh.write(json.dumps({"type": "meta", "note": "synthetic"}) + "\n")
            for i in range(n):
                if not captioned[f][i]:
                    continue
                u = S.crop_id[i]; c = cls[f][i]
                if f == "gemma4" and i == 40:                                  # a superseded refusal: the LAST record wins
                    fh.write(json.dumps({"type": "caption", "image_uid": u, "text": BS_TEXT["refusal_prose"]}) + "\n")
                fh.write(json.dumps({"type": "caption", "image_uid": u, "text": BS_TEXT[c]}) + "\n")
                terms = {t for t, r_ in zip(bg, bgr) if rng.random() < r_}
                for a in crop_atoms[i]:
                    if i >= n_ctrl or a == 102:
                        terms |= {t for t in planted[a] if rng.random() < (0.7 if f == "molmo2" else 0.6)}
                        if a == 104 and f == "gemma4" and rng.random() < 0.6:
                            terms.add("shelter")                              # gemma4-only term (S37D-3)
                if c != "ok" and c != "disclaimer":
                    terms |= {"sorry", "json label"}                          # junk that must never reach the presence
                cache_rows.append({"image_uid": u, "model": f, "lang": "en", "terms": sorted(terms)})
        os.utime(os.path.join(store, "captions", f"arm-empty_{f}.jsonl"), (now - 60, now - 60))
    open(os.path.join(lg, "legc_caption_concept.py"), "w").write("# synthetic extractor module\n")
    msha = sha1_file(os.path.join(lg, "legc_caption_concept.py"))
    json.dump({"verdict": "PASS", "module_sha1": msha}, open(os.path.join(lg, "marker.json"), "w"))
    pd.DataFrame(cache_rows).to_parquet(os.path.join(store, "caption_terms_cache.parquet"), index=False)
    json.dump({"n_rows": len(cache_rows), "extractor_sha1": msha}, open(os.path.join(store, "caption_terms_cache.provenance.json"), "w"))
    fill = [f"filler{i:02d}" for i in range(60)]
    rank = {101: ["stone wall", "wall"], 102: ["wooden fence"], 103: ["red roof", "discard me"], 104: ["shelter", "bus stop"],
            105: ["parked car"], 106: ["hedge"]}
    ch_atoms = atoms + [999] + list(range(2000, 2060))
    rows = []
    for a in ch_atoms:
        rt = rank.get(a, []) + [fill[(a + j) % 60] for j in range(50 - len(rank.get(a, [])))]
        rows.append({"atom": a, "n_regions": 2000, "ranked_term_ids": list(range(50)), "ranked_terms": rt, "z_top": [9.0] * 50,
                     "n_sig": 50, "sig_terms": rt})
    pd.DataFrame(rows).to_parquet(os.path.join(chb, "atom_terms_channel_b.parquet"), index=False)
    pd.DataFrame(rows).to_parquet(os.path.join(chb, "atom_terms_channel_b_validation.parquet"), index=False)
    json.dump({"config": "cfg_synthetic", "at": "2026-09-19T11:39:00", "n_sig_atoms": len(rows)}, open(os.path.join(chb, "channel_b_meta.json"), "w"))
    crow = [DC._row("gemma4", "discard me", "G1", 0.4, "> 1/3", 290, 116), DC._row("molmo2", "discard me", "N1", 1.0, "any", 150, 60, risk=True),
            DC._row("gemma4", bg[3], "J4", 0.6, ">= 0.5", 290, 30),
            DC._row("gemma4", bg[5], "J3", 0.7, ">= 0.5", 300, 30, scen="J1")]         # a candidate only if J2 is rejected
    cp = os.path.join(store, "terms", "discard", "discard_candidates.parquet")
    DC.candidates_frame(crow).to_parquet(cp, index=False)
    csha = sha1_file(cp)
    appr = {"approved_by": "user", "when": "synthetic", "store": os.path.realpath(store),
            "families": {f: {"candidates_sha1": csha, "caption_exclusions": {"registered_refusal": "approved", "json_only": "approved"},
                             "terms": [{"term": "discard me", "criteria": ["G1"] if f == "gemma4" else ["N1"], "decision": "discard"}] +
                                      ([{"term": bg[3], "criteria": ["J4"], "decision": "keep"},
                                        {"term": bg[5], "criteria": ["J3"], "decision": "discard"}] if f == "gemma4" else [])}
                         for f in FAMILIES}}
    ap = os.path.join(cfg, "s37c_discard_approved.yaml")
    yaml.safe_dump(appr, open(ap, "w"), sort_keys=False)
    rs = []
    for j in range(40):
        pick = np.sort(rng.choice(n, 40, replace=False))
        rs.append({"random_atom": 5000 + j, "crop_ids": [S.crop_id[i] for i in pick], "activation": [1.0] * 40})
    rsp = os.path.join(store, "terms", "band", "random_sets.parquet")
    pd.DataFrame(rs).to_parquet(rsp, index=False)
    json.dump({"sha1": sha1_file(rsp), "arm": RB.ARM}, open(os.path.join(store, "terms", "band", "random_sets.meta.json"), "w"))
    E = np.random.default_rng([seed, 19]).normal(size=(n, 8)).astype(np.float32)
    pos = {int(x): i for i, x in enumerate(rr)}

    def reader_factory():
        return lambda rows_: RB.center_norm(E[[pos[int(x)] for x in rows_]], np.zeros(8, np.float32))
    over = {"store": store, "approval": ap, "chb_ranking": os.path.join(chb, "atom_terms_channel_b.parquet"),
            "chb_meta": os.path.join(chb, "channel_b_meta.json"), "legc_marker": os.path.join(lg, "marker.json"),
            "legc_module": os.path.join(lg, "legc_caption_concept.py"), "reader_factory": reader_factory}
    truth = {"n": n, "n_ctrl": n_ctrl, "idx_of": idx_of, "cls": cls, "captioned": captioned, "crop_ids": list(S.crop_id),
             "planted": planted, "rank": rank, "bg": bg}
    return over, truth


def _snapshot(d):
    out = {}
    for r_, _, fs in os.walk(d):
        for f in fs:
            q = os.path.join(r_, f); out[os.path.relpath(q, d)] = sha1_file(q)
    return out


def _refuses(fn):
    try:
        fn()
    except SystemExit as e:
        return str(e)
    return ""


def _arm_store(B, workers):
    """S37C-9 (final-run coverage refusal), S37C-10 (caption validity), S37C-11 (approval, discard reporting), S37C-12
    (source-2 inputs), S37C-18 (interim safety), end to end through prepare / band / run on the synthetic store."""
    import tempfile
    import yaml
    res, g = {}, {}
    with tempfile.TemporaryDirectory(prefix="s37c_battery_") as root:
        over, tr = _battery_store(root)
        store = over["store"]; out = os.path.join(root, "interim_out")
        p = store_paths(**dict(over))
        # S37C-10: caption validity
        labs_ok = all(caption_class(BS_TEXT[c]) == c for c in BS_TEXT) and all(
            classify(BS_TEXT[c]) == caption_class(BS_TEXT[c]) for c in BS_TEXT if c != "json_only")
        trunc = '```json\n[\n  {"point": [110, 282], "label": "tree leaf"},\n  {"point": [145, 30'
        labs_ok = labs_ok and is_json_only(trunc) and not is_json_only(BS_TEXT["json_only"] + "\nA car parked by a wall.") \
            and is_json_only('[{"label": "car"}]') and not is_json_only("[a note] A car parked by a wall.")
        prep = prepare(p, list(FAMILIES))
        excl_g = np.isin(tr["cls"]["gemma4"], ("refusal_prose", "json_only", "degenerate", "unreadable"))
        vg_ok = np.array_equal(prep.valid["gemma4"], tr["captioned"]["gemma4"] & ~excl_g)
        disc_kept = bool(prep.valid["gemma4"][tr["idx_of"][101][5:7]].all())
        sup_ok = bool(prep.valid["gemma4"][40])
        junk_out = "sorry" not in prep.voc and "json label" not in prep.voc
        snap0 = _snapshot(os.path.join(store, "terms")); cache0 = sha1_file(p["cache"])
        a = SimpleNamespace(out=out, families="molmo2,gemma4", n_perm=B, workers=2, _over=dict(over))
        cmd_band(a)
        cmd_run(a)
        df = pd.read_parquet(os.path.join(out, "atom_terms_region_crops.parquet")).set_index("atom")
        r101 = df.loc[101]
        cnt_ok = (r101.gemma4_n_on_excluded_refusal == 3 and r101.gemma4_n_on_excluded_json == 2 and r101.gemma4_n_on_valid == 35
                  and df.loc[102].gemma4_n_on_excluded_refusal == 1 and df.loc[103].molmo2_n_on_excluded_refusal == 2)
        set_ctx(prep, B, debug=True)
        u101 = _unit(("atom", 101, atom_on_lists(prep, [101])[101]))["gemma4"]
        bad = set(np.flatnonzero(~prep.valid["gemma4"]).tolist())
        on_off_clean = not (bad & set(u101["_on"])) and not (bad & set(u101["_off"]))
        res["S37C-10"] = {"labels_match_classify": bool(labs_ok), "validity_mask_exact": bool(vg_ok), "disclaimer_kept": disc_kept,
                          "superseded_record_last_wins": sup_ok, "junk_terms_absent": bool(junk_out), "per_atom_exclusion_counts": bool(cnt_ok),
                          "excluded_absent_from_on_and_off": bool(on_off_clean)}
        g["S37C-10_labels_equal_classify"] = bool(labs_ok)
        g["S37C-10_excluded_absent_from_on_off"] = bool(vg_ok and on_off_clean and junk_out and sup_ok)
        g["S37C-10_disclaimer_kept"] = disc_kept
        g["S37C-10_exclusion_counts_correct"] = bool(cnt_ok)
        # S37C-11: discard reporting + approval refusals
        r103 = df.loc[103]
        not_in_terms = all("discard me" not in list(df.loc[103][f"{f}_terms"]) for f in ("molmo2", "gemma4", "union"))
        filt = {f: dict(zip(list(r103[f"{f}_filtered_terms"]), list(r103[f"{f}_filtered_reasons"]))) for f in ("molmo2", "gemma4", "union")}
        in_filt = filt["gemma4"].get("discard me") == "G1" and filt["molmo2"].get("discard me") == "N1" and "discard me" in filt["union"]
        kept_seen = "red roof" in list(r103.gemma4_terms)
        via = {f: list(r103[f"{f}_agrees_with_channel_b_ranking_via_filtered_terms"]) for f in ("molmo2", "gemma4")}
        via_ok = all(v == ["discard me"] for v in via.values()) and all("discard me" not in list(r103[f"{f}_agrees_with_channel_b_ranking_terms"]) for f in via)
        ap = over["approval"]; y0 = open(ap).read()
        a_ok = load_approval(ap, p["candidates"], FAMILIES, store)
        ignored_ok = a_ok["ignored_other_scenario"]["gemma4"] == [tr["bg"][5]] and tr["bg"][5] not in a_ok["discard"]["gemma4"] \
            and bool(prep.keep["gemma4"][prep.voc.index(tr["bg"][5])]) if tr["bg"][5] in prep.voc else False
        r_missing = _refuses(lambda: load_approval(ap + ".absent", p["candidates"], FAMILIES, store))
        yy = yaml.safe_load(y0); yy["families"]["gemma4"]["terms"][0]["decision"] = "pending"
        yaml.safe_dump(yy, open(ap, "w")); r_pending = _refuses(lambda: load_approval(ap, p["candidates"], FAMILIES, store))
        open(ap, "w").write(y0)
        cand_bytes = open(p["candidates"], "rb").read()
        c2 = pd.read_parquet(p["candidates"]); c2.loc[0, "value"] = 0.41; c2.to_parquet(p["candidates"], index=False)
        r_sha = _refuses(lambda: load_approval(ap, p["candidates"], FAMILIES, store))
        open(p["candidates"], "wb").write(cand_bytes)
        yy = yaml.safe_load(y0); yy["approved_by"] = "pending"; yaml.safe_dump(yy, open(ap, "w"))
        r_by = _refuses(lambda: load_approval(ap, p["candidates"], FAMILIES, store)); open(ap, "w").write(y0)
        r_run = _refuses(lambda: cmd_run(SimpleNamespace(out=os.path.join(root, "o2"), families="gemma4", n_perm=B, workers=1,
                                                         _over=dict(over, approval=ap + ".absent"))))
        # a hand-added discard of a term the criteria never proposed ('hedge', atom 106's planted content term)
        yy = yaml.safe_load(y0)
        for f in FAMILIES:
            yy["families"][f]["terms"].append({"term": "hedge", "criteria": ["Z9_invented"], "decision": "discard"})
        yaml.safe_dump(yy, open(ap, "w")); r_noncand = _refuses(lambda: load_approval(ap, p["candidates"], FAMILIES, store)); open(ap, "w").write(y0)
        # a real candidate with an invented criterion id
        yy = yaml.safe_load(y0); yy["families"]["gemma4"]["terms"][0]["criteria"] = ["G1", "Z9_invented"]
        yaml.safe_dump(yy, open(ap, "w")); r_crit = _refuses(lambda: load_approval(ap, p["candidates"], FAMILIES, store)); open(ap, "w").write(y0)
        # reasons come from the candidates file: the yaml lists no criteria, the reason is still G1
        yy = yaml.safe_load(y0); yy["families"]["gemma4"]["terms"][0]["criteria"] = []
        yaml.safe_dump(yy, open(ap, "w")); a_nc = load_approval(ap, p["candidates"], FAMILIES, store); open(ap, "w").write(y0)
        reasons_parquet = a_nc["discard"]["gemma4"].get("discard me") == ["G1"]
        # the approval of another store
        yy = yaml.safe_load(y0); yy["store"] = "/elsewhere/region_segments"
        yaml.safe_dump(yy, open(ap, "w")); r_store = _refuses(lambda: load_approval(ap, p["candidates"], FAMILIES, store)); open(ap, "w").write(y0)
        res["S37C-11_store"] = {"discarded_not_in_terms": bool(not_in_terms), "discarded_in_filtered_with_reasons": bool(in_filt),
                                "kept_term_still_reported": bool(kept_seen), "agreement_via_filtered_terms": via,
                                "other_scenario_discard_ignored": bool(ignored_ok), "refuses_missing": bool(r_missing),
                                "refuses_pending": bool(r_pending), "refuses_sha_mismatch": bool(r_sha), "refuses_not_user": bool(r_by),
                                "run_refuses_without_approval": bool(r_run), "refuses_non_candidate_discard": r_noncand[:160],
                                "refuses_invented_criterion": r_crit[:160], "reasons_from_candidates_file": bool(reasons_parquet),
                                "refuses_other_store": r_store[:160]}
        g["S37C-11_refuses_missing_sha_pending"] = bool(r_missing and r_pending and r_sha and r_by and r_run)
        g["S37C-11_discarded_reported_separately"] = bool(not_in_terms and in_filt and kept_seen)
        g["S37C-11_refuses_non_candidate_and_invented_criterion"] = bool(r_noncand and r_crit)
        g["S37C-11_reasons_from_candidates_file"] = bool(reasons_parquet)
        g["S37C-11_approval_scoped_to_store"] = bool(r_store)
        g["S37C-11_other_scenario_discard_not_applied"] = bool(ignored_ok)
        g["S37C-11_agreement_via_filtered_terms_reported"] = bool(via_ok)
        # S37C-12: source-2 inputs
        chb_ok = load_channel_b_ranking(over["chb_ranking"], over["chb_meta"], p["select_report"])
        r_val = _refuses(lambda: load_channel_b_ranking(over["chb_ranking"].replace(".parquet", "_validation.parquet"), over["chb_meta"], p["select_report"]))
        r_mis = _refuses(lambda: load_channel_b_ranking(over["chb_ranking"] + ".absent", over["chb_meta"], p["select_report"]))
        m0 = open(over["chb_meta"]).read(); mm = json.loads(m0); mm["config"] = "other_cfg"; json.dump(mm, open(over["chb_meta"], "w"))
        r_cfg = _refuses(lambda: load_channel_b_ranking(over["chb_ranking"], over["chb_meta"], p["select_report"])); open(over["chb_meta"], "w").write(m0)
        top_ok = df.loc[101].channel_b_rank_terms.tolist() == (tr["rank"][101] + [f"filler{(101 + j) % 60:02d}" for j in range(8)])
        ag_ok = bool(df.loc[101].molmo2_agrees_with_channel_b_ranking) and "stone wall" in list(df.loc[101].molmo2_agrees_with_channel_b_ranking_terms)
        res["S37C-12"] = {"columns_read": chb_ok["columns_read"], "refuses_validation_path": bool(r_val), "refuses_missing": bool(r_mis),
                          "refuses_config_mismatch": bool(r_cfg), "top10_by_rank": bool(top_ok), "agreement_on_strict_set": ag_ok,
                          "substring_decoy_agree": len(agree(["art", "road"], ["apartment", "railroad"]))}
        g["S37C-12_source2_refusals"] = bool(r_val and r_mis and r_cfg)
        g["S37C-12_reads_exactly_atom_ranked_terms"] = chb_ok["columns_read"] == ["atom", "ranked_terms"] and top_ok
        g["S37C-12_substring_decoys_rejected"] = res["S37C-12"]["substring_decoy_agree"] == 0
        # S37C-9 (final-run coverage refusal) and S37C-18 (interim safety)
        open(p["captions_done"], "w").write("{}")
        why = final_run_refusals(p, prep, list(FAMILIES), B, check_battery=False)
        os.remove(p["captions_done"])
        cov_ref = any("molmo2 captioned" in w for w in why)
        bs = band_status(store_paths(out=out, **dict(over)), prep, B)
        bm = os.path.join(out, "band", "band_meta.json"); b0 = open(bm).read(); j = json.loads(b0); j["vocab_sha1"] = "0" * 40
        json.dump(j, open(bm, "w")); bs_bad = band_status(store_paths(out=out, **dict(over)), prep, B); open(bm, "w").write(b0)
        r_inside = _refuses(lambda: cmd_run(SimpleNamespace(out=os.path.join(store, "terms", "x"), families="gemma4", n_perm=B, workers=1, _over=dict(over))))
        r_final = _refuses(lambda: cmd_run(SimpleNamespace(out=None, families="molmo2,gemma4", n_perm=B, workers=1, _over=dict(over))))
        snap1 = _snapshot(os.path.join(store, "terms"))
        clean = (snap0 == snap1 and not os.path.exists(p["marker"]) and sha1_file(p["cache"]) == cache0
                 and os.path.exists(os.path.join(out, "atom_terms_region_crops.parquet")))
        r999 = df.loc[999]
        band_ok = bs["ok"] and (df["gemma4_band_arm"] == "in_pool (interim)").all() and df.gemma4_n_distinctive_band_q95.notna().any()
        res["S37C-9_store"] = {"final_refusal_reasons": why, "coverage_refusal": bool(cov_ref)}
        res["S37C-18"] = {"refuses_out_inside_terms": bool(r_inside), "final_run_refused": r_final[:200], "store_terms_unchanged": bool(clean),
                          "band_valid": bool(band_ok), "band_invalid_on_vocab_change": (not bs_bad["ok"]) and "vocabulary sha" in bs_bad["why"],
                          "no_crop_atom_row": {"n_crops": int(r999.n_crops), "reason": r999.reason, "underpowered": bool(r999.underpowered)}}
        g["S37C-9_final_run_refuses_low_control_coverage"] = bool(cov_ref)
        g["S37C-18_out_inside_terms_refused"] = bool(r_inside)
        g["S37C-18_interim_leaves_no_marker_or_cache"] = bool(clean and r_final)
        g["S37C-18_band_sha_checks"] = bool(band_ok and res["S37C-18"]["band_invalid_on_vocab_change"])
        g["S37C-18_no_crop_atom_gets_row"] = int(r999.n_crops) == 0 and r999.reason == "no_crops" and bool(r999.underpowered)
        # S37C-21: store contract and store-scoped approval (the s40c masked-crop store writes no image_type / region_row,
        # no atoms_selected.parquet, no select_report.json; s40c_masked_crops.py:65-68)
        seg = os.path.join(root, "region_segments"); os.makedirs(os.path.join(seg, "terms"), exist_ok=True)
        pd.read_parquet(p["sample"]).drop(columns=["image_type", "region_row"]).to_parquet(os.path.join(seg, "sample.parquet"), index=False)
        ps = store_paths(**dict(over, store=seg))
        r_contract = _refuses(lambda: prepare(ps, list(FAMILIES)))
        r_contract_run = _refuses(lambda: cmd_run(SimpleNamespace(out=os.path.join(root, "o3"), families="gemma4", n_perm=B, workers=1,
                                                                  _over=dict(over, store=seg))))
        names_ok = all(x in r_contract for x in ("image_type", "region_row", "atoms_selected.parquet", "select_report.json"))
        ap_seg, ap_sq = approval_path(seg), approval_path(store)
        scoped = ap_seg.endswith("s37c_discard_approved_region_segments.yaml") and ap_seg != ap_sq and \
            store_paths(store=seg)["approval"] == ap_seg and DC.review_md_path(seg) != DC.review_md_path(store)
        res["S37C-21"] = {"refusal": r_contract[:400], "run_refusal": r_contract_run[:120], "names_missing_inputs": bool(names_ok),
                          "approval_paths": [os.path.basename(ap_sq), os.path.basename(ap_seg)], "store_scoped_paths": bool(scoped)}
        g["S37C-21_store_contract_refuses_segment_store"] = bool(r_contract and r_contract_run and names_ok)
        g["S37C-21_approval_and_review_scoped_per_store"] = bool(scoped)
    return res, g


def _arm_discard_stats(B, workers):
    """S37C-11 statistic side: kept-family p-values identical to a run whose vocabulary lacks the discarded columns;
    the 0.85 word exceeds the G1 ceiling and lands in the candidates file."""
    import tempfile
    rng = np.random.default_rng([SEED, 11])
    V = 400; rates = np.clip(rng.gamma(0.5, 0.05, V), 1e-3, 0.5); rates[:5] = [0.85, 0.4, 0.3, 0.2, 0.1]
    X = sparse.csr_matrix((rng.random((2100, V)) < rates[None, :]).astype(np.uint8))
    on = np.r_[np.ones(100, bool), np.zeros(2000, bool)]; st = rng.integers(0, 4, 2100)
    keep = np.ones(V, bool); keep[[0, 7, 11, 50]] = False
    X[:100, 7] = (rng.random((100, 1)) < 0.5).astype(np.uint8)
    X = sparse.csr_matrix(X)
    r_full = enrichment(X, on, st, keep, B, np.random.default_rng(5))
    kept_cols = np.flatnonzero(keep)
    r_red = enrichment(X[:, kept_cols], on, st, np.ones(len(kept_cols), bool), B, np.random.default_rng(5))
    mk = r_full["kept"]
    same = (np.array_equal(kept_cols[r_red["term_idx"]], r_full["term_idx"][mk]) and np.array_equal(r_red["p_fwer"], r_full["p_fwer"][mk])
            and np.array_equal(r_red["sig"], r_full["sig"][mk]))
    ctrl = X[100:]
    hits = {f"w{j}": int(ctrl[:, j].sum()) for j in range(V)}
    rows = DC.crit_generic("gemma4", hits, ctrl.shape[0])
    with tempfile.TemporaryDirectory(prefix="s37c_battery_") as d:
        DC.candidates_frame(rows).to_parquet(os.path.join(d, "c.parquet"), index=False)
        back = pd.read_parquet(os.path.join(d, "c.parquet"))
    in_file = bool(((back.term == "w0") & (back.criterion == "G1")).any())
    disc_sig = bool(r_full["sig"][list(r_full["term_idx"]).index(7)]) if 7 in r_full["term_idx"] else False
    res = {"S37C-11_statistic": {"kept_pvalues_identical_to_reduced_vocabulary": bool(same), "word_085_in_candidates_G1": in_file,
                                 "g1_terms": back.term.tolist(), "discarded_planted_term_tested_in_own_family": disc_sig}}
    g = {"S37C-11_kept_pvalues_identical": bool(same), "S37C-11_word_085_in_candidates": in_file}
    return res, g


def _arm_discard_helper(B, workers):
    """s37c_discard_candidates on synthetic control captions (no spaCy, no store), under the four caption-exclusion
    outcomes: every criterion fires on the term built for it; content words used as markdown labels, sitting in a caption
    that also carries a disclaimer sentence, or bound to one capture season are handled as the review asked (J5 is local:
    a content word outside the refusal sentence is not J5; every row is marked for content-word review); J3 sees the
    JSON-only captions when J2 is rejected; the N2 law equals s37c.hyper_log_sf; the J2 report counts label values and
    per-atom shares; the outputs are written, the DRAFT has every decision pending, and s37c refuses it as an approval."""
    import tempfile
    import yaml
    rng = np.random.default_rng([SEED, 111])
    n = 400; uids = [f"r{i}" for i in range(n)]
    src = np.where(np.arange(n) < 80, "google", "mapillary_expansion"); itp = rng.choice(np.array(["img1", "img2"]), n)
    season = np.where(np.arange(n) % 4 == 0, "DJF", np.where(np.arange(n) % 4 == 1, "JJA", "NA"))
    meta = pd.DataFrame({"crop_id": uids, "source": src, "image_type": itp, "capture_season": season,
                         "lv95_easting": rng.uniform(2.5e6, 2.8e6, n), "lv95_northing": rng.uniform(1.1e6, 1.3e6, n)})
    ext, texts, classes = {}, {}, {}
    for i, u in enumerate(uids):
        full = ({"tree"} if rng.random() < 0.2 else set()) | ({"road"} if rng.random() < 0.25 else set())      # content
        no_js, no_mk, no_ref, ml = set(full), set(full), set(full), set()
        t = "A road."; c = "ok"
        if rng.random() < 0.85:
            for v in (full, no_js, no_mk, no_ref):
                v.add("ubiquitous word")                                                                    # G1 (0.85)
        if i % 7 == 3:                                                                                      # J3 only if J2 rejected
            full.add("point"); no_mk.add("point"); no_ref.add("point")
            ext[u] = {"full": full, "no_js": no_js, "no_mk": no_mk, "no_ref": no_ref, "meta": ml}
            texts[u] = '```json\n[{"point": [1, 2], "label": "car"}]\n```'; classes[u] = "json_only"
            continue
        if i % 11 == 5:
            full.add("recommendation"); no_js.add("recommendation"); no_ref.add("recommendation")         # J4: only via markup
        if i % 10 == 1:
            full.add("trees"); no_js.add("trees"); no_ref.add("trees"); t = "**Trees:** a dense line of green foliage."  # content label
        if i % 9 == 0:
            full.add("sorry"); no_js.add("sorry"); no_mk.add("sorry"); t = "I'm sorry, I cannot see much. A road."; c = "disclaimer"  # J5
        if i % 12 == 2:
            for v in (full, no_js, no_mk, no_ref):
                v.add("temperate forest")                                                                   # content + disclaimer
            full.add("sorry"); no_js.add("sorry"); no_mk.add("sorry")
            t = "Bare trees, likely a temperate forest in late autumn. I'm sorry, I cannot identify the location."; c = "disclaimer"
        if i % 11 == 0:
            for v in (full, no_js, no_mk, no_ref):
                v.add("blurry")
            ml.add("blurry")                                                                                # J6: attached to 'image'
        if i % 13 == 0:
            for v in (full, no_js, no_mk, no_ref):
                v.add("zzz")                                                                                # J7: no vowel
        if i % 13 == 6:
            for v in (full, no_js, no_mk, no_ref):
                v.add("parked car")                                                                         # N1: 'car' on the list
        if i < 80 and rng.random() < 0.5:
            for v in (full, no_js, no_mk, no_ref):
                v.add("watermark text")                                                                     # N2: google-bound
        if season[i] == "DJF" and rng.random() < 0.5:
            for v in (full, no_js, no_mk, no_ref):
                v.add("winter")                                                                             # N2: season-bound content
        ext[u] = {"full": full, "no_js": no_js, "no_mk": no_mk, "no_ref": no_ref, "meta": ml}; texts[u] = t; classes[u] = c
    rows, info = [], {}
    for scen, allowed in DC.SCENARIOS.items():
        us = [u for u in uids if classes[u] in allowed]
        r, info[scen] = DC.family_candidates("gemma4", {u: ext[u] for u in us}, {u: texts[u] for u in us}, meta, ["car", "lens"],
                                             "synthetic-sha", False, scen)
        rows += r
    df = DC.candidates_frame(rows)
    got = {(r.term, r.criterion) for r in df[df.exclusion_scenario == DC.PRIMARY].itertuples()}
    got_j1 = {(r.term, r.criterion) for r in df[df.exclusion_scenario == "J1"].itertuples()}
    want = {("ubiquitous word", "G1"), ("recommendation", "J4"), ("sorry", "J5"), ("blurry", "J6"), ("zzz", "J7"),
            ("parked car", "N1"), ("watermark text", "N2")}
    j3_scen = ("point", "J3") in got_j1 and ("point", "J3") not in got
    content_clean = not any(t in ("tree", "road") for t, _ in got | got_j1)
    j5_local = ("temperate forest", "J5") not in got
    label_flagged = bool(((df.term == "trees") & (df.criterion == "J4")).any() and df[df.term == "trees"].content_word_risk_review.all())
    wr = df[(df.term == "winter") & (df.criterion == "N2") & (df.exclusion_scenario == DC.PRIMARY)]
    season_flagged = bool(len(wr) and wr.content_word_risk_review.all() and wr.detail.str.startswith("capture_season=DJF").any())
    all_flagged = bool(df.content_word_risk_review.all())
    per_level = bool((df[(df.criterion == "N2")].detail.str.contains("=")).all())
    # the N2 law: stratified_log_sf_at equals hyper_log_sf at y (several strata, small / large K, y beyond support)
    r2 = np.random.default_rng([SEED, 112])
    Ns = r2.integers(20, 200, 7); ns = np.minimum(r2.integers(0, 40, 7), Ns); ns[2] = 0
    Ks = np.stack([np.minimum(r2.binomial(Ns, p_), Ns) for p_ in np.r_[r2.uniform(0, 0.02, 150), r2.uniform(0.02, 0.6, 60)]], 1)
    Tt = hyper_log_sf(Ks, Ns, ns); yv = np.minimum(r2.integers(0, 12, Ks.shape[1]), int(ns.sum())); yv[:5] = int(ns.sum())
    fast = DC.stratified_log_sf_at(Ks, Ns, ns, yv); slow = Tt[np.arange(Ks.shape[1]), yv]
    law_ok = bool(np.allclose(np.exp(fast), np.exp(slow), rtol=1e-9, atol=1e-280))
    # the J2 report
    jr = DC.json_only_report({"a": "json_only", "b": "json_only", "c": "ok", "d": "json_only"},
                             {"a": ["Car", "tree"], "b": ["car"], "d": []}, {"a", "c"}, np.array(["a", "b", "c", "d"], dtype=object),
                             np.array([7, 7, 7, 8]), np.array([0, 1, 2, 3]))
    jr_ok = (dict(jr["labels_all_top"]) == {"car": 2, "tree": 1} and dict(jr["labels_controls_top"]) == {"car": 1, "tree": 1}
             and jr["n_json_only_all"] == 3 and jr["atoms_share_gt_50pct"] == 2)
    with tempfile.TemporaryDirectory(prefix="s37c_battery_") as d:
        fi = {"gemma4": dict(scenarios=info, provisional=False, n_controls=n, n_controls_captioned=n, json_only_report=jr,
                             exclusions={"all": {"n": n, "J1": 0, "J2": 58, "disclaimer": 0}, "ctrl": {"n": n, "J1": 0, "J2": 58, "disclaimer": 0}})}
        sha, md = DC.write_outputs(d, df, {"gemma4": texts}, fi, {"when": "synthetic", "term_source": "synthetic"}, store=d)
        y = yaml.safe_load(open(os.path.join(d, "discard_approval_DRAFT.yaml")))
        files = all(os.path.exists(os.path.join(d, f)) for f in ("discard_candidates.parquet", "discard_candidates.md",
                                                                  "discard_approval_DRAFT.yaml", "discard_candidates_meta.json"))
        tt = y["families"]["gemma4"]["terms"]
        pend = all(t["decision"] == "pending" and t["content_word_risk_review"] for t in tt) and y["families"]["gemma4"]["candidates_sha1"] == sha \
            and set(y["families"]["gemma4"]["caption_exclusions"].values()) == {"pending"} and y["store"] == os.path.realpath(d) \
            and any(t["term"] == "point" and t["exclusion_scenarios"] == ["J1", "none"] for t in tt)
        md_ok = "what J2 removes" in md and "only under another caption-exclusion outcome" in md and "marked for content-word review" in md
        draft_refused = bool(_refuses(lambda: load_approval(os.path.join(d, "discard_approval_DRAFT.yaml"),
                                                            os.path.join(d, "discard_candidates.parquet"), ["gemma4"], d)))
    res = {"discard_helper": {"criteria_found_primary": sorted(f"{t}:{c}" for t, c in got), "missing": sorted(f"{t}:{c}" for t, c in want - got),
                              "j3_only_when_json_only_kept": bool(j3_scen), "content_terms_proposed": not content_clean,
                              "j5_local_temperate_forest_not_proposed": bool(j5_local), "label_content_word_flagged": label_flagged,
                              "season_bound_content_word_flagged_per_level": season_flagged, "every_row_flagged": all_flagged,
                              "n2_one_row_per_level": per_level, "n2_law_equals_hyper_log_sf": law_ok, "json_only_report": bool(jr_ok),
                              "outputs_written": files, "draft_all_pending_flagged_scoped": bool(pend), "md_sections": bool(md_ok),
                              "draft_refused_as_approval": draft_refused}}
    g = {"discard_helper_every_criterion_fires": want <= got and j3_scen,
         "discard_helper_content_words_not_proposed_by_local_criteria": bool(content_clean and j5_local),
         "discard_helper_content_words_proposed_are_flagged": bool(label_flagged and season_flagged and all_flagged and per_level),
         "discard_helper_n2_law_exact": law_ok,
         "discard_helper_json_only_report": bool(jr_ok and md_ok),
         "discard_helper_outputs_and_pending_draft": bool(files and pend), "discard_helper_draft_refused": draft_refused}
    return res, g


def _band_world(seed=SEED):
    rng = np.random.default_rng([seed, 13])
    T, d, V0, V = 20, 16, 300, 310
    U = rng.normal(size=(T, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    base = np.r_[np.clip(rng.gamma(0.5, 0.04, V0), 1e-4, 0.5), np.full(V - V0, 0.02)]
    tterms = [rng.choice(V0, int(rng.integers(2, 13)), replace=False) for _ in range(T)]      # 2-12 content terms per topic
    trates = [rng.uniform(0.06, 0.35, len(x)) for x in tterms]                             # at spread rates: counts are not constant
    return {"rng": rng, "T": T, "d": d, "V": V, "V0": V0, "U": U, "base": base, "tterms": tterms, "trates": trates}


def _band_gen(Wb, rng, topics, plant=False):
    n = len(topics)
    emb = Wb["U"][topics] + 0.6 * rng.normal(size=(n, Wb["d"]))
    R = np.tile(Wb["base"], (n, 1))
    for i, t in enumerate(topics):
        R[i, Wb["tterms"][t]] = Wb["trates"][t]
    if plant:
        R[:, Wb["V0"]:] = 0.30
    return emb, (rng.random(R.shape) < R).astype(np.uint8)


def _band_unit(spec):
    Wb = _BW["band"]; k_, i = spec
    r = enrichment(Wb["P"][np.r_[Wb["units"][k_][i], Wb["ctrl"]]], Wb["mask"], np.zeros(len(Wb["mask"]), np.int64),
                   np.ones(Wb["V"], bool), Wb["B"], np.random.default_rng([SEED, 13, ("random", "real", "plant", "knn", "probe").index(k_), i]))
    return (k_, i, int((r["sig"] & r["kept"]).sum()))


def _arm_band(B, workers):
    """S37C-13 band calibration: one generator for real and random units (latent topics; coherence and the number of
    distinctive terms both rise with topic purity)."""
    Wb = _band_world(); rng = Wb["rng"]
    embs, Xs, units = [], [], {"random": [], "real": [], "plant": [], "knn": [], "probe": []}
    nxt = 0

    def add(emb, X):
        nonlocal nxt
        embs.append(emb); Xs.append(X); ids = np.arange(nxt, nxt + len(emb)); nxt += len(emb); return ids
    ctrl = add(*_band_gen(Wb, rng, rng.integers(0, Wb["T"], 2000)))

    def purity_unit(plant=False):
        pi = 1.0 if rng.random() < 0.3 else rng.random()
        t = rng.integers(0, Wb["T"]); k = int(round(pi * 100))
        topics = np.r_[np.full(k, t), rng.integers(0, Wb["T"], 100 - k)]
        return add(*_band_gen(Wb, rng, topics, plant))
    for _ in range(400):
        units["random"].append(purity_unit())
    for _ in range(200):
        units["real"].append(purity_unit())
    for _ in range(60):
        units["plant"].append(purity_unit(plant=True))
    pool = add(*_band_gen(Wb, rng, rng.integers(0, Wb["T"], 8000)))
    E = np.vstack(embs)
    mu = RB.center_norm(E, np.zeros(Wb["d"], np.float32)).mean(0).astype(np.float32)
    Epool = RB.center_norm(E[pool], mu)
    for _ in range(60):
        s = rng.integers(0, len(pool)); sim = Epool @ Epool[s]
        units["knn"].append(pool[np.argsort(-sim, kind="stable")[:100]])
    e1 = np.tile(Wb["U"][0] * 5, (100, 1)); x1 = _band_gen(Wb, rng, np.zeros(100, int))[1]
    units["probe"].append(add(e1, x1))                                    # all-identical embeddings: coherence 1
    units["probe"].append(units["random"][0])                             # an in-range unit
    E = np.vstack(embs)
    Wb.update(P=sparse.csr_matrix(np.vstack(Xs)), ctrl=ctrl, units=units, B=B,
              mask=np.r_[np.ones(100, bool), np.zeros(len(ctrl), bool)])
    _BW["band"] = Wb
    specs = [(k_, i) for k_ in units for i in range(len(units[k_]))]
    stat = {}
    for k_, i, v in _bmap(_band_unit, specs, workers):
        stat[(k_, i)] = v
    n_all = len(E); valid = {"f": np.ones(n_all, bool)}
    reader = lambda rows_: RB.center_norm(E[np.asarray(rows_)], mu)
    F, S_ = {}, {}
    for k_ in units:
        ft = RB.unit_features(units[k_], valid, np.arange(n_all), np.zeros(n_all, bool), np.arange(n_all), reader)["f"]
        F[k_] = np.column_stack([ft[x] for x in RB.FEATURES]); S_[k_] = np.array([stat[(k_, i)] for i in range(len(units[k_]))], float)
    out = {}
    for k_ in ("real", "plant", "knn", "probe"):
        out[k_] = RB.band_match(F[k_], S_[k_], F["random"], S_["random"], k=N_BAND_MATCH)
    above = lambda k_: float(np.mean(S_[k_] > out[k_]["band_q95"]))
    coh = F["random"][:, 1]
    res = {"S37C-13": {"real_above_q95": above("real"), "plant_above_q95": above("plant"), "knn_above_q95": above("knn"),
                       "knn_extrapolated": float(out["knn"]["band_extrapolated"].mean()),
                       "probe_coherence": F["probe"][:, 1].tolist(), "random_coherence_range": [float(coh.min()), float(coh.max())],
                       "probe_extrapolated": out["probe"]["band_extrapolated"].tolist(),
                       "median_distinctive": {k_: float(np.median(S_[k_])) for k_ in S_},
                       "real_percentile_mean": float(np.nanmean(out["real"]["band_percentile"])),
                       "real_at_or_above_q95": float(np.mean(S_["real"] >= out["real"]["band_q95"])),
                       "random_distinctive_counts": np.bincount(S_["random"].astype(int)).tolist()}}
    g = {"S37C-13_real_units_above_q95_le_10pct": above("real") <= 0.10,
         "S37C-13_planted_units_above_q95_ge_80pct": above("plant") >= 0.80,
         "S37C-13_knn_clusters_above_q95_le_10pct": above("knn") <= 0.10,
         "S37C-13_extrapolated_flag": bool(out["probe"]["band_extrapolated"][0]) and not bool(out["probe"]["band_extrapolated"][1])}
    return res, g


# ---------------------------------------------------------------------------- S37C-19 / S37C-20: sequences + long tail
# The measured structure the crop-level battery could not see (review 2026-09-21 evening):
#  - vocabulary spectrum: piecewise log-log through the gemma4 control prevalence (v2/review_2026-09-21/s37c_fix/
#    vocab_measurements.json c_control_prevalence: rank 1 at 0.259, 28 terms >= 0.10, 86 >= 0.05, 1,141 with df >= 20 of
#    4,973 controls) and the vocabulary floor (20 valid crops of ~320,000) at rank 47,000;
#  - same-sequence pair dependence: a non-anchor crop copies each of its sequence anchor's term indicators with
#    probability 0.09 (marginals unchanged), which reproduces the measured pooled P(B|A)/P(w) of 39.9 / 6.8 / 2.3 for words
#    at 0.05-0.5 % / 0.5-5 % / >= 5 % as 44 / 5.6 / 1.8 (review scratch exp_pair_copy.py, measure_pair_dependence.py);
#  - control sequences: the 4,999 control crops fall in 2,466 capture sequences (sizes measured on sample.parquet
#    2026-09-21, below); an atom's 100 crops fall in 66 sequences (the median n_sequences of the 3,348 core atoms).
LT_KNOTS = ((1, 0.259), (28, 0.10), (86, 0.05), (1141, 20 / 4973), (47000, 20 / 320000))
PAIR_COPY = 0.09
CTRL_SEQ_SIZES = {1: 1824, 2: 294, 3: 110, 4: 63, 5: 46, 6: 20, 7: 24, 8: 10, 9: 9, 10: 9, 11: 8, 12: 7, 13: 10, 14: 3, 15: 3, 16: 7,
                  19: 1, 24: 2, 30: 3, 31: 1, 34: 1, 36: 1, 38: 1, 39: 2, 40: 1, 42: 1, 50: 2, 56: 1, 58: 1, 65: 1}
ATOM_SEQ_SHAPE = (34, 32)          # 34 same-sequence pairs + 32 single crops = 100 crops in 66 sequences


def _lt_rates():
    kx, ky = np.log([k_ for k_, _ in LT_KNOTS]), np.log([v for _, v in LT_KNOTS])
    return np.exp(np.interp(np.log(np.arange(1, LT_KNOTS[-1][0] + 1)), kx, ky))


def _lt_rows(rng, n, rates, dense_cols, sparse_cols):
    """n independent crops: Bernoulli(rates) per term (dense draw for rates > 1 %, binomial counts + positions for the
    tail, where collisions are negligible). CSR 0/1."""
    V = len(rates)
    D = rng.random((n, len(dense_cols)), dtype=np.float32) < rates[dense_cols][None, :].astype(np.float32)
    r1, c1 = np.nonzero(D)
    cnt = rng.binomial(n, rates[sparse_cols]); r2 = rng.integers(0, n, int(cnt.sum())); c2 = np.repeat(sparse_cols, cnt)
    M = sparse.csr_matrix((np.ones(len(r1) + len(r2), np.uint8), (np.r_[r1, r2], np.r_[dense_cols[c1], c2])), shape=(n, V))
    M.sum_duplicates(); M.data[:] = 1
    return M


def _lt_sequences(rng, sizes, rates, dense_cols, sparse_cols, c=PAIR_COPY):
    """Crops of consecutive sequences of the given sizes; every non-anchor crop copies each term indicator of its
    sequence's anchor (first crop) with probability c, else keeps an independent draw: B = (A and Bi) or (A only, kept
    with prob c) or (Bi only, kept with prob 1 - c), so P(B_w) = r_w."""
    sizes = np.asarray(sizes, np.int64); n = int(sizes.sum())
    X = _lt_rows(rng, n, rates, dense_cols, sparse_cols)
    start = np.repeat(np.cumsum(sizes) - sizes, sizes)
    dep = np.flatnonzero(np.arange(n) != start)
    if len(dep) == 0:
        return X
    A = X[start[dep]].astype(np.int8); Bi = X[dep].astype(np.int8)
    I = A.multiply(Bi).tocsr(); Ao = (A - I).tocsr(); Bo = (Bi - I).tocsr()
    Ao.eliminate_zeros(); Bo.eliminate_zeros()
    Ao.data = (Ao.data * (rng.random(len(Ao.data)) < c)).astype(np.int8); Bo.data = (Bo.data * (rng.random(len(Bo.data)) >= c)).astype(np.int8)
    Bn = (I + Ao + Bo).tocsr(); Bn.eliminate_zeros()
    keep = np.flatnonzero(np.arange(n) == start)
    Y = sparse.vstack([X[keep], Bn.astype(np.uint8)]).tocsr()
    inv = np.empty(n, np.int64); inv[np.r_[keep, dep]] = np.arange(n)
    Y = Y[inv]; Y.data[:] = 1
    return Y


def _pairs_world(seed=SEED, n_null=400, n_plant=40, n_plant_terms=3):
    """Controls in the measured sequence sizes, null atoms and planted atoms (3 terms 2 % -> 30 %) in the measured
    sequence shape, all with the measured pair dependence, on the measured long-tail spectrum."""
    rng = np.random.default_rng([seed, 19])
    rates = _lt_rates(); V = len(rates)
    dense_cols = np.flatnonzero(rates > 0.01); sparse_cols = np.flatnonzero(rates <= 0.01)
    names = list(CTRL_STRATA); probs = np.array([CTRL_STRATA[k_] for k_ in names], float); probs /= probs.sum()
    csz = np.repeat(np.array(list(CTRL_SEQ_SIZES)), list(CTRL_SEQ_SIZES.values())); rng.shuffle(csz)
    blocks, seq, st, half, on_by, planted = [], [], [], [], {}, {}
    nxt_row, nxt_seq = 0, 0

    def add(sizes, r_):
        nonlocal nxt_row, nxt_seq
        sizes = np.asarray(sizes, np.int64)
        blocks.append(_lt_sequences(rng, sizes, r_, dense_cols, sparse_cols))
        s_ids = nxt_seq + np.arange(len(sizes)); nxt_seq += len(sizes)
        seq.append(np.repeat(s_ids, sizes)); st.append(np.repeat(rng.choice(len(names), len(sizes), p=probs), sizes))
        half.append(np.repeat(rng.integers(0, 2, len(sizes)), sizes))
        rows = nxt_row + np.arange(int(sizes.sum())); nxt_row += int(sizes.sum())
        return rows
    ctrl = add(csz, rates)
    shape = np.r_[np.full(ATOM_SEQ_SHAPE[0], 2), np.ones(ATOM_SEQ_SHAPE[1], np.int64)]
    pool = np.flatnonzero((rates >= 0.015) & (rates <= 0.025))
    for i in range(n_null):
        on_by[("null", i)] = add(shape, rates)
    for i in range(n_plant):
        pl = rng.choice(pool, n_plant_terms, replace=False); r_ = rates.copy(); r_[pl] = 0.30
        on_by[("plant", i)] = add(shape, r_); planted[i] = [int(x) for x in pl]
    X = sparse.vstack(blocks).tocsr(); n = X.shape[0]
    is_control = np.zeros(n, bool); is_control[ctrl] = True
    t = np.ones(n, bool); z = np.zeros(n, bool)
    prep = SimpleNamespace(fams=["gemma4"], fams_all=["gemma4"], P={"gemma4": X}, valid={"gemma4": t}, keep={"gemma4": np.ones(V, bool)},
                           strata=np.concatenate(st).astype(np.int64), seq_key=np.concatenate(seq).astype(np.int64),
                           seq_half=np.concatenate(half).astype(np.int8), prio=crop_priority([f"lt{i}" for i in range(n)]),
                           captioned={"gemma4": t}, excl={"gemma4": {"refusal": z, "json": z}}, is_control=is_control, n=n)
    return {"prep": prep, "on_by": on_by, "planted": planted, "ctrl": ctrl, "rates": rates, "V": V}


def _pair_ratio(Wp, lo, hi, n_pairs=20000, seed=SEED):
    """Pooled P(second crop has w | first has w) / P(w) over words with a rate in [lo, hi), on the null atoms' pairs (the
    calibration check against the measured 39.9 / 6.8 / 2.3)."""
    X = Wp["prep"].P["gemma4"]; r = Wp["rates"]
    firsts = []
    for (k_, i), rows in Wp["on_by"].items():
        if k_ == "null":
            firsts.append(rows[:2 * ATOM_SEQ_SHAPE[0]:2])
    a = np.concatenate(firsts)[:n_pairs]
    A = X[a]; Bm = X[a + 1]
    cols = np.flatnonzero((r >= lo) & (r < hi))
    both = np.asarray(A[:, cols].multiply(Bm[:, cols]).sum(0)).ravel(); ya = np.asarray(A[:, cols].sum(0)).ravel()
    return float(both.sum() / (ya * r[cols]).sum()) if ya.sum() else float("nan")


def _crop_level_unit(spec):
    """The crop-level path (every ON crop vs every control crop) the review showed to be anti-conservative."""
    Wp = _BW["pairs"]; kind, i = spec
    on = Wp["on_by"][(kind, i)]; rows = np.r_[on, Wp["ctrl"]]
    m = np.r_[np.ones(len(on), bool), np.zeros(len(Wp["ctrl"]), bool)]
    prep = Wp["prep"]
    r = enrichment(prep.P["gemma4"][rows], m, prep.strata[rows], prep.keep["gemma4"], _BW["B"], np.random.default_rng([SEED, 191, i]))
    return (i, bool(r["sig"].any()))


def _old_top_half(P, on, off, keep, seq_half, h):
    """The pre-2026-09-21-evening half ranking (delta_lo95), kept only as the S37C-20 positive control."""
    on_h = on[seq_half[on] == h]
    if len(on_h) < 10:
        return []
    yh = np.asarray(P[on_h].sum(0)).ravel(); yo = np.asarray(P[off].sum(0)).ravel()
    d, _, lo, _ = effect(yh, yo, len(on_h), len(off))
    cand = np.flatnonzero(keep & (d > 0) & (yh > 0))
    return cand[np.lexsort((cand, -lo[cand]))][:K].tolist()


def _arm_pairs(B, workers):
    """S37C-19: null atoms with the measured same-sequence pair dependence, through the REAL unit path (sequence units),
    must hold the per-atom family-wise rate (<= 31 of 400); the crop-level path on the same atoms must exceed it (the arm
    can see the defect); planted 2 % -> 30 % terms recovered. S37C-20: on the measured long-tail spectrum, >= 95 % of
    planted atoms reproduce a planted term across the capture halves under the exact-score ranking; the old delta_lo95
    ranking, run on the same halves, must not (positive control)."""
    Wp = _pairs_world(); prep = Wp["prep"]
    _BW.clear(); _BW.update(pairs=Wp, B=B)
    calib = {f"{lo}-{hi}": _pair_ratio(Wp, lo, hi) for lo, hi in ((0.0005, 0.005), (0.005, 0.05), (0.05, 1.0))}
    set_ctx(prep, B, main_only=True)
    tasks = [("random", i, Wp["on_by"][("null", i)]) for i in range(400)] + \
            [("atom", 10000 + i, Wp["on_by"][("plant", i)]) for i in range(len(Wp["planted"]))]
    out = run_units(tasks, workers, every=0)
    nl = [out[("random", i)]["gemma4"] for i in range(400)]
    n_false = sum(bool(o["terms"]) for o in nl)
    units = [o["n_test_units"] for o in nl]; offs = [o["n_off"] for o in nl]
    crop_level = _bmap(_crop_level_unit, [("null", i) for i in range(400)], workers)
    n_false_crop = sum(x for _, x in crop_level)
    pl = [out[("atom", 10000 + i)]["gemma4"] for i in range(len(Wp["planted"]))]
    rec = [bool(set(o["terms"]) & set(Wp["planted"][i])) for i, o in enumerate(pl)]
    repro = [bool(set(o["top_half0"]) & set(o["top_half1"]) & set(Wp["planted"][i])) for i, o in enumerate(pl)]
    in_top0 = [len(set(o["top_half0"]) & set(Wp["planted"][i])) for i, o in enumerate(pl)]
    old = []
    P = prep.P["gemma4"]; keep = prep.keep["gemma4"]
    for i in range(len(Wp["planted"])):
        _, on_u, off_u, _ = test_units("gemma4", Wp["on_by"][("plant", i)])
        t0, t1 = (_old_top_half(P, on_u, off_u, keep, prep.seq_half, h) for h in (0, 1))
        old.append(bool(set(t0) & set(t1) & set(Wp["planted"][i])))
    lo19, hi19 = wilson(n_false, 400)
    res = {"S37C-19": {"pair_dependence_calibration_pooled_ratio": calib, "measured_pooled_ratio": {"0.0005-0.005": 39.9, "0.005-0.05": 6.8, "0.05-1.0": 2.3},
                       "null_atoms": 400, "null_atoms_with_any_false_term_sequence_units": int(n_false), "wilson95": [lo19, hi19],
                       "null_atoms_with_any_false_term_crop_level_path": int(n_false_crop),
                       "test_units_median": float(np.median(units)), "off_units_median": float(np.median(offs)),
                       "planted_atoms": len(pl), "planted_recovered": float(np.mean(rec)), "vocabulary": int(Wp["V"])},
           "S37C-20": {"planted_atoms": len(pl), "planted_reproduced_across_halves_exact_score": float(np.mean(repro)),
                       "mean_planted_in_half0_top10_of_3": float(np.mean(in_top0)),
                       "planted_reproduced_across_halves_old_delta_lo95_positive_control": float(np.mean(old))}}
    g = {"S37C-19_seq_units_null_fwer_le_31_of_400": n_false <= 31,
         "S37C-19_crop_level_path_exceeds_31_of_400_positive_control": n_false_crop > 31,
         "S37C-19_planted_recovered_ge_95pct": float(np.mean(rec)) >= 0.95,
         "S37C-20_planted_reproduced_across_halves_ge_95pct": float(np.mean(repro)) >= 0.95,
         "S37C-20_old_ranking_below_95pct_positive_control": float(np.mean(old)) < 0.95}
    return res, g


def _enrichment_dense_reference(Pd, on_mask, strata, keep_col, B, rng):
    """An independent dense implementation (per-term scipy pmf convolution, explicit loops) for S37C-15."""
    from scipy.stats import hypergeom
    Pd = np.asarray(Pd, np.int64); on_mask = np.asarray(on_mask, bool)
    K = Pd.sum(0); live = np.flatnonzero(K > 0); Pd = Pd[:, live]; K = K[live]
    lev, sc = np.unique(strata, return_inverse=True); sc = np.asarray(sc).ravel()
    n_on = int(on_mask.sum()); n_off = len(on_mask) - n_on; y = Pd[on_mask].sum(0)
    T = np.zeros((len(live), n_on + 1))
    for w in range(len(live)):
        pmf = np.array([1.0])
        for s in range(len(lev)):
            gs = sc == s; ns = int((on_mask & gs).sum())
            if ns == 0:
                continue
            pmf = np.convolve(pmf, hypergeom.pmf(np.arange(ns + 1), int(gs.sum()), int(Pd[gs, w].sum()), ns))
        T[w] = np.log(np.clip(np.cumsum(pmf[::-1])[::-1], 1e-300, 1.0))
    O = np.zeros((len(sc), B))
    groups = [np.flatnonzero(sc == s) for s in np.unique(sc)]
    for b in range(B):
        for gg in groups:
            k = int(on_mask[gg].sum())
            if k:
                O[rng.choice(gg, k, replace=False), b] = 1
    Y = np.rint(O.T @ Pd).astype(np.int64)
    s_obs = np.array([-T[w, y[w]] for w in range(len(live))]); s_null = np.array([[-T[w, Y[b, w]] for w in range(len(live))] for b in range(B)])
    kc = np.asarray(keep_col, bool)[live]; p = np.ones(len(live))
    for sel in (kc, ~kc):
        if sel.any():
            m = s_null[:, sel].max(1)
            p[np.flatnonzero(sel)] = [(1 + int((m >= s).sum())) / (B + 1) for s in s_obs[sel]]
    a_, b_, d_, e_ = y + 0.5, n_on - y + 0.5, (K - y) + 0.5, n_off - (K - y) + 0.5
    delta = np.log(a_ / b_) - np.log(d_ / e_)
    return dict(term_idx=live, y_on=y, K=K, p_fwer=p, delta=delta, sig=(p <= ALPHA) & (delta > 0), log10p_exact=s_obs / np.log(10))


def _arm_exact(B, workers):
    """S37C-14 exactness and S37C-15 sparse vs dense."""
    from scipy.stats import hypergeom
    rng = np.random.default_rng([SEED, 14])
    Kv = np.array([0, 1, 5, 20, 110, 3000, 4300]); T = hyper_log_sf(Kv[None, :], np.array([5100]), np.array([100]))
    ys = np.array([0, 1, 3, 4, 10, 95, 97])
    e1 = bool(np.allclose(np.exp(T[np.arange(len(Kv)), ys]), hypergeom.sf(ys - 1, 5100, Kv, 100), rtol=1e-6, atol=1e-300))
    N_s, n_s, K_s = np.array([300, 60, 900]), np.array([20, 40, 40]), np.array([[30], [6], [90]])
    Ts = hyper_log_sf(K_s, N_s, n_s)
    sim = sum(rng.hypergeometric(K_s[s, 0], N_s[s] - K_s[s, 0], n_s[s], 200000) for s in range(3))
    mc = max(abs(np.exp(Ts[0, y]) - (sim >= y).mean()) for y in (5, 10, 15, 20))
    d, se, lo, z = effect(30, 100, 100, 5000)
    e3 = abs(d - (np.log(30.5 / 70.5) - np.log(100.5 / 4900.5))) < 1e-12 and abs(se - np.sqrt(1 / 30.5 + 1 / 70.5 + 1 / 100.5 + 1 / 4900.5)) < 1e-12 \
        and abs(lo - (d - Z95 * se)) < 1e-12
    tie = fwer_p(np.array([[1.0], [2.0], [2.0], [3.0]]), np.array([2.0]), 4)
    e4 = abs(float(tie[0]) - (1 + 3) / 5) < 1e-12
    res = {"S37C-14": {"unstratified_equals_scipy": e1, "stratified_vs_monte_carlo_max_abs": float(mc), "effect_closed_form": bool(e3),
                       "ties_conservative_p": float(tie[0])}}
    g = {"S37C-14_hyper_log_sf_equals_scipy": e1, "S37C-14_stratified_within_0.004_of_mc": mc < 0.004,
         "S37C-14_effect_closed_form": bool(e3), "S37C-14_ties_conservative": e4}
    V, n = 300, 600
    rates = np.clip(rng.gamma(0.6, 0.06, V), 1e-3, 0.6)
    Pd = (rng.random((n, V)) < rates[None, :]).astype(np.uint8); Pd[:60, :4] |= (rng.random((60, 4)) < 0.6).astype(np.uint8)
    Pd[:, 10] = 0
    on = np.r_[np.ones(60, bool), np.zeros(n - 60, bool)]; st = rng.integers(0, 4, n); keep = np.ones(V, bool); keep[[1, 40, 41]] = False
    rs = enrichment(sparse.csr_matrix(Pd), on, st, keep, B, np.random.default_rng(21))
    rd = _enrichment_dense_reference(Pd, on, st, keep, B, np.random.default_rng(21))
    same = (np.array_equal(rs["term_idx"], rd["term_idx"]) and np.array_equal(rs["y_on"], rd["y_on"]) and np.array_equal(rs["K"], rd["K"])
            and np.array_equal(rs["p_fwer"], rd["p_fwer"]) and np.array_equal(rs["sig"], rd["sig"])
            and np.allclose(rs["delta"], rd["delta"], rtol=1e-12) and np.allclose(rs["log10p_exact"], rd["log10p_exact"], rtol=1e-9, atol=1e-9))
    res["S37C-15"] = {"identical": bool(same), "V": V, "crops": n, "n_sig": int(rs["sig"].sum())}
    g["S37C-15_sparse_equals_dense"] = bool(same)
    return res, g


def _real_shape_probe():
    import resource
    _worker_init()
    rng = np.random.default_rng([SEED, 16])
    t0 = time.time(); Ncr, V, per = 320000, 47000, 40
    zipf = 1.0 / np.arange(1, V + 1) ** 0.9; zipf /= zipf.sum()
    cols = rng.choice(V, Ncr * per, p=zipf).astype(np.int32)
    P = sparse.csr_matrix((np.ones(len(cols), np.uint8), (np.repeat(np.arange(Ncr, dtype=np.int32), per), cols)), shape=(Ncr, V))
    del cols
    P.sum_duplicates(); P.data[:] = 1
    t_build = time.time() - t0
    names = list(CTRL_STRATA); probs = np.array([CTRL_STRATA[k_] for k_ in names], float); probs /= probs.sum()
    strata = rng.choice(len(names), Ncr, p=probs)
    n_on, n_off = 66, 2466                    # measured: median 66 sequences per atom; 2,466 control sequences
    on = rng.choice(Ncr, n_on, replace=False); off = rng.choice(np.setdiff1d(np.arange(Ncr), on), n_off, replace=False)
    rows = np.r_[on, off]; mask = np.r_[np.ones(n_on, bool), np.zeros(n_off, bool)]; keep = np.ones(V, bool)
    t1 = time.time(); enrichment(P[rows], mask, strata[rows], keep, B_PERM, np.random.default_rng(1)); t_strat = time.time() - t1
    t1 = time.time(); enrichment(P[rows], mask, np.zeros(len(rows), np.int64), keep, B_PERM, np.random.default_rng(1)); t_un = time.time() - t1
    off2 = rng.choice(np.setdiff1d(np.arange(Ncr), on), N_OFF2, replace=False); rows2 = np.r_[on, off2]
    m2 = np.r_[np.ones(n_on, bool), np.zeros(N_OFF2, bool)]
    t1 = time.time(); enrichment(P[rows2], m2, strata[rows2], keep, B_PERM, np.random.default_rng(2)); t_sec = time.time() - t1
    sh = (np.arange(Ncr) % 2).astype(np.int8)
    t1 = time.time(); [_top_half(P, on, off, keep, sh, h, strata) for h in (0, 1)]; t_half = time.time() - t1
    return {"build_s": t_build, "stratified_s": t_strat, "unstratified_s": t_un, "second_contrast_s": t_sec, "halves_s": t_half,
            "n_on_units": n_on, "n_off_units": n_off, "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "nnz": int(P.nnz)}


def _arm_memory(B, workers):
    """S37C-16: one real-shape atom (320k x 47k CSR; 66 ON units, 2,466 OFF units, B 200, 13 strata) in a fresh process."""
    import subprocess
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    cp = subprocess.run([sys.executable, "-c", "import json, s37c_region_crop_terms as C; print('PROBE ' + json.dumps(C._real_shape_probe()))"],
                        cwd=HERE, env=env, capture_output=True, text=True, timeout=900)
    line = [x for x in cp.stdout.splitlines() if x.startswith("PROBE ")]
    if cp.returncode or not line:
        raise RuntimeError(f"real-shape probe failed rc={cp.returncode}: {cp.stderr[-800:]}")
    r = json.loads(line[-1][6:])
    atom_s = r["stratified_s"] + r["unstratified_s"]
    per_atom_fam = atom_s + r["second_contrast_s"] + r["halves_s"]
    wk = int(os.environ.get("S37C_WORKERS", "4"))
    proj = {"real_atoms_cpu_h": 3348 * 3 * per_atom_fam / 3600, "band_cpu_h": 8000 * 3 * (r["stratified_s"] + r["second_contrast_s"]) / 3600}
    proj["wall_h_at_workers"] = (proj["real_atoms_cpu_h"] + proj["band_cpu_h"]) / wk
    proj["workers"] = wk
    log(f"  real-shape atom: main test (stratified + unstratified) {atom_s:.2f} s, second contrast {r['second_contrast_s']:.2f} s, "
        f"halves {r['halves_s']:.2f} s, CSR build {r['build_s']:.1f} s, peak RSS {r['maxrss_mb']:.0f} MB; projection "
        f"{json.dumps({k_: round(v, 2) for k_, v in proj.items()})}")
    res = {"S37C-16": dict(r, main_test_s=atom_s, projection=proj)}
    g = {"S37C-16_real_shape_rss_lt_1GB": r["maxrss_mb"] < 1024, "S37C-16_real_shape_main_test_le_1s": atom_s <= 1.0}
    return res, g


def _ast_constants(path):
    out = {}
    for n in ast.parse(open(path).read()).body:
        if isinstance(n, ast.Assign):
            tg = n.targets[0]
            try:
                v = ast.literal_eval(n.value)
            except Exception:
                continue
            if isinstance(tg, ast.Tuple) and isinstance(v, tuple) and len(v) == len(tg.elts):
                out.update({e.id: x for e, x in zip(tg.elts, v) if isinstance(e, ast.Name)})
            elif isinstance(tg, ast.Name):
                out[tg.id] = v
    return out


def _arm_constants(B, workers):
    sel = _ast_constants(os.path.join(HERE, "s37c_region_crop_select.py"))
    s37d = _ast_constants(os.path.join(HERE, "s37d_name_precision.py"))
    ok_sel = all(sel.get(k_) == v for k_, v in (("N_CROP", N_CROP), ("SEQ_CAP", SEQ_CAP), ("MIN_CROP", MIN_CROP), ("N_CONTROL", N_CONTROL))) \
        and (RB.N_CROP, RB.SEQ_CAP, RB.MIN_CROP) == (N_CROP, SEQ_CAP, MIN_CROP)
    sets = RB.select_sets(np.array([0, 1, 2, 3, 4, 0, 1]), np.array([7, 7, 7, 7, 7, 8, 8]), np.array([5., 4., 3., 2., 1., 9., 8.]),
                          np.array([0, 0, 0, 1, 1]), n_crop=3, seq_cap=2, min_crop=2)
    rule = sets.get(7, ([],))[0].tolist() == [0, 1, 3] and sets.get(8, ([],))[0].tolist() == [0, 1]
    res = {"constants": {"selector": {k_: sel.get(k_) for k_ in ("N_CROP", "SEQ_CAP", "MIN_CROP", "N_CONTROL")},
                         "s37d_LIFT_MIN": s37d.get("LIFT_MIN"), "random_band_rule": bool(rule)}}
    g = {"constants_match_selector": bool(ok_sel), "constants_lift_min_matches_s37d": s37d.get("LIFT_MIN") == DC.LIFT_MIN,
         "random_band_selection_rule": bool(rule)}
    return res, g


def run_battery(n_perm=B_PERM, workers=None):
    workers = int(os.environ.get("S37C_WORKERS", "4")) if workers is None else workers
    t0 = time.time(); results, gates = {}, {}
    for arm in (_arm_constants, _arm_exact, _arm_discard_stats, _arm_discard_helper, _arm_units, _arm_store, _arm_band,
                _arm_statistic, _arm_pairs, _arm_memory):
        t1 = time.time()
        r, g = arm(n_perm, workers)
        results.update(r); gates.update(g)
        log(f"{arm.__name__}: {sum(g.values())}/{len(g)} gates pass ({time.time() - t1:.0f} s)")
        for k_, v in g.items():
            if not v:
                log(f"  GATE FAIL {k_}")
    ok = all(gates.values())
    bp = store_paths()["battery"]; os.makedirs(os.path.dirname(bp), exist_ok=True)
    json.dump({"pass": ok, "gates": gates, "results": _canon(results), "n_perm": n_perm, "statistic": STATISTIC, "code_sha": code_sha(),
               "secs": round(time.time() - t0), "when": time.strftime("%F %H:%M")}, open(bp, "w"), indent=2, default=str)
    for k_, v in gates.items():
        print(f"GATE {k_}: {'PASS' if v else 'FAIL'}", flush=True)
    log(f"battery {'PASS' if ok else 'FAIL'} ({sum(gates.values())}/{len(gates)} gates, {time.time() - t0:.0f} s) -> {bp}")
    return 0 if ok else 3


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery").add_argument("--n-perm", type=int, default=B_PERM)
    for c in ("run", "band"):
        sp = sub.add_parser(c)
        sp.add_argument("--n-perm", type=int, default=B_PERM); sp.add_argument("--out", default=None)
        sp.add_argument("--families", default=None); sp.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "battery":
        return run_battery(a.n_perm)
    return cmd_band(a) if a.cmd == "band" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
