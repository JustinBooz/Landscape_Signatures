#!/usr/bin/env python
"""s37c_discard_candidates — DISCARD CANDIDATES for the s37c square-crop terms: generic, junk and capture-nuisance terms.

Built 2026-09-21 (user: "fix it. that includes filtering/correcting the analysis to discard generic/junk/capture-nuissance
terms"). A discard list is vocabulary, so it needs the user's approval before it touches real data: this helper only
PROPOSES. It writes a reviewable candidate list and a DRAFT approval file with every decision 'pending'; it never writes
config/ and nothing here is applied. s37c applies a term only after the user's decision is copied into
config/s37c_discard_approved_<store>.yaml (store-scoped: the store's basename in the file name and its realpath inside)
with the matching candidates sha1; s37c refuses otherwise, and refuses a decision on any term not proposed here.

FILTER PRINCIPLE (lead, 2026-09-21): every criterion is computed on the random CONTROL crops, on capture metadata or on
caption format only; an atom's crops are never read, so no criterion can be tuned on the outcome.

EVERY ROW IS MARKED content_word_risk_review = True (second review, 2026-09-21 evening): run on the real gemma4 control
captions the criteria proposed genuine landscape and street words (J4: trees, clouds, windows, road markings used as
markdown labels; N2: winter, late autumn, meadow, gravel bound to one source's capture campaigns). A criterion measures
where a word occurs; it cannot tell a content word from junk, so every decision is the user's.

Caption-level (counted and reported here; applied by s37c per the approval, to ON and OFF alike):
  J1 registered_refusal  s30_refusal_readout.classify() in {degenerate, unreadable, refusal_prose} (registered rule;
                          'disclaimer' stays in); rates against the registered 1 % per-cell bar
  J2 json_only           the whole caption is one fenced JSON block (closed, or a single fence cut off at the token limit)
                          or parses as JSON (new; needs approval). The .md shows what J2 removes: the label values of
                          the control J2 captions and of all J2 captions, and the per-atom J2 share quantiles (counts by
                          atom membership: reporting, not a contrast).
Both exclusions are pending decisions, so every term criterion is computed under all four outcomes (exclusion_scenario
= the exclusions APPLIED to the controls: 'J1+J2', 'J1', 'J2', 'none'); s37c uses the rows of the approved outcome.
Term-level candidates (one row per captioner family x scenario x term x criterion; N2 one row per level):
  G1 generic_ceiling      control rate > 1 / LIFT_MIN (LIFT_MIN 3.0, s37d): even a term in every ON crop cannot reach a lift of 3
  J3 format_syntax        share of the term's control occurrences that vanish when fence tags (```lang) and JSON keys
                          ("key":) are removed before extraction >= 0.5, >= 5 control crops (JSON-only captions are in the
                          control set under the scenarios where J2 is rejected: 'point', 'label', 'json')
  J4 markup_label         share that vanish when markdown bold labels ending in a colon, heading lines, bold-only lines and
                          a line-start 'Label:' (capitalised, <= 4 words) are removed >= 0.5, >= 5 control crops
  J5 refusal_bound        LOCAL to the refusal text: share of the term's control occurrences that vanish when the sentences
                          matching REFUSAL_RE are removed before extraction >= 0.5, >= 5 control crops (spaCy sentences,
                          the 2026-09-21 VOCAB measurement's rule). Until 2026-09-21 evening J5 counted co-occurrence
                          with a disclaimer ANYWHERE in the caption and proposed 'temperate forest', 'bark texture'.
  J6 describes_photograph share of occurrences syntactically attached to image / photo / picture / photograph (head, child,
                          or complement of a copula whose subject is one of them; the four lemmas of the A5 STOP list,
                          pole_terms.py:89-90) >= 0.5, >= 5 control crops
  J7 non_word             a character outside [a-zà-ÿ' -], a word shorter than 3 characters, or a word without a vowel
  N1 capture_list         any word on graph_pipeline/outputs_v2_7b/env_axes/capture_terms.txt (s38 capture_partition,
                          extracted verbatim from s38_environment_axes.py by AST)
  N2 capture_source_bound for each term with >= 5 valid control crops and each LEVEL of source, image_type and
                          capture_season (DJF / MAM / JJA / SON from the v2 manifest's capture_date, joined on
                          global_index with source and sample_key identity-checked; undated controls carry no season
                          level): exact one-sided conditional test that presence is enriched in that level's controls
                          (strata = 20-km LV95 place cells; the law of s37c.hyper_log_sf, evaluated by
                          stratified_log_sf_at, exact with the convolution truncated where the mass is zero); BH q <= 0.05
                          over (term, level) pairs AND rate ratio >= 3, the rate ratio being
                          ((y_L + 1/2) / (n_L + 1)) / ((y_out + 1/2) / (n_out + 1)); one row per passing (term, level)
A family with < 98 % of its 4,999 control crops captioned is marked `provisional` (molmo2 on 2026-09-21: 105).
Terms: the certified A5 extractor through the legc_corpus_extract path (last caption record per uid; route_lang(t[:400]);
t[:2000]; CC._nlp(lang).pipe; CC.terms_from_doc), imported, not copied; when STORE/caption_terms_cache.parquet exists
the control term sets must be IDENTICAL to it or the helper refuses.
Outputs STORE/terms/discard/: discard_candidates.parquet, discard_candidates.md (copied to
v2/review_2026-09-21/s37c_fix/discard_candidates_<store>.md), discard_approval_DRAFT.yaml, discard_candidates_meta.json.
Cost: a few minutes, peak ~3.5 GB RSS (spaCy lg models; the 2026-09-21 VOCAB measurement). Run through _gated_run.sh at
8 G, CPU.
Usage (from graph_pipeline/): python s37c_discard_candidates.py run [--families gemma4,molmo2]
"""
from __future__ import annotations
import argparse
import ast
import collections
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STORE = os.environ.get("CAPTION_STORE", os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_crops"))
CAPTURE_LIST = os.path.join(HERE, "outputs_v2_7b", "env_axes", "capture_terms.txt")
S38_FILE = os.path.join(HERE, "s38_environment_axes.py")
MANIFEST = os.path.join(HERE, "outputs_v2_7b", "manifest.parquet")
REVIEW_DIR = os.path.join(REPO, "v2", "review_2026-09-21", "s37c_fix")
FAMILIES = ("gemma4", "molmo2")
LIFT_MIN = 3.0                    # registered, s37d_name_precision.py (the s37c battery asserts equality by AST)
SHARE_MIN, MIN_HITS, Q_MAX, RR_MIN, CELL_M = 0.5, 5, 0.05, 3.0, 20000.0
COVERAGE_MIN, N_CONTROL = 0.98, 4999
META_NOUNS = {"image", "photo", "photograph", "picture"}         # the A5 STOP artefact nouns (pole_terms.py:89-90)
COPULA = {"be", "appear", "seem", "look"}
JSON_SYNTAX = re.compile(r"```[A-Za-z]*|\"[A-Za-z_][A-Za-z0-9_ ]{0,30}\"\s*:")
MARKUP_SPAN = re.compile(r"\*\*[^*\n]{1,80}?:\s*\*\*|\*\*[^*\n]{1,80}?\*\*\s*:|^\s{0,3}#{1,6}\s.*$|^\s*\*\*[^*\n]{1,80}\*\*\s*$"
                         r"|^\s*[-*•]?\s*[A-Z][A-Za-z'&/-]*(?: [A-Za-z'&/-]+){0,3}:", re.M)   # + line-start 'Label:' (<= 4 words)
JSON_LABEL = re.compile(r"\"label\"\s*:\s*\"([^\"]{1,60})\"")
NONWORD_CHARS = re.compile(r"[^a-zà-ÿ' \-]")
VOWELS = set("aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿ")
FILTER_FAMILY = {"G1": "generic", "J3": "junk", "J4": "junk", "J5": "junk", "J6": "junk", "J7": "junk", "N1": "capture", "N2": "capture"}
CRITERION_NAME = {"G1": "generic_ceiling", "J3": "format_syntax", "J4": "markup_label", "J5": "refusal_bound",
                  "J6": "describes_photograph", "J7": "non_word", "N1": "capture_list", "N2": "capture_source_bound"}
# caption classes that enter the control set under each caption-exclusion outcome (key = the exclusions APPLIED)
SCENARIOS = {"J1+J2": ("ok", "disclaimer"),
             "J1": ("ok", "disclaimer", "json_only"),
             "J2": ("ok", "disclaimer", "degenerate", "unreadable", "refusal_prose"),
             "none": ("ok", "disclaimer", "json_only", "degenerate", "unreadable", "refusal_prose")}
PRIMARY = "J1+J2"
LEVEL_FIELDS = ("source", "image_type", "capture_season")
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
COLUMNS = ["family", "exclusion_scenario", "term", "filter_family", "criterion", "value", "threshold", "test_q", "detail",
           "n_control_valid", "n_control_hits", "control_rate", "list_source", "list_sha1", "content_word_risk_review",
           "provisional", "evidence_uids"]


def log(m):
    print(f"[s37c-discard {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def hkey(u):
    return hashlib.sha1(str(u).encode()).hexdigest()


def scenario_key(j1_applied, j2_applied):
    """The caption-exclusion outcome as the key of SCENARIOS (the exclusions applied)."""
    k = "+".join(x for x, on in (("J1", j1_applied), ("J2", j2_applied)) if on)
    return k or "none"


def store_key(store):
    return os.path.basename(os.path.realpath(store).rstrip(os.sep))


def review_md_path(store):
    return os.path.join(REVIEW_DIR, f"discard_candidates_{store_key(store)}.md")


# ------------------------------------------------------------------------------------------ reused rules, verbatim
def capture_partition_source():
    src = open(S38_FILE).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "capture_partition")
    return ast.get_source_segment(src, node)


def capture_partition():
    """s38_environment_axes.capture_partition, executed from its own source text (s38 imports s32/s34/s37, too heavy)."""
    ns = {"np": np}
    exec(compile(capture_partition_source(), S38_FILE, "exec"), ns)
    return ns["capture_partition"]


def read_capture_list(path=CAPTURE_LIST):
    return [ln.strip() for ln in open(path) if ln.strip()]


# ------------------------------------------------------------------------------------------ the N2 law, evaluated fast
def stratified_log_sf_at(K_s, N_s, n_s, y):
    """log P(Y_w >= y_w) with Y_w = sum_s Hypergeometric(N_s, K_sw, n_s): the law of s37c.hyper_log_sf (same pmf, same
    convolution), evaluated only at y_w. Exact: terms are grouped by their largest attainable count
    sum_s min(K_sw, n_s) (powers of two) and each stratum's pmf and the running convolution are cut where every term of
    the group has zero mass. K_s (S, V), N_s (S,), n_s (S,), y (V,)."""
    import s37c_region_crop_terms as T37          # lazy: no import cycle
    K_s = np.atleast_2d(np.asarray(K_s, np.int64)); N_s = np.atleast_1d(np.asarray(N_s, np.int64))
    n_s = np.atleast_1d(np.asarray(n_s, np.int64)); y = np.asarray(y, np.int64)
    keep = n_s > 0; K_s, N_s, n_s = K_s[keep], N_s[keep], n_s[keep]
    V = K_s.shape[1]; out = np.zeros(V)
    top = np.minimum(K_s, n_s[:, None]).sum(0) if len(n_s) else np.zeros(V, np.int64)
    grp = np.ceil(np.log2(top + 1.0)).astype(np.int64)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g); L = int(top[cols].max()) + 1
        dist = np.ones((len(cols), 1))
        for s in range(len(n_s)):
            ks = K_s[s, cols]; m = int(np.minimum(ks, n_s[s]).max())
            if m == 0:
                continue
            yy = np.arange(m + 1, dtype=np.float64)[None, :]; kk = ks.astype(np.float64)[:, None]
            q = np.exp(T37._lnC(kk, yy) + T37._lnC(float(N_s[s]) - kk, float(n_s[s]) - yy) - T37._lnC(float(N_s[s]), float(n_s[s])))
            cur = dist.shape[1]; new = np.zeros((len(cols), min(cur + m, L)))
            for k in range(m + 1):
                w = min(cur, new.shape[1] - k)
                if w > 0:
                    new[:, k:k + w] += dist[:, :w] * q[:, k:k + 1]
            dist = new
        sf = np.cumsum(dist[:, ::-1], axis=1)[:, ::-1]
        yc = y[cols]; ok = yc < sf.shape[1]
        val = np.where(ok, sf[np.arange(len(cols)), np.clip(yc, 0, sf.shape[1] - 1)], 0.0)
        out[cols] = np.log(np.clip(val, 1e-300, 1.0))
    return out


# ------------------------------------------------------------------------------------------ criteria (pure)
def _row(fam, term, crit, value, thr, n_valid, hits, q=np.nan, detail="", list_source="", list_sha1="", risk=True,
         prov=False, ev=(), scen=PRIMARY):
    """One candidate row. content_word_risk_review is True on every row (module docstring); `risk` is kept for callers."""
    return {"family": fam, "exclusion_scenario": scen, "term": term, "filter_family": FILTER_FAMILY[crit], "criterion": crit,
            "value": float(value), "threshold": str(thr), "test_q": float(q), "detail": detail, "n_control_valid": int(n_valid),
            "n_control_hits": int(hits), "control_rate": float(hits / n_valid) if n_valid else float("nan"),
            "list_source": list_source, "list_sha1": list_sha1, "content_word_risk_review": True,
            "provisional": bool(prov), "evidence_uids": list(ev)}


def bh(p):
    p = np.asarray(p, np.float64); m = len(p)
    if m == 0:
        return p
    o = np.argsort(p, kind="stable"); q = np.empty(m)
    q[o] = np.minimum(1.0, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1])
    return q


def crit_generic(fam, hits, n_valid, prov=False, ev=None, scen=PRIMARY):
    """G1: control rate > 1 / LIFT_MIN."""
    thr = 1.0 / LIFT_MIN
    return [_row(fam, t, "G1", h / n_valid, f"> {thr:.4f} (1/LIFT_MIN)", n_valid, h, prov=prov, ev=(ev or {}).get(t, ()), scen=scen)
            for t, h in sorted(hits.items()) if n_valid and h / n_valid > thr]


def crit_share(fam, crit, hits, via, n_valid, prov=False, ev=None, scen=PRIMARY):
    """J3 / J4 / J5 / J6: share of the term's control occurrences explained by (vanishing with) the criterion's text."""
    out = []
    for t, v in sorted(via.items()):
        h = hits.get(t, 0)
        if h >= MIN_HITS and v / h >= SHARE_MIN:
            out.append(_row(fam, t, crit, v / h, f">= {SHARE_MIN} share, >= {MIN_HITS} control crops", n_valid, h,
                            prov=prov, ev=(ev or {}).get(t, ()), scen=scen))
    return out


def crit_nonword(fam, hits, n_valid, prov=False, ev=None, scen=PRIMARY):
    """J7: a character outside [a-zà-ÿ' -], a word shorter than 3 characters, or a word without a vowel."""
    out = []
    for t in sorted(hits):
        ws = [w for w in t.split(" ") if w]
        why = []
        if NONWORD_CHARS.search(t):
            why.append("character")
        if any(len(w) < 3 for w in ws):
            why.append("short word")
        if any(not (set(w) & VOWELS) for w in ws):
            why.append("no vowel")
        if why:
            out.append(_row(fam, t, "J7", 1.0, "any match", n_valid, hits[t], detail="+".join(why), prov=prov,
                            ev=(ev or {}).get(t, ()), scen=scen))
    return out


def crit_capture_list(fam, hits, n_valid, cap_list, cap_sha, prov=False, ev=None, scen=PRIMARY):
    """N1: any word of the term on the capture list (s38 capture_partition verbatim)."""
    terms = sorted(hits)
    flag = capture_partition()(terms, cap_list) if terms else np.zeros(0, bool)
    cap = set(cap_list)
    return [_row(fam, t, "N1", 1.0, "any word on the list", n_valid, hits[t],
                 detail="+".join(w for w in t.lower().split() if w in cap), list_source=os.path.relpath(CAPTURE_LIST, REPO),
                 list_sha1=cap_sha, prov=prov, ev=(ev or {}).get(t, ()), scen=scen)
            for t, f in zip(terms, flag) if f]


def crit_capture_source(fam, X, terms, levels, cells, n_valid, prov=False, ev=None, scen=PRIMARY):
    """N2. X: CSR (valid controls x terms) 0/1; levels: {field: label array over the valid controls; 'NA' = no level};
    cells: place-cell labels. Exact one-sided conditional test per (term, level) within cells; BH over all pairs;
    RR >= RR_MIN. One row per passing (term, level)."""
    from scipy import sparse
    X = sparse.csr_matrix(X, dtype=np.float64)
    hits = np.rint(np.asarray(X.sum(0)).ravel()).astype(np.int64)
    ok = np.flatnonzero(hits >= MIN_HITS)
    if len(ok) == 0:
        return []
    Xo = X[:, ok].tocsr(); ho = hits[ok]
    cu, cc = np.unique(np.asarray(cells), return_inverse=True); cc = cc.ravel()
    G = sparse.csr_matrix((np.ones(len(cc)), (cc, np.arange(len(cc)))), shape=(len(cu), len(cc)))
    K_s = np.rint((G @ Xo).toarray()).astype(np.int64); N_s = np.bincount(cc, minlength=len(cu))
    recs = []
    for field, lab in levels.items():
        lab = np.asarray(lab, dtype=object)
        for L in sorted(set(lab.tolist()) - {"NA"}):
            inL = lab == L
            nL = int(inL.sum()); nO = len(lab) - nL
            if nL == 0 or nO == 0:
                continue
            n_s = np.bincount(cc, weights=inL.astype(float), minlength=len(cu)).astype(np.int64)
            y = np.rint(np.asarray(Xo[inL].sum(0)).ravel()).astype(np.int64)
            p = np.exp(stratified_log_sf_at(K_s, N_s, n_s, y))
            rr = ((y + 0.5) / (nL + 1.0)) / ((ho - y + 0.5) / (nO + 1.0))
            for j in range(len(ok)):
                recs.append((int(ok[j]), f"{field}={L}", float(p[j]), float(rr[j]), int(y[j]), nL))
    q = bh([r[2] for r in recs])
    return [_row(fam, terms[j], "N2", rr, f"BH q <= {Q_MAX} and rate ratio >= {RR_MIN}", n_valid, int(hits[j]), q=qq,
                 detail=f"{lev} ({y}/{nL}, RR {rr:.1f})", prov=prov, ev=(ev or {}).get(terms[j], ()), scen=scen)
            for (j, lev, p, rr, y, nL), qq in zip(recs, q) if qq <= Q_MAX and rr >= RR_MIN]


# ------------------------------------------------------------------------------------------ extraction (A5, imported)
def meta_linked_lemmas(doc):
    """Lemmas syntactically attached to image / photo / photograph / picture: the token's head, its children, and, when it
    is the subject of a copula (be / appear / seem / look), the copula's attr / acomp / oprd complements (with their amod
    and compound children) and one xcomp step (the 2026-09-21 VOCAB measurement's rule)."""
    out = set()
    for tok in doc:
        if tok.lemma_.lower() not in META_NOUNS:
            continue
        out.add(tok.head.lemma_.lower())
        out.update(c.lemma_.lower() for c in tok.children)
        h = tok.head
        if tok.dep_ in ("nsubj", "nsubjpass") and h.lemma_.lower() in COPULA:
            for c in h.children:
                if c.dep_ in ("attr", "acomp", "oprd"):
                    out.add(c.lemma_.lower()); out.update(g.lemma_.lower() for g in c.children if g.dep_ in ("amod", "compound"))
                elif c.dep_ == "xcomp":
                    out.add(c.lemma_.lower())
                    for g in c.children:
                        if g.dep_ in ("attr", "acomp", "oprd"):
                            out.add(g.lemma_.lower()); out.update(x.lemma_.lower() for x in g.children if x.dep_ in ("amod", "compound"))
    return out


def extract_controls(texts):
    """{uid: text} -> {uid: {full, no_js, no_mk, no_ref, meta}} through the certified A5 extractor (legc_corpus_extract
    path); no_ref = the caption without its sentences (spaCy) that match the registered REFUSAL_RE."""
    import gc
    import legc_caption_concept as CC
    from s30_refusal_readout import REFUSAL_RE
    if not CC.marker_valid():
        raise SystemExit("[s37c-discard] REFUSE: the caption-concept (A5) battery marker is invalid")
    by_lang = collections.defaultdict(list)
    for u, t in texts.items():
        if len(t) < 3:
            continue
        by_lang[CC.route_lang(t[:400])].append((u, t[:2000]))
    out = {}
    for lang in sorted(by_lang, key=lambda k: (k != "en", k)):
        nlp = CC._nlp(lang); its = by_lang[lang]
        var = {"no_js": {}, "no_mk": {}, "no_ref": {}}
        for (u, t), doc in zip(its, nlp.pipe([t for _, t in its], batch_size=64, n_process=1)):
            full = CC.terms_from_doc(doc)
            out[u] = {"full": full, "no_js": full, "no_mk": full, "no_ref": full, "meta": meta_linked_lemmas(doc)}
            sents = list(doc.sents); fl = [bool(REFUSAL_RE.search(s.text)) for s in sents]
            if any(fl):
                var["no_ref"][u] = "".join(s.text_with_ws for s, f in zip(sents, fl) if not f)
            for key, rx in (("no_js", JSON_SYNTAX), ("no_mk", MARKUP_SPAN)):
                v = rx.sub(" ", t)
                if v != t:
                    var[key][u] = v
        for key, vv in var.items():
            vu = list(vv)
            for u, doc in zip(vu, nlp.pipe([vv[u] for u in vu], batch_size=64, n_process=1)):
                out[u][key] = CC.terms_from_doc(doc) if len(vv[u].strip()) >= 3 else set()
        if lang != "en":
            CC._NLP.pop(lang, None); gc.collect()
        log(f"  lang {lang}: {len(its):,} control captions extracted")
    return out


def term_counts(ext, texts):
    """Per-term control counters: hits, and the occurrences that vanish without JSON syntax (J3), markup (J4), refusal
    sentences (J5), plus the meta-linked occurrences (J6); and the number of captions carrying REFUSAL_RE."""
    from s30_refusal_readout import REFUSAL_RE
    hits, js, mk, ref, meta = (collections.Counter() for _ in range(5))
    n_ref = 0
    for u, e in ext.items():
        full = e["full"]; hits.update(full)
        js.update(full - e["no_js"]); mk.update(full - e["no_mk"]); ref.update(full - e.get("no_ref", full))
        ml = e["meta"]
        meta.update(t for t in full if t in ml or any(w in ml for w in re.split(r"[ \-]", t)))
        n_ref += bool(REFUSAL_RE.search(texts.get(u, "") or ""))
    return hits, js, mk, ref, meta, n_ref


def evidence(ext, k=3):
    ev = collections.defaultdict(list)
    for u in sorted(ext, key=hkey):
        for t in ext[u]["full"]:
            if len(ev[t]) < k:
                ev[t].append(u)
    return ev


def family_candidates(fam, ext, texts, ctrl_meta, cap_list, cap_sha, prov, scen=PRIMARY):
    """All term-level criteria for one captioner family on the control captions of one exclusion outcome. ctrl_meta:
    crop_id, lv95_easting / lv95_northing and whichever of LEVEL_FIELDS it carries."""
    from scipy import sparse
    hits, js, mk, ref, meta, n_ref = term_counts(ext, texts)
    n_valid = len(ext); ev = evidence(ext)
    rows = []
    rows += crit_generic(fam, hits, n_valid, prov, ev, scen)
    rows += crit_share(fam, "J3", hits, js, n_valid, prov, ev, scen)
    rows += crit_share(fam, "J4", hits, mk, n_valid, prov, ev, scen)
    rows += crit_share(fam, "J5", hits, ref, n_valid, prov, ev, scen)
    rows += crit_share(fam, "J6", hits, meta, n_valid, prov, ev, scen)
    rows += crit_nonword(fam, hits, n_valid, prov, ev, scen)
    rows += crit_capture_list(fam, hits, n_valid, cap_list, cap_sha, prov, ev, scen)
    uids = sorted(ext)
    terms = sorted(hits); tid = {t: j for j, t in enumerate(terms)}
    r = [i for i, u in enumerate(uids) for _ in ext[u]["full"]]
    c = [tid[t] for u in uids for t in ext[u]["full"]]
    X = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(uids), len(terms)))
    cm = ctrl_meta.set_index("crop_id").loc[uids]
    cells = (np.floor(cm.lv95_easting.to_numpy() / CELL_M).astype(np.int64).astype(str).astype(object) + "_" +
             np.floor(cm.lv95_northing.to_numpy() / CELL_M).astype(np.int64).astype(str).astype(object))
    levels = {f: cm[f].fillna("NA").astype(str).to_numpy(object) for f in LEVEL_FIELDS if f in cm.columns}
    rows += crit_capture_source(fam, X, terms, levels, cells, n_valid, prov, ev, scen)
    return rows, {"n_valid_controls": n_valid, "n_refusal_re_captions": n_ref, "n_terms": len(hits)}


def candidates_frame(rows):
    import pandas as pd
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df):
        df = df.sort_values(["family", "exclusion_scenario", "filter_family", "criterion", "term", "detail"],
                            kind="stable").reset_index(drop=True)
    return df


# ------------------------------------------------------------------------------------------ what J2 removes (reporting)
def json_only_report(classes, labels_by_uid, ctrl_ids, crop_ids, atom_flat, atom_parent, top=30):
    """Label values of the J2 (json_only) captions, controls and all, and the per-atom J2 share of the captioned crops
    (counts by atom membership; reporting, not a contrast)."""
    lab_all, lab_ctrl = collections.Counter(), collections.Counter()
    n_all = n_ctrl = n_lab_all = n_lab_ctrl = 0
    for u, labs in labels_by_uid.items():
        if classes.get(u) != "json_only":
            continue
        ls = {x.strip().lower() for x in labs if x.strip()}
        n_all += 1; n_lab_all += bool(ls); lab_all.update(ls)
        if u in ctrl_ids:
            n_ctrl += 1; n_lab_ctrl += bool(ls); lab_ctrl.update(ls)
    cls = np.asarray([classes.get(str(u), "") for u in crop_ids], dtype=object)
    cap = cls != ""; js = cls == "json_only"; bad = np.isin(cls, ("degenerate", "unreadable", "refusal_prose")) | js
    na = int(atom_flat.max()) + 1 if len(atom_flat) else 0
    c_cap = np.bincount(atom_flat, weights=cap[atom_parent].astype(float), minlength=na)
    c_js = np.bincount(atom_flat, weights=js[atom_parent].astype(float), minlength=na)
    c_ok = np.bincount(atom_flat, weights=(cap & ~bad)[atom_parent].astype(float), minlength=na)
    have = c_cap > 0; share = c_js[have] / c_cap[have]
    q = np.quantile(share, [0.5, 0.9, 0.99, 1.0]).round(4).tolist() if len(share) else []
    return {"n_json_only_all": n_all, "n_json_only_all_with_labels": n_lab_all, "n_json_only_controls": n_ctrl,
            "n_json_only_controls_with_labels": n_lab_ctrl, "labels_controls_top": lab_ctrl.most_common(top),
            "labels_all_top": lab_all.most_common(top), "per_atom_share_q50_q90_q99_max": q,
            "atoms_with_captions": int(have.sum()), "atoms_share_gt_25pct": int((share > 0.25).sum()),
            "atoms_share_gt_50pct": int((share > 0.50).sum()),
            "atoms_below_30_valid_because_of_J1_J2": int(((c_cap >= 30) & (c_ok < 30)).sum())}


# ------------------------------------------------------------------------------------------ outputs
def snippet(text, term, n=110):
    t = " ".join((text or "").split()); w = term.split()[0] if term.split() else term
    i = t.lower().find(w.lower())
    if i < 0:
        return t[: 2 * n] + (" ..." if len(t) > 2 * n else "")
    a, b = max(0, i - n), min(len(t), i + len(w) + n)
    return ("... " if a else "") + t[a:b] + (" ..." if b < len(t) else "")


def approval_target(store):
    return os.path.join(REPO, "config", f"s37c_discard_approved_{store_key(store)}.yaml")


def write_outputs(out_dir, df, texts_by_fam, fam_info, meta, store=None):
    import yaml
    store = store or STORE
    os.makedirs(out_dir, exist_ok=True)
    pq_path = os.path.join(out_dir, "discard_candidates.parquet")
    df.to_parquet(pq_path, index=False)
    sha = sha1_file(pq_path)
    meta = dict(meta); meta["candidates_sha1"] = sha; meta["store"] = os.path.realpath(store)
    json.dump(meta, open(os.path.join(out_dir, "discard_candidates_meta.json"), "w"), indent=2, default=str)
    draft = {"approved_by": "pending", "when": "pending", "store": os.path.realpath(store),
             "approval_target": os.path.relpath(approval_target(store), REPO),
             "note": ("DRAFT written by s37c_discard_candidates.py. Every decision is 'pending'. The pipeline session copies "
                      "this file to the approval_target only on the user's per-term word, with approved_by: user; s37c "
                      "refuses while any decision of the approved exclusion outcome is pending, the candidates sha1 differs, "
                      "the store differs, or a decision concerns a term the criteria did not propose. Every term is marked "
                      "content_word_risk_review: the criteria cannot tell a content word from junk."),
             "families": {}}
    for fam in sorted(fam_info):
        sub = df[df.family == fam]
        terms = []
        for t, g in sub.groupby("term", sort=True):
            terms.append({"term": str(t), "criteria": sorted(set(g.criterion)), "exclusion_scenarios": sorted(set(g.exclusion_scenario)),
                          "decision": "pending", "content_word_risk_review": True})
        draft["families"][fam] = {"candidates_sha1": sha, "provisional": bool(fam_info[fam]["provisional"]),
                                  "caption_exclusions": {"registered_refusal": "pending", "json_only": "pending"},
                                  "terms": terms}
    with open(os.path.join(out_dir, "discard_approval_DRAFT.yaml"), "w") as f:
        yaml.safe_dump(draft, f, sort_keys=False, allow_unicode=True, width=120)
    md = render_md(df, texts_by_fam, fam_info, meta)
    open(os.path.join(out_dir, "discard_candidates.md"), "w").write(md)
    return sha, md


GROUPS = (("generic", "Generic (G1): too frequent in random crops for a lift of 3"),
          ("junk", "Caption format, refusal text and non-words (J3-J7): possible junk, each row for review"),
          ("capture", "Capture association (N1, N2): possible capture nuisance, each row for review"))


def _table(L, rows, texts_by_fam, scen_col=False):
    L += [("| scenario " if scen_col else "") + "| family | term | value | q | control hits / valid | detail | control-caption snippets |",
          ("|---" if scen_col else "") + "|---|---|---|---|---|---|---|"]
    for r in rows.itertuples():
        tx = texts_by_fam.get(r.family, {})
        sn = " / ".join('"' + snippet(tx.get(u, ""), r.term).replace("|", "/") + '"' for u in list(r.evidence_uids)[:2])
        prov = " (provisional)" if r.provisional else ""
        q = "" if not np.isfinite(r.test_q) else f"{r.test_q:.3g}"
        L.append((f"| {r.exclusion_scenario} " if scen_col else "") + f"| {r.family}{prov} | {r.term} | {r.value:.3g} | {q} | "
                 f"{r.n_control_hits} / {r.n_control_valid} | {str(r.detail).replace('|', '/')} | {sn} |")
    L.append("")


def render_md(df, texts_by_fam, fam_info, meta):
    L = [f"# Discard candidates for the square-crop terms (s37c) — {meta.get('when', '')}", "",
         "Candidates only. Nothing here is applied: s37c sets a term aside only after the user's decision is recorded in "
         f"`{os.path.relpath(approval_target(meta.get('store', STORE)), REPO)}` with this file's candidates sha1. Every "
         "criterion is computed on the random control crops, capture metadata or caption format, never on an atom's crops.", "",
         "**Every row is marked for content-word review.** The criteria measure where a word occurs in control captions "
         "(too often, inside markup, inside a refusal sentence, with one capture source or season); they cannot tell a "
         "content word from junk. A word listed here is not junk until the user says so.", "",
         f"store `{meta.get('store', '')}`; candidates sha1 `{meta.get('candidates_sha1', '')}`; term source: {meta.get('term_source', '')}.", "",
         "## Caption-level exclusions (J1 registered refusal, J2 JSON-only), against the registered 1 % per-cell bar", ""]
    for fam, info in sorted(fam_info.items()):
        ex = info["exclusions"]
        L.append(f"- **{fam}**{' (PROVISIONAL: controls captioned ' + str(info['n_controls_captioned']) + ' of ' + str(info['n_controls']) + ')' if info['provisional'] else ''}: "
                 f"all captions {ex['all']['n']:,}: J1 {ex['all']['J1']:,} ({ex['all']['J1'] / max(ex['all']['n'], 1):.2%}), "
                 f"J2 {ex['all']['J2']:,} ({ex['all']['J2'] / max(ex['all']['n'], 1):.2%}), disclaimer kept {ex['all']['disclaimer']:,}; "
                 f"controls {ex['ctrl']['n']:,}: J1 {ex['ctrl']['J1']:,} ({ex['ctrl']['J1'] / max(ex['ctrl']['n'], 1):.2%}), "
                 f"J2 {ex['ctrl']['J2']:,} ({ex['ctrl']['J2'] / max(ex['ctrl']['n'], 1):.2%})")
        jr = info.get("json_only_report")
        if jr:
            L.append(f"  - what J2 removes: {jr['n_json_only_all_with_labels']:,} of {jr['n_json_only_all']:,} J2 captions carry "
                     f"\"label\" values; top labels of the control J2 captions ({jr['n_json_only_controls']:,}): "
                     + ", ".join(f"{k} {v}" for k, v in jr["labels_controls_top"]))
            L.append("  - top labels of all J2 captions: " + ", ".join(f"{k} {v}" for k, v in jr["labels_all_top"]))
            L.append(f"  - per-atom J2 share of captioned crops (q50 / q90 / q99 / max): {jr['per_atom_share_q50_q90_q99_max']}; "
                     f"atoms above 25 %: {jr['atoms_share_gt_25pct']:,}, above 50 %: {jr['atoms_share_gt_50pct']:,} of "
                     f"{jr['atoms_with_captions']:,}; atoms with >= 30 captioned crops left below 30 valid by J1 + J2: "
                     f"{jr['atoms_below_30_valid_because_of_J1_J2']:,}")
    L += ["", f"## Candidates when both caption exclusions are applied (scenario {PRIMARY})", ""]
    prim = df[df.exclusion_scenario == PRIMARY]
    for ff, head in GROUPS:
        sub = prim[prim.filter_family == ff]
        L += [f"### {head} ({len(sub):,} rows)", ""]
        for crit in sorted(set(sub.criterion)):
            s2 = sub[sub.criterion == crit]
            L += [f"#### {crit} {CRITERION_NAME[crit]} ({len(s2):,} rows; threshold {s2.threshold.iloc[0]})", ""]
            _table(L, s2, texts_by_fam)
    key = lambda d: set(zip(d.family, d.term, d.criterion))
    base = key(prim)
    oth = df[(df.exclusion_scenario != PRIMARY)]
    oth = oth[[k not in base for k in zip(oth.family, oth.term, oth.criterion)]]
    L += ["## Candidates that exist only under another caption-exclusion outcome", "",
          "Scenario = the exclusions applied to the control captions (J1 = registered refusal, J2 = JSON-only). These rows "
          "matter only if the user rejects an exclusion.", ""]
    if len(oth):
        _table(L, oth, texts_by_fam, scen_col=True)
    else:
        L += ["none", ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------ capture metadata
def join_capture_season(ctrl, manifest=MANIFEST):
    """capture_season (DJF / MAM / JJA / SON, 'NA' without a date) per control crop from the v2 manifest's capture_date
    (YYYY-MM...), joined on global_index; refuses unless every control joins with an equal source and sample_key."""
    import pandas as pd
    import pyarrow.dataset as ds
    man = ds.dataset(manifest).to_table(columns=["global_index", "source", "sample_key", "capture_date"],
                                        filter=ds.field("global_index").isin(ctrl.global_index.tolist())).to_pandas()
    man = man.drop_duplicates("global_index")
    m = ctrl.merge(man, on="global_index", how="left", suffixes=("", "_man"))
    bad = (m.source_man.isna() | (m.source.fillna("").astype(str) != m.source_man.fillna("").astype(str))
           | (m.sample_key.fillna("").astype(str) != m.sample_key_man.fillna("").astype(str)))
    if bool(bad.any()):
        raise SystemExit(f"[s37c-discard] REFUSE: {int(bad.sum())} control crops do not join the manifest on global_index "
                         "with an equal source and sample_key")
    d = m.capture_date.fillna("").astype(str)
    mon = pd.to_numeric(d.where(d.str.match(r"^\d{4}-\d{2}")).str.slice(5, 7), errors="coerce")
    ctrl = ctrl.copy(); ctrl["capture_season"] = mon.map(SEASONS).fillna("NA").to_numpy(object)
    return ctrl


# ------------------------------------------------------------------------------------------ run
def cmd_run(a):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import s37c_region_crop_terms as T37          # caption validity (one definition, shared with s37c and s37d)
    fams = [f for f in (a.families.split(",") if a.families else FAMILIES) if f]
    out_dir = os.path.join(STORE, "terms", "discard")
    need = ["crop_id", "is_control", "atoms", "global_index", "sample_key", "source", "image_type", "lv95_easting", "lv95_northing"]
    miss = [c for c in need if c not in set(pq.read_schema(os.path.join(STORE, "sample.parquet")).names)]
    if miss:
        raise SystemExit(f"[s37c-discard] REFUSE: {STORE}/sample.parquet lacks {miss} (the s37c input contract; see "
                         "s37c_region_crop_terms.check_store_contract)")
    t = pq.read_table(os.path.join(STORE, "sample.parquet"), columns=need)
    crop_ids = np.asarray([str(x) for x in t["crop_id"].to_pylist()], dtype=object)
    atom_flat = pc.list_flatten(t["atoms"]).to_numpy(zero_copy_only=False).astype(np.int64)
    atom_parent = pc.list_parent_indices(t["atoms"]).to_numpy(zero_copy_only=False).astype(np.int64)
    S = t.drop_columns(["atoms"]).to_pandas()
    C = S[S.is_control].reset_index(drop=True); C["crop_id"] = C.crop_id.astype(str)
    C = join_capture_season(C)
    ctrl_ids = set(C.crop_id)
    cap_list = read_capture_list(); cap_sha = sha1_file(CAPTURE_LIST)
    cache = os.path.join(STORE, "caption_terms_cache.parquet")
    rows, texts_by_fam, fam_info = [], {}, {}
    for fam in fams:
        path = os.path.join(STORE, "captions", f"arm-empty_{fam}.jsonl")
        labels = {}
        classes, texts = T37.read_caption_classes(path, keep_text_for=ctrl_ids,
                                                  on_json_only=lambda u, tx, _set=labels.__setitem__: _set(u, JSON_LABEL.findall(tx or "")))
        cnt_all = collections.Counter(classes.values())
        cnt_ctl = collections.Counter(classes[u] for u in ctrl_ids if u in classes)
        captioned = {u: texts[u] for u in sorted(ctrl_ids) if u in classes}
        n_cap = len(captioned)
        prov = n_cap < COVERAGE_MIN * len(ctrl_ids)
        log(f"{fam}: {len(classes):,} captions; controls captioned {n_cap:,} / {len(ctrl_ids):,}{' (provisional)' if prov else ''}")
        ext = extract_controls(captioned)
        if os.path.exists(cache):
            tc = pq.read_table(cache, columns=["image_uid", "model", "terms"],
                               filters=[("model", "=", fam), ("image_uid", "in", sorted(captioned))])      # controls only (memory)
            cmap = {str(u): set(map(str, tt)) for u, tt in zip(tc["image_uid"].to_pylist(), tc["terms"].to_pylist()) if str(u) in captioned}
            # every control valid under the primary outcome must be in the cache with identical terms (s37c refuses a
            # valid caption without a cache row); a J1 / J2 caption is compared whenever the cache holds it
            mis = [u for u in ext if (u in cmap and cmap[u] != ext[u]["full"])
                   or (u not in cmap and classes.get(u) in SCENARIOS[PRIMARY])]
            if mis:
                raise SystemExit(f"[s37c-discard] REFUSE: {len(mis)} {fam} control term sets differ from caption_terms_cache.parquet (e.g. {mis[:3]})")
        info = {}
        for scen, allowed in SCENARIOS.items():
            uids = [u for u in ext if classes.get(u) in allowed]
            r, inf = family_candidates(fam, {u: ext[u] for u in uids}, {u: captioned[u] for u in uids}, C, cap_list, cap_sha, prov, scen)
            rows += r; info[scen] = inf
            log(f"  {fam} scenario {scen}: {inf['n_valid_controls']:,} controls, {len(r):,} candidate rows")
        texts_by_fam[fam] = captioned
        excl = lambda cnt: {"n": sum(cnt.values()), "J1": sum(cnt.get(k, 0) for k in T37.EXCLUDED_CLASSES),
                            "J2": cnt.get("json_only", 0), "disclaimer": cnt.get("disclaimer", 0)}
        fam_info[fam] = dict(scenarios=info, provisional=prov, n_controls=len(ctrl_ids), n_controls_captioned=n_cap,
                             exclusions={"all": excl(cnt_all), "ctrl": excl(cnt_ctl)}, classes_all=dict(cnt_all), classes_ctrl=dict(cnt_ctl),
                             json_only_report=json_only_report(classes, labels, ctrl_ids, crop_ids, atom_flat, atom_parent))
        classes = labels = None                    # free the per-caption maps before the next family
    df = candidates_frame(rows)
    st = os.stat(MANIFEST)
    meta = {"code_sha1": sha1_file(__file__), "s37c_code_sha": T37.code_sha(),
            "term_source": ("caption_terms_cache.parquet sha1 " + sha1_file(cache)) if os.path.exists(cache)
            else "live A5 extraction (legc_caption_concept module sha1 " + sha1_file(os.path.join(HERE, "legc_caption_concept.py")) + ")",
            "capture_list": os.path.relpath(CAPTURE_LIST, REPO), "capture_list_sha1": cap_sha,
            "capture_partition_source_sha1": hashlib.sha1(capture_partition_source().encode()).hexdigest(),
            "s30_refusal_readout_sha1": sha1_file(os.path.join(HERE, "s30_refusal_readout.py")),
            "manifest": {"path": os.path.relpath(MANIFEST, REPO), "bytes": st.st_size, "mtime": time.strftime("%F %H:%M", time.localtime(st.st_mtime))},
            "control_crop_list_sha1": hashlib.sha1("\n".join(sorted(ctrl_ids)).encode()).hexdigest(),
            "scenarios": {k: list(v) for k, v in SCENARIOS.items()}, "primary_scenario": PRIMARY,
            "thresholds": {"G1": f"> 1/{LIFT_MIN}", "share_min": SHARE_MIN, "min_hits": MIN_HITS, "q_max": Q_MAX, "rr_min": RR_MIN,
                           "cell_m": CELL_M, "coverage_min": COVERAGE_MIN, "n2_levels": list(LEVEL_FIELDS)},
            "families": {f: {k: v for k, v in i.items()} for f, i in fam_info.items()}, "when": time.strftime("%F %H:%M")}
    sha, md = write_outputs(out_dir, df, texts_by_fam, fam_info, meta, STORE)
    rv = review_md_path(STORE)
    os.makedirs(os.path.dirname(rv), exist_ok=True)
    open(rv, "w").write(md)
    log(f"{len(df):,} candidate rows ({df.term.nunique() if len(df) else 0:,} terms) -> {out_dir} (sha1 {sha[:12]}); md copied to {rv}")
    return 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("--families", default=None)
    a = ap.parse_args()
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
