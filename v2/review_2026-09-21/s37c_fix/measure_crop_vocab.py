#!/usr/bin/env python
"""measure_crop_vocab.py — READ-ONLY CPU measurement of the region-crop caption vocabulary for the s37c fix (2026-09-21).

Nothing here is applied to any analysis. Every table is a CANDIDATE list for the user's review (a discard list is
vocabulary and needs approval before it touches real data).

Term extraction = the certified A5 extractor exactly as legc_corpus_extract.py builds the cache s37c reads
(legc_corpus_extract.py:42-64): last `type == caption` record per image_uid, captions shorter than 3 chars skipped,
lang = CC.route_lang(text[:400]), doc = CC._nlp(lang)(text[:2000]), terms = CC.terms_from_doc(doc). Imported, not
reimplemented. The caption-format checks use the REGISTERED refusal classifier (s30_refusal_readout.classify /
REFUSAL_RE); the pilot patterns of v2/review_2026-09-21/pilots/offtask.py are reported separately as unregistered.

  (a) refusal / non-description rates: ALL captions of each family + the control crops separately (caption format)
  (b) formatting / boilerplate artefacts that become terms (caption format; term tables on the CONTROL crops)
  (c) most prevalent terms in the CONTROL crops (document frequency)
  (d) capture-nuisance candidates: association of term presence with capture metadata, CONTROL crops only, with a
      place-preserving null (metadata labels permuted within 20-km LV95 cells)
Filter principle (lead): nothing is defined on an atom's crops; atom crops are never read for (b)-(d).

Usage: python measure_crop_vocab.py [--n-perm 500]     (CPU, peak RSS 3.5 GB with the four spaCy lg models; ~2 min)
"""
from __future__ import annotations
import argparse
import collections
import gc
import hashlib
import json
import os
import re
import resource
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
os.environ.setdefault("LANDSCAPE_VARIANT", "7b_v2")       # as the driver (_run_region_crop_captions.sh:16)
os.environ.setdefault("REDUCTION_TAG", "native4096")

import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
GP = os.path.join(REPO, "graph_pipeline")
sys.path.insert(0, GP)
import legc_caption_concept as CC                        # noqa: E402  the certified A5 extractor
from s30_refusal_readout import classify, REFUSAL_RE      # noqa: E402  the registered refusal classifier
from pole_terms import STOP                               # noqa: E402

STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"   # = v2_data/caption_campaign/targeted/region_crops
MANIFEST = os.path.join(GP, "outputs_v2_7b", "manifest.parquet")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(OUT_DIR, "vocab_measurements.json")
FAMILIES = ("gemma4", "molmo2")
SEED = 20260921
DF_MIN_ASSOC = 20                  # (d): terms present in >= 20 control crops (the s37c VOCAB_FLOOR count)
STRATUM_M = 20000                  # (d): place-preserving null strata (20 km LV95 cells)
N_EX = 5

# --- caption-format patterns (definitions of FORMAT, not of content) ---
FMT = {
    "markdown_bold": re.compile(r"\*\*"),
    "markdown_heading": re.compile(r"(?m)^\s{0,3}#{1,6}\s"),
    "bullet_or_numbered_list": re.compile(r"(?m)^\s*(?:[\*\-•]|\d+[.)])\s+"),
    "bold_label_colon": re.compile(r"\*\*[^*\n]{1,80}?:\s*\*\*|\*\*[^*\n]{1,80}?\*\*\s*:"),
    "code_fence": re.compile(r"```"),
    "json_like": re.compile(r"^\s*[\{\[]|\"[A-Za-z_ ]{1,30}\"\s*:\s*[\"\[\{\d]"),
    "html_xml_tag": re.compile(r"</?[A-Za-z][A-Za-z0-9_\-]{0,20}(?:\s[^<>]{0,80})?/?>"),
    "table_row": re.compile(r"(?m)^\s*\|.*\|\s*$"),
    "question_mark": re.compile(r"\?"),
}
# markup spans removed for the "markup-only" term test: bold labels ending in a colon, heading lines, bold-only lines
MARKUP_SPAN = re.compile(r"\*\*[^*\n]{1,80}?:\s*\*\*|\*\*[^*\n]{1,80}?\*\*\s*:|^\s{0,3}#{1,6}\s.*$|^\s*\*\*[^*\n]{1,80}\*\*\s*$", re.M)
# JSON / code-fence SYNTAX removed for the "json-syntax-only" term test: fence tags and "key": tokens (values kept)
JSON_SYNTAX = re.compile(r"```[A-Za-z]*|\"[A-Za-z_][A-Za-z0-9_ ]{0,30}\"\s*:")
FENCED_BLOCK = re.compile(r"```.*?(?:```|$)", re.S)
JSON_KEY = re.compile(r"\"([A-Za-z_][A-Za-z0-9_ ]{0,30})\"\s*:")
# unregistered pilot patterns (v2/review_2026-09-21/pilots/offtask.py:3-5), reported separately, never applied
PILOT = {"refusal/cannot": re.compile(r"\bI (can't|cannot|am unable)|\bimpossible to (say|determine|tell)", re.I),
         "reminder/disclaimer": re.compile(r"reminder|disclaimer|always follow|consult", re.I),
         "second_person_you": re.compile(r"\byou\b", re.I),
         "blurry/low-res": re.compile(r"blurr|low[- ]resolution|pixelat", re.I),
         "close-up": re.compile(r"close[- ]up", re.I)}
# lead-named probes for (b): are these terms at all? (checked, never used as a list)
LEAD_PROBES = ["json", "label", "markdown", "image", "photo", "picture", "photograph", "caption", "google", "google street",
               "dashboard", "windshield", "wiper", "blur", "blurry", "watermark"]
META_NOUNS = {"image", "photo", "photograph", "picture"}          # STOP-listed artefact nouns (pole_terms.py:89-90)
COPULA = {"be", "appear", "seem", "look"}


def log(m):
    print(f"[vocab {time.strftime('%H:%M:%S')} rss {rss_gb():.2f}G] {m}", flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def hkey(u):
    return hashlib.sha1(u.encode()).hexdigest()


def trunc(t, n=320):
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n] + " ..."


# ------------------------------------------------------------------------------------------------ pass 1: all captions
def scan_family(fam, ctrl_ids):
    """Stream one arm file. Format stats + registered refusal classes on ALL captions; keep control texts."""
    path = os.path.join(STORE, "captions", f"arm-empty_{fam}.jsonl")
    last_ctrl, seen = {}, set()
    n, dup, types = 0, 0, collections.Counter()
    cls_all, cls_ctrl = collections.Counter(), collections.Counter()
    re_any_all = re_any_ctrl = 0
    fmt_all, fmt_ctrl = collections.Counter(), collections.Counter()
    pil_all, pil_ctrl = collections.Counter(), collections.Counter()
    opener = collections.Counter()
    ex = collections.defaultdict(list)            # class -> [(hash, uid, text)], smallest-hash selection = deterministic
    nwords = []
    json_keys = collections.Counter(); json_only_all = json_only_ctrl = 0

    def add_ex(k, u, t):
        h = hkey(u); lst = ex[k]
        lst.append((h, u, t)); lst.sort(); del lst[N_EX:]

    with open(path) as f:
        for line in f:
            r = json.loads(line)
            types[r.get("type")] += 1
            if r.get("type") != "caption":
                continue
            u = r["image_uid"]; t = r.get("text") or ""
            if u in seen:
                dup += 1
            seen.add(u)
            n += 1
            is_c = u in ctrl_ids
            if is_c:
                last_ctrl[u] = t
            c = classify(t)
            cls_all[c] += 1
            if is_c:
                cls_ctrl[c] += 1
            if c != "ok":
                add_ex("registered_" + c, u, trunc(t))
            if REFUSAL_RE.search(t):
                re_any_all += 1; re_any_ctrl += is_c
                if c == "ok":
                    add_ex("refusal_re_beyond_250_chars", u, trunc(t))
            for k, p in FMT.items():
                if p.search(t):
                    fmt_all[k] += 1; fmt_ctrl[k] += is_c
            for k, p in PILOT.items():
                if p.search(t):
                    pil_all[k] += 1; pil_ctrl[k] += is_c
                    if k in ("refusal/cannot", "reminder/disclaimer"):
                        add_ex("pilot_" + k, u, trunc(t))
            for k in ("code_fence", "json_like", "html_xml_tag", "table_row"):
                if FMT[k].search(t):
                    add_ex("format_" + k, u, trunc(t))
            w = re.findall(r"[a-z']+", t.lower())
            opener[" ".join(w[:4])] += 1
            if FMT["code_fence"].search(t) or FMT["json_like"].search(t):
                json_keys.update(set(JSON_KEY.findall(t)))
                if len(FENCED_BLOCK.sub("", t).strip()) < 3:
                    json_only_all += 1; json_only_ctrl += is_c
            nwords.append(len(w))
    nw = np.asarray(nwords)
    nc = max(len(last_ctrl), 1)
    res = {
        "file": path, "file_mtime": time.strftime("%F %H:%M", time.localtime(os.path.getmtime(path))),
        "record_types": dict(types), "n_captions": n, "n_duplicate_uid_records": dup,
        "n_control_captioned": len(last_ctrl), "n_control_total": len(ctrl_ids),
        "words_per_caption_q10_50_90": [float(np.percentile(nw, q)) for q in (10, 50, 90)] if len(nw) else None,
        "registered_classify_all": {k: {"n": v, "rate": round(v / n, 5)} for k, v in cls_all.most_common()},
        "registered_classify_control": {k: {"n": v, "rate": round(v / nc, 5)} for k, v in cls_ctrl.most_common()},
        "registered_refusal_re_anywhere_all": {"n": re_any_all, "rate": round(re_any_all / n, 5)},
        "registered_refusal_re_anywhere_control": {"n": re_any_ctrl, "rate": round(re_any_ctrl / nc, 5)},
        "format_all": {k: {"n": v, "rate": round(v / n, 5)} for k, v in sorted(fmt_all.items())},
        "format_control": {k: {"n": v, "rate": round(v / nc, 5)} for k, v in sorted(fmt_ctrl.items())},
        "pilot_patterns_all_UNREGISTERED": {k: {"n": v, "rate": round(v / n, 5)} for k, v in sorted(pil_all.items())},
        "pilot_patterns_control_UNREGISTERED": {k: {"n": v, "rate": round(v / nc, 5)} for k, v in sorted(pil_ctrl.items())},
        "json_or_fenced_captions_top_keys": [{"key": k, "n_captions": v} for k, v in json_keys.most_common(15)],
        "json_only_captions_all": {"n": json_only_all, "rate": round(json_only_all / n, 5), "definition": "nothing but a fenced block (< 3 chars outside the fences)"},
        "json_only_captions_control": {"n": json_only_ctrl, "rate": round(json_only_ctrl / nc, 5)},
        "top_openers_first4words": [{"opener": k, "n": v, "rate": round(v / n, 4)} for k, v in opener.most_common(25)],
        "examples": {k: [{"image_uid": u, "text": t} for _, u, t in v] for k, v in sorted(ex.items())},
    }
    return res, last_ctrl


# ------------------------------------------------------------------------------------------------ extraction
def meta_linked_lemmas(doc):
    """Lemmas syntactically attached to a STOP-listed artefact noun (image/photo/photograph/picture): its head, its
    children, and, when it is the subject of a copula (be/appear/seem/look), the copula's attr/acomp/xcomp/oprd
    complements (one xcomp step)."""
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


def extract_family(texts):
    """{uid: text} -> per-uid dict: full terms (the A5 path), terms without registered-refusal sentences, terms without
    markup spans, meta-linked lemmas. Languages processed one at a time; non-English models freed after use."""
    items = [(u, t) for u, t in texts.items() if len(t) >= 3]
    by_lang = collections.defaultdict(list)
    for u, t in items:
        by_lang[CC.route_lang(t[:400])].append((u, t[:2000]))
    out, lang_n = {}, {k: len(v) for k, v in by_lang.items()}
    n_union_mismatch = 0
    for lang in sorted(by_lang, key=lambda k: (k != "en", k)):
        nlp = CC._nlp(lang)
        its = by_lang[lang]
        docs = nlp.pipe([t for _, t in its], batch_size=64, n_process=1)
        var_ref, var_mk, var_js = {}, {}, {}
        for (u, t), doc in zip(its, docs):
            full = CC.terms_from_doc(doc)
            sents = list(doc.sents)
            flagged = [bool(REFUSAL_RE.search(s.text)) for s in sents]
            if any(flagged):
                var_ref[u] = "".join(s.text_with_ws for s, fl in zip(sents, flagged) if not fl)
            js = JSON_SYNTAX.sub(" ", t)
            if js != t:
                var_js[u] = js
            mk = MARKUP_SPAN.sub(" ", t)
            if mk != t:
                var_mk[u] = mk
            # sentence-level extraction on the same parse (sanity check that terms stay within sentences)
            su = set()
            for s in sents:
                su |= CC.terms_from_doc(s.as_doc())
            n_union_mismatch += int(su != full)
            out[u] = {"lang": lang, "full": full, "no_ref": full, "no_mk": full, "no_js": full, "meta": meta_linked_lemmas(doc)}
        for key, var in (("no_ref", var_ref), ("no_mk", var_mk), ("no_js", var_js)):
            vu = list(var)
            for u, doc in zip(vu, nlp.pipe([var[u] for u in vu], batch_size=64, n_process=1)):
                out[u][key] = CC.terms_from_doc(doc) if len(var[u].strip()) >= 3 else set()
        if lang != "en":
            CC._NLP.pop(lang, None); gc.collect()
        log(f"  lang {lang}: {len(its):,} captions ({len(var_ref):,} with refusal sentences, {len(var_mk):,} with markup spans, {len(var_js):,} with JSON syntax)")
    return out, lang_n, n_union_mismatch


# ------------------------------------------------------------------------------------------------ association (d)
def cramers_v(Xb, onehot):
    """Xb (n, T) float32 presence, onehot (n, k) float32 -> V per term (binary term: V = sqrt(chi2 / n))."""
    n = Xb.shape[0]
    nl = onehot.sum(0)                                  # (k,)
    pt = Xb.sum(0) / n                                  # (T,)
    O1 = onehot.T @ Xb                                  # (k, T)
    E1 = nl[:, None] * pt[None, :]
    E0 = nl[:, None] * (1 - pt)[None, :]
    O0 = nl[:, None] - O1
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.where(E1 > 0, (O1 - E1) ** 2 / E1, 0) + np.where(E0 > 0, (O0 - E0) ** 2 / E0, 0)
    return np.sqrt(chi.sum(0) / n), O1, nl


def assoc_table(X, terms, lab, strata, n_perm, rng, name):
    lab = pd.Series(lab).fillna("NA").astype(str).to_numpy()
    levels = sorted(set(lab)); li = {v: i for i, v in enumerate(levels)}
    codes = np.array([li[v] for v in lab])
    if len(levels) < 2:
        return {"metadata": name, "levels": levels, "skipped": "one level"}
    oh = np.eye(len(levels), dtype=np.float32)[codes]
    V, O1, nl = cramers_v(X, oh)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    ge = np.zeros(len(V)); nullmax = np.zeros(n_perm); nullsum = np.zeros(len(V))
    for p in range(n_perm):
        c2 = codes.copy()
        for g in groups:
            if len(g) > 1:
                c2[g] = codes[rng.permutation(g)]
        Vn, _, _ = cramers_v(X, np.eye(len(levels), dtype=np.float32)[c2])
        ge += Vn >= V; nullmax[p] = Vn.max(); nullsum += Vn
    p_term = (1 + ge) / (n_perm + 1)
    p_fwer = (1 + (nullmax[None, :] >= V[:, None]).sum(1)) / (n_perm + 1)
    # BH on the per-term p
    o = np.argsort(p_term); m = len(p_term); q = np.empty(m)
    q[o] = np.minimum.accumulate((p_term[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    rate = O1 / np.maximum(nl[:, None], 1)                              # (k, T)
    base = X.mean(0)
    lift = rate / np.maximum(base[None, :], 1e-9)
    order = np.argsort(-V)
    rows = []
    for j in order:
        lv = int(np.argmax(np.where(nl[:, None] >= 20, lift, -1)[:, j]))   # top-lift level among levels with >= 20 crops
        rows.append({"term": terms[j], "df_ctrl": int(X[:, j].sum()), "V": round(float(V[j]), 4),
                     "V_null_mean_place_preserving": round(float(nullsum[j] / n_perm), 4),
                     "p_place_preserving": round(float(p_term[j]), 4), "q_bh": round(float(q[j]), 4),
                     "p_fwer_maxT": round(float(p_fwer[j]), 4),
                     "top_lift_level": levels[lv], "top_lift": round(float(lift[lv, j]), 2),
                     "rate_in_top_level": round(float(rate[lv, j]), 4), "rate_overall": round(float(base[j]), 4),
                     "rates_by_level": {levels[k]: round(float(rate[k, j]), 4) for k in range(len(levels))}})
    return {"metadata": name, "levels": {levels[k]: int(nl[k]) for k in range(len(levels))}, "n_terms_tested": len(terms),
            "n_perm": n_perm, "null": "labels permuted within 20-km LV95 cells (place-preserving); p per term + maxT",
            "n_q_le_0.05": int((q <= 0.05).sum()), "n_fwer_le_0.05": int((p_fwer <= 0.05).sum()),
            "V_quantiles_q50_q90_q99": [round(float(np.quantile(V, x)), 4) for x in (0.5, 0.9, 0.99)],
            "fwer_bar_V_0.95": round(float(np.quantile(nullmax, 0.95)), 4),
            "top": rows[:60],
            "all_terms_compact": {"columns": ["term", "df_ctrl", "V", "p_place_preserving", "p_fwer_maxT", "top_lift_level", "top_lift"],
                                  "rows": [[r["term"], r["df_ctrl"], r["V"], r["p_place_preserving"], r["p_fwer_maxT"], r["top_lift_level"], r["top_lift"]] for r in rows]}}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-perm", type=int, default=500)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    S = pd.read_parquet(os.path.join(STORE, "sample.parquet"),
                        columns=["crop_id", "is_control", "global_index", "source", "image_type", "seq_key", "cell_r",
                                 "lv95_easting", "lv95_northing"])
    C = S[S.is_control].reset_index(drop=True)
    import pyarrow.dataset as ds
    man = ds.dataset(MANIFEST).to_table(columns=["global_index", "is_ugc", "camera_type", "fov_variant"],
                                        filter=ds.field("global_index").isin(C.global_index.tolist())).to_pandas()
    C = C.merge(man.drop_duplicates("global_index"), on="global_index", how="left")
    ctrl_ids = set(C.crop_id)
    log(f"{len(S):,} crops, {len(C):,} control crops; manifest joined ({C.is_ugc.notna().sum():,} with capture metadata)")
    del S; gc.collect()

    result = {"meta": {
        "script": os.path.abspath(__file__), "script_sha1": sha(__file__), "when": time.strftime("%F %H:%M"),
        "store": STORE, "extractor": "legc_caption_concept.terms_from_doc via the legc_corpus_extract path",
        "extractor_module_sha1": hashlib.sha1(open(CC.__file__, "rb").read()).hexdigest(),
        "extractor_marker_valid": bool(CC.marker_valid()),
        "refusal_classifier": "s30_refusal_readout.classify / REFUSAL_RE (registered)",
        "inputs": {p: time.strftime("%F %H:%M", time.localtime(os.path.getmtime(p)))
                   for p in [os.path.join(STORE, "sample.parquet"), MANIFEST]},
        "filter_principle": "(b)-(d) term tables computed on CONTROL crops only; atom crops never read; nothing applied"},
        "a_refusal_nondescription": {}, "b_format_artefacts": {}, "c_control_prevalence": {}, "d_capture_association": {}}

    strata = (np.floor(C.lv95_easting / STRATUM_M).astype(int).astype(str) + "_" +
              np.floor(C.lv95_northing / STRATUM_M).astype(int).astype(str)).to_numpy()
    presence = {}
    for fam in FAMILIES:
        res, ctrl_txt = scan_family(fam, ctrl_ids)
        result["a_refusal_nondescription"][fam] = res
        log(f"{fam}: {res['n_captions']:,} captions scanned; {len(ctrl_txt):,} control captions")
        ext, lang_n, n_mis = extract_family(ctrl_txt)
        # zero / few-term captions (controls)
        nterm = {u: len(e["full"]) for u, e in ext.items()}
        few = sorted([u for u, k in nterm.items() if k <= 2], key=hkey)[:N_EX]
        res["control_terms_per_caption_q10_50_90"] = [float(np.percentile(list(nterm.values()), q)) for q in (10, 50, 90)] if nterm else None
        res["control_captions_with_0_terms"] = int(sum(k == 0 for k in nterm.values()))
        res["control_captions_with_le2_terms"] = int(sum(k <= 2 for k in nterm.values()))
        res["examples"]["control_le2_terms"] = [{"image_uid": u, "text": trunc(ctrl_txt[u]), "terms": sorted(ext[u]["full"])} for u in few]
        # per-term counts over control captions
        df = collections.Counter(); ref_only = collections.Counter(); mk_only = collections.Counter(); js_only = collections.Counter(); meta_l = collections.Counter()
        in_ref_cap = collections.Counter()
        n_ref_cap = 0; occ_all = occ_ref = 0
        for u, e in ext.items():
            full = e["full"]; df.update(full)
            ref_only.update(full - e["no_ref"]); mk_only.update(full - e["no_mk"]); js_only.update(full - e["no_js"])
            occ_all += len(full); occ_ref += len(full) if REFUSAL_RE.search(ctrl_txt[u]) else 0
            is_ref = bool(REFUSAL_RE.search(ctrl_txt[u])); n_ref_cap += is_ref
            if is_ref:
                in_ref_cap.update(full)
            ml = e["meta"]
            meta_l.update(t for t in full if any(w in ml for w in re.split(r"[ \-]", t)) or t in ml)
        ncap = max(len(ext), 1)
        base_ref = n_ref_cap / ncap
        # (b) tables
        def tab(counter, min_df=5, min_share=0.5, top=60):
            rows = [{"term": t, "df_ctrl": df[t], "n_via": c, "share": round(c / df[t], 3)} for t, c in counter.items()
                    if df[t] >= min_df and c / df[t] >= min_share]
            rows.sort(key=lambda r: (-r["n_via"], r["term"]))
            return {"n_terms": len(rows), "criterion": f"df_ctrl >= {min_df} and share >= {min_share}", "top": rows[:top]}
        enr = [{"term": t, "df_ctrl": df[t], "n_in_refusal_captions": c, "share_in_refusal_captions": round(c / df[t], 3),
                "lift_vs_base": round(c / df[t] / max(base_ref, 1e-9), 2)} for t, c in in_ref_cap.items() if df[t] >= 10]
        enr.sort(key=lambda r: (-r["share_in_refusal_captions"], -r["df_ctrl"]))
        result["b_format_artefacts"][fam] = {
            "n_control_captions_extracted": len(ext), "lang_routing": lang_n,
            "sentence_union_equals_doc_terms_rate": round(1 - n_mis / ncap, 4),
            "lead_probes_df_ctrl": {p: df.get(p, 0) for p in LEAD_PROBES},
            "lead_probes_in_STOP": [p for p in LEAD_PROBES if p in STOP],
            "markup_only_terms": tab(mk_only),
            "json_syntax_only_terms": tab(js_only),
            "term_occurrence_share_from_refusal_re_captions": round(occ_ref / max(occ_all, 1), 4),
            "refusal_sentence_only_terms": tab(ref_only),
            "refusal_caption_base_rate_ctrl": round(base_ref, 4),
            "refusal_caption_enriched_terms_df_ge_10": {"criterion": "share of the term's control captions that carry REFUSAL_RE anywhere; lift = share / base rate",
                                                         "n_share_ge_0.8": sum(r["share_in_refusal_captions"] >= 0.8 for r in enr),
                                                         "top": enr[:60]},
            "meta_linked_terms": tab(meta_l, min_df=10, min_share=0.5),
        }
        # (c) control prevalence
        n = len(ext)
        rows = [{"term": t, "df_ctrl": c, "df_frac": round(c / n, 4)} for t, c in df.most_common()]
        fr = np.array([r["df_frac"] for r in rows]) if rows else np.zeros(1)
        result["c_control_prevalence"][fam] = {
            "n_control_captions": n, "n_distinct_terms": len(df), "n_terms_df_ge_20": int(sum(c >= 20 for c in df.values())),
            "n_terms_df_frac_ge": {str(x): int((fr >= x).sum()) for x in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60)},
            "top100": rows[:100]}
        presence[fam] = {u: e["full"] for u, e in ext.items()}
        del ext, ctrl_txt; gc.collect()
        log(f"{fam}: (a)-(c) done")

    # union (as s37c builds it: a crop carries a term if either family's caption does)
    uni = collections.defaultdict(set)
    for fam in FAMILIES:
        for u, s in presence[fam].items():
            uni[u] |= s
    presence["union"] = dict(uni)
    cu = collections.Counter(); [cu.update(s) for s in presence["union"].values()]
    result["c_control_prevalence"]["union"] = {"n_control_crops": len(presence["union"]),
                                               "top100": [{"term": t, "df_ctrl": c, "df_frac": round(c / len(presence['union']), 4)} for t, c in cu.most_common(100)]}

    # (d) capture association, control crops only
    meta_cols = {"source": "source", "is_ugc": "is_ugc", "image_type": "image_type", "camera_type": "camera_type",
                 "fov_variant": "fov_variant", "frame_row_cell_r_INFORMATIONAL": "cell_r"}
    for fam in list(FAMILIES) + ["union"]:
        pres = presence[fam]
        idx = np.flatnonzero(C.crop_id.isin(pres.keys()).to_numpy())
        cnt = collections.Counter(); [cnt.update(pres[C.crop_id[i]]) for i in idx]
        terms = sorted(t for t, c in cnt.items() if c >= DF_MIN_ASSOC)
        tid = {t: j for j, t in enumerate(terms)}
        X = np.zeros((len(idx), len(terms)), np.float32)
        for r, i in enumerate(idx):
            for t in pres[C.crop_id[i]]:
                j = tid.get(t)
                if j is not None:
                    X[r, j] = 1
        fam_res = {"n_control_crops": int(len(idx)), "n_terms_df_ge_20": len(terms),
                   "underpowered": bool(len(idx) < 1000)}
        if len(terms) and len(idx) >= 50:
            seqs = C.seq_key.to_numpy()[idx]
            conc = []
            for j, t in enumerate(terms):
                s = pd.Series(seqs[X[:, j] > 0]).value_counts()
                conc.append({"term": t, "df_ctrl": int(X[:, j].sum()), "n_sequences": int(len(s)), "top_sequence_share": round(float(s.iloc[0] / s.sum()), 3)})
            conc.sort(key=lambda r: (-r["top_sequence_share"], -r["df_ctrl"]))
            fam_res["sequence_concentration_top"] = conc[:30]
            src = C.source.to_numpy()[idx]
            fam_res["lead_probe_counts_by_source"] = {pr: {sv: int(sum(1 for r, i in enumerate(idx) if src[r] == sv and pr in pres[C.crop_id[i]])) for sv in sorted(set(src))}
                                                      for pr in LEAD_PROBES if cnt.get(pr, 0) > 0}
            fam_res["source_sizes"] = {sv: int((src == sv).sum()) for sv in sorted(set(src))}
            for name, col in meta_cols.items():
                lab = C[col].to_numpy()[idx]
                fam_res[name] = assoc_table(X, terms, lab, strata[idx], a.n_perm if len(idx) >= 1000 else min(a.n_perm, 200), rng, name)
                log(f"  (d) {fam} {name}: {fam_res[name].get('n_fwer_le_0.05')} terms FWER <= 0.05 of {len(terms)}")
        result["d_capture_association"][fam] = fam_res
    result["meta"]["max_rss_gb"] = round(rss_gb(), 3)
    result["meta"]["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(result, open(OUT, "w"), indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    log(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
