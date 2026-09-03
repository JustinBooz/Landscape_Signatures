#!/usr/bin/env python
"""legc_caption_concept — the A5 measured extractor + A4 certification battery
+ A8 weighted-Stouffer consensus for the caption->concept chain
(design: v2/LEGC_DESIGN.md A4/A5/A8; registered 2026-08-14/23).

Battery construction is SEMI-SYNTHETIC: planted terms are injected into each
REAL family's own caption backgrounds, so measured per-family precision (the
A8 consensus weights) reflects each family's actual style + vocabulary
interference — never an assumed capability prior and never purely synthetic
noise. Six registered arms + the A8 correlated-hallucination arm + a GLiNER2
reported delta. Marker CAPTION_CONCEPT_BATTERY_CERTIFIED.marker (sha-pinned)
gates every real-data consumer (§18 consensus, SAE name-prep, axis labels).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pole_terms import LENS_VOCAB, STOP  # noqa: E402  (v1 single source)

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "caption_concept_battery")
MARKER = os.path.join(BATTERY_DIR, "CAPTION_CONCEPT_BATTERY_CERTIFIED.marker")
CAPTION_DIR = "/home/jubooz/landscape_signatures/v2_data/caption_campaign/captions"
FAMILIES = ["gemma4", "gemma4_26b", "qwen35", "molmo2"]

# ---- registered extractor config (A5; sha of this dict rides every output) --
CONFIG = {
    "spacy_models": {"en": "en_core_web_lg", "de": "de_core_news_lg",
                     "fr": "fr_core_news_lg", "it": "it_core_news_lg"},
    "lang_id": "py3langid(en,de,fr,it)",
    "pos_scope": "NOUN PROPN ADJ + participial modifiers (VerbForm=Part)",
    "negation": "dep-parse: det-no/neg child; <=4-hop governor neg; "
                "without/sans/ohne/senza pobj; devoid/lack/absent/free",
    "multiword": "compound-dep chains + hyphenated-amod chains as units; "
                 "plain amod ADJ emitted standalone",
    "counting": "per-caption PRESENCE sets (verbosity-robust)",
}
NEG_DETS = {"no", "kein", "keine", "keinen", "aucun", "aucune", "nessun",
            "nessuna"}
NEG_PREPS = {"without", "sans", "ohne", "senza"}
NEG_LEMMAS = {"absent", "lack", "devoid", "free"}


def log(m):
    print(f"[legc-cc] {m}", flush=True)


_NLP = {}


def _nlp(lang):
    if lang not in _NLP:
        import spacy
        _NLP[lang] = spacy.load(CONFIG["spacy_models"][lang],
                                disable=["ner"])
    return _NLP[lang]


_LANGID = None


def route_lang(text):
    global _LANGID
    if _LANGID is None:
        import py3langid
        _LANGID = py3langid.langid.LanguageIdentifier.from_pickled_model(
            py3langid.langid.MODEL_FILE, norm_probs=True)
        _LANGID.set_languages(["en", "de", "fr", "it"])
    return _LANGID.classify(text)[0]


def _negated(tok):
    for ch in tok.children:
        if ch.dep_ == "neg":
            return True
        if ch.dep_ == "det" and ch.lower_ in NEG_DETS:
            return True
    if tok.dep_ in ("pobj", "obj") and tok.head.lemma_.lower() in NEG_PREPS:
        return True
    cur, hops = tok, 0
    while cur.head is not cur and hops < 4:
        cur = cur.head
        hops += 1
        if any(c.dep_ == "neg" for c in cur.children):
            return True
        if cur.lemma_.lower() in NEG_LEMMAS:
            return True
    return False


def _keep(tok):
    if tok.pos_ in ("NOUN", "PROPN", "ADJ"):
        pass
    elif tok.pos_ == "VERB" and "Part" in tok.morph.get("VerbForm", ()):
        pass
    else:
        return False
    lem = tok.lemma_.lower()
    if len(lem) < 3 or not re.match(r"^[a-zäöüéèêàçûôáíì][a-zäöüéèêàçûôáíì\-]+$",
                                    lem):
        return False
    if lem in STOP or lem in LENS_VOCAB:
        return False
    return True


def extract_presence(text, lang=None):
    """Per-caption PRESENCE set of term units (A5 registered extractor)."""
    if not text or len(text) < 3:
        return set()
    lang = lang or route_lang(text)
    return terms_from_doc(_nlp(lang)(text[:2000]))


def terms_from_doc(doc):
    """Doc-level extraction core (shared by extract_presence and the batched
    nlp.pipe corpus path)."""
    out = set()
    for tok in doc:
        if not _keep(tok) or _negated(tok):
            continue
        lem = tok.lemma_.lower()
        # multiword unit: the head's contiguous left-edge span of kept tokens
        # (+ hyphens) — direct-children collection misses nested chains
        # (spaCy splits "dry-stone" into three tokens; "dry" nests under
        # "stone", not the head — selftest-caught)
        if tok.pos_ in ("NOUN", "PROPN"):
            span = doc[tok.left_edge.i:tok.i + 1]

            def _hyph(t2):
                # flanked by a hyphen -> fragment of a lexical compound
                # ("half-timbered": "half" is STOP-listed but must survive
                # inside the unit — battery-caught as "-timbered house")
                return ((t2.i > 0 and doc[t2.i - 1].text == "-")
                        or (t2.i + 1 < len(doc)
                            and doc[t2.i + 1].text == "-"))
            parts = []
            for t2 in span:
                if t2.text == "-" or t2.i == tok.i:
                    parts.append(t2)
                elif _hyph(t2) and not _negated(t2):
                    parts.append(t2)
                elif _keep(t2) and not _negated(t2) and t2.dep_ in (
                        "compound", "amod", "nmod"):
                    parts.append(t2)
                elif t2.dep_ in ("det", "punct") and t2.text != "-":
                    continue
                else:
                    parts = []
            n_words = sum(1 for t2 in parts if t2.text != "-")
            if n_words >= 2:
                txt = "".join(
                    (t2.text.lower() if t2.i != tok.i else lem)
                    + ("" if (t2.i + 1 < len(doc)
                              and doc[t2.i + 1].text == "-")
                       or t2.text == "-" else " ")
                    for t2 in parts).strip().strip("-")
                out.add(txt)
        out.add(lem)
    return out


# ---------------------------------------------------------------------------
# Fightin' Words salience (informative Dirichlet prior log-odds z)
# ---------------------------------------------------------------------------
def fw_zscores(counts_a, n_a, counts_b, n_b, a0_mass=1000.0):
    """z per term for group A vs group B presence counts (Monroe et al.).
    Prior = a0_mass TOTAL Dirichlet mass apportioned by corpus frequency —
    battery-caught: a per-term pseudo-count near zero explodes the 1/alpha
    variance term and shrank a 40%-vs-0% planted term to z 0.53."""
    vocab = set(counts_a) | set(counts_b)
    total = sum(counts_a.values()) + sum(counts_b.values())
    z = {}
    for t in vocab:
        ya, yb = counts_a.get(t, 0), counts_b.get(t, 0)
        a0 = a0_mass * (ya + yb) / max(total, 1)
        la = np.log((ya + a0) / (n_a - ya + a0))
        lb = np.log((yb + a0) / (n_b - yb + a0))
        var = 1.0 / (ya + a0) + 1.0 / (n_a - ya + a0) \
            + 1.0 / (yb + a0) + 1.0 / (n_b - yb + a0)
        z[t] = (la - lb) / np.sqrt(var)
    return z


LINEAGE = {"gemma4": "gemma", "gemma4_26b": "gemma", "qwen35": "qwen",
           "molmo2": "molmo"}


def consensus_stouffer(z_by_family, weights, z_raw=1.64):
    """A8-1 as amended (battery-forced): weighted Stouffer-Z with
    LINEAGE-aware support and TIERED output. Same-lineage co-support counts
    ONCE (a gemma-pair hallucination is one lineage's error); T1 (quotable)
    requires >= 3 supporting lineages — the battery measured that a
    cross-lineage 2-family correlated hallucination is indistinguishable
    from a true 2-lineage term at ANY threshold (z* 11.4 cut planted recall
    to 0.33), so 2-lineage terms are STRUCTURALLY T2 (reported annex, never
    quotable alone). Returns {term: (Z, n_families, n_lineages, tier)}."""
    vocab = set()
    for z in z_by_family.values():
        vocab |= set(z)
    out = {}
    for t in vocab:
        zs, ws, fams = [], [], []
        for f, z in z_by_family.items():
            zi = z.get(t, 0.0)
            zs.append(zi)
            ws.append(weights[f])
            if zi >= z_raw:
                fams.append(f)
        Z = float(np.dot(ws, zs) / np.sqrt(np.dot(ws, ws)))
        lin = len({LINEAGE[f] for f in fams})
        tier = "T1" if lin >= 3 else ("T2" if lin == 2 else "dead")
        out[t] = (Z, len(fams), lin, tier)
    return out


# ---------------------------------------------------------------------------
# Battery (A4 + A8-4)
# ---------------------------------------------------------------------------
PLANTED = ["larch", "vineyard", "scree", "chalet", "pasture", "gorge",
           "moraine", "birch", "reservoir", "orchard", "heath", "quarry"]
RATIOS = [8, 6.5, 5, 4, 3.2, 2.6, 2.1, 1.8, 1.6, 1.45, 1.33, 1.25]
MULTIWORD = ["dry-stone wall", "half-timbered house", "cable car"]
MULTILINGUAL = {"de": ("Ein Fachwerk steht am Hang neben einem alten Weiler.",
                       "fachwerk"),
                "fr": ("Un bisse traverse la prairie vers le hameau ancien.",
                       "bisse"),
                "it": ("Un rustico sorge accanto al vigneto in collina.",
                       "rustico")}


def load_backgrounds(per_family=1200, seed=0):
    """REAL caption backgrounds per family (refusals/short texts skipped)."""
    rng = np.random.default_rng(seed)
    out = {}
    for fam in FAMILIES:
        path = os.path.join(CAPTION_DIR, f"arm-empty_{fam}.jsonl")
        texts = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") != "caption":
                    continue
                t = r.get("text", "")
                if len(t) < 60 or t.startswith("I cannot") or t.startswith(
                        "I'm sorry"):
                    continue
                texts.append(t)
                if len(texts) >= per_family * 3:
                    break
        idx = rng.permutation(len(texts))[:per_family]
        out[fam] = [texts[i] for i in idx]
        log(f"backgrounds[{fam}]: {len(out[fam])}")
    return out


def _inject(texts, term, rate, rng, negate=False):
    """Inject a planted mention into a fraction of captions (sentence
    appended in caption style)."""
    pos = [f"A {term} is visible.",
           f"There is a {term} here.",
           f"This also shows a {term}."]
    neg = [f"There is no {term} here.",
           f"This is without any {term}.",
           f"No {term} is visible."]
    pool = neg if negate else pos
    out = []
    for t in texts:
        if rng.random() < rate:
            out.append(t + " " + pool[int(rng.integers(len(pool)))])
        else:
            out.append(t)
    return out


def _family_counts(texts):
    c = Counter()
    for t in texts:
        c.update(extract_presence(t, lang="en"))
    return c, len(texts)


def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    rng = np.random.default_rng(20260825)
    bg = load_backgrounds()
    res = {"config": CONFIG}
    half = {f: (bg[f][:len(bg[f]) // 2], bg[f][len(bg[f]) // 2:])
            for f in FAMILIES}

    # ---- Arm 1: planted salience ladder, per REAL family ----------------
    z_fam, prec = {}, {}
    for f in FAMILIES:
        P, Q = half[f]
        Pi = list(P)
        for term, ratio in zip(PLANTED, RATIOS):
            base = 0.06
            Pi = _inject(Pi, term, min(0.9, base * ratio), rng)
            Q = _inject(Q, term, base, rng)
        ca, na = _family_counts(Pi)
        cb, nb = _family_counts(Q)
        z = fw_zscores(ca, na, cb, nb)
        z_fam[f] = z
        got = [z.get(t, 0.0) for t in PLANTED]
        from scipy.stats import spearmanr
        rho = float(spearmanr(got, RATIOS).statistic)
        detectable = PLANTED[:8]              # ratios >= 1.8 (the ladder
        # below is the measured detection floor, reported not gated)
        top = sorted(z, key=z.get, reverse=True)[:len(detectable)]
        p_at_k = len(set(top) & set(detectable)) / len(detectable)
        prec[f] = p_at_k
        floor_curve = {t: float(z.get(t, 0.0)) for t in PLANTED}
        res.setdefault("arm1", {})[f] = {"spearman": rho,
                                         "precision_at_k_detectable": p_at_k,
                                         "ladder_z": floor_curve}
        log(f"arm1[{f}]: spearman {rho:.3f} precision@8 {p_at_k:.2f}")
    res["weights"] = prec

    # ---- Arm 2: negation must not count ---------------------------------
    P, Q = half["gemma4"]
    Pn = _inject(list(P), "windmill", 0.5, rng, negate=True)
    ca, na = _family_counts(Pn)
    cb, nb = _family_counts(list(Q))
    zneg = fw_zscores(ca, na, cb, nb).get("windmill", 0.0)
    res["arm2"] = {"negated_term_z": float(zneg)}
    log(f"arm2: negated-only term z {zneg:.2f}")

    # ---- Arm 3: multiword units survive ---------------------------------
    P3 = list(half["qwen35"][0])
    for mw in MULTIWORD:
        P3 = _inject(P3, mw, 0.4, rng)
    c3, _ = _family_counts(P3)
    mw_found = {mw: any(mw == k for k in c3) for mw in MULTIWORD}
    res["arm3"] = {"units_survive": mw_found}
    log(f"arm3: {mw_found}")

    # ---- Arm 4: multilingual extraction (collapse deferred to A2) -------
    ml = {}
    for lang, (sent, term) in MULTILINGUAL.items():
        terms = extract_presence(sent, lang=lang)
        ml[lang] = term in terms
        # loanword inside English
        lo = extract_presence(f"The path passes an old {term} by the field.",
                              lang="en")
        ml[lang + "_loanword"] = term in lo
    res["arm4"] = ml
    log(f"arm4: {ml}")

    # ---- Arm 5: style confound (verbose vs terse, same content) ---------
    P5a = _inject([t.split(".")[0] + "." for t in half["molmo2"][0]],
                  "watchtower", 0.4, rng)                      # terse
    P5b = _inject([t + " The light is soft and the air seems calm and clear."
                   for t in half["gemma4"][0]], "watchtower", 0.4, rng)
    Q5a = [t.split(".")[0] + "." for t in half["molmo2"][1]]
    Q5b = [t + " The light is soft and the air seems calm and clear."
           for t in half["gemma4"][1]]
    za = fw_zscores(*_family_counts(P5a), *_family_counts(Q5a))
    zb = fw_zscores(*_family_counts(P5b), *_family_counts(Q5b))
    res["arm5"] = {"terse_z": float(za.get("watchtower", 0)),
                   "verbose_z": float(zb.get("watchtower", 0))}
    log(f"arm5: terse {res['arm5']['terse_z']:.2f} verbose "
        f"{res['arm5']['verbose_z']:.2f}")

    # ---- Arm 6 + 7: hallucination decoys at consensus -------------------
    # rebuild per-family z WITH decoys: solo (1 family), same-lineage pair,
    # cross-lineage pair
    decoys = {"obelisk": ["qwen35"],
              "lighthouse": ["gemma4", "gemma4_26b"],      # same lineage
              "windpump": ["gemma4", "qwen35"]}            # cross lineage
    z_fam2 = {}
    for f in FAMILIES:
        P, Q = half[f]
        Pi = list(P)
        for term, ratio in zip(PLANTED, RATIOS):
            Pi = _inject(Pi, term, min(0.9, 0.06 * ratio), rng)
        for d, fams in decoys.items():
            if f in fams:
                Pi = _inject(Pi, d, 0.5, rng)
        Qi = _inject(list(Q), "windmill", 0.0, rng)
        for term in PLANTED:
            Qi = _inject(Qi, term, 0.06, rng)
        ca, na = _family_counts(Pi)
        cb, nb = _family_counts(Qi)
        z_fam2[f] = fw_zscores(ca, na, cb, nb)
    cz = consensus_stouffer(z_fam2, prec)
    decoy_stats = {d: {"Z": cz.get(d, (0, 0, 0, "dead"))[0],
                       "families": cz.get(d, (0, 0, 0, "dead"))[1],
                       "lineages": cz.get(d, (0, 0, 0, "dead"))[2],
                       "tier": cz.get(d, (0, 0, 0, "dead"))[3]}
                   for d in decoys}
    detectable = PLANTED[:8]
    planted_t1 = [t for t in detectable
                  if cz.get(t, (0, 0, 0, "dead"))[3] == "T1"]
    recall = len(planted_t1) / len(detectable)
    ladder_tiers = {t: cz.get(t, (0, 0, 0, "dead"))[3] for t in PLANTED}
    # consensus-level precision@8 (the shipped quantity — per-family
    # rankings are noise-contaminated at low enrichment BY DESIGN; the
    # consensus is the remedy, so the consensus carries the gate)
    t1_sorted = sorted((t for t, v in cz.items() if v[3] == "T1"),
                       key=lambda t: cz[t][0], reverse=True)[:8]
    cons_prec = len(set(t1_sorted) & set(PLANTED)) / 8.0
    res["arm6_7"] = {"decoys": decoy_stats,
                     "planted_recall_T1": recall,
                     "ladder_tiers": ladder_tiers,
                     "consensus_precision_at_8": cons_prec}
    log(f"arm6/7: decoys {[(d, v['tier']) for d, v in decoy_stats.items()]} "
        f"T1 recall {recall:.2f} consensus precision@8 {cons_prec:.2f}")

    # ---- GLiNER2 reported delta (A8-2; non-gating) ----------------------
    try:
        from gliner2 import GLiNER2
        gl = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
        # MEASURED schema (user ruling 2026-08-26: no invented instrument
        # text anywhere): the schema fed to GLiNER2 is the top-12 document-
        # frequency terms of the REAL caption backgrounds, mechanically
        # selected — corpus language, not my words. The planted term is
        # excluded from the schema (leak guard); recovery is then GLiNER2's
        # honest performance under corpus-derived types.
        bg_counts = Counter()
        for t in half["gemma4"][0][:400]:
            bg_counts.update(extract_presence(t, lang="en"))
        schema = [t for t, _ in bg_counts.most_common(20)
                  if t != "vineyard"][:12]
        hits = 0
        sample = _inject(list(half["gemma4"][0][:40]), "vineyard", 1.0, rng)
        for t in sample[:40]:
            ents = gl.extract_entities(t[:400], schema)
            names = json.dumps(ents).lower()
            hits += int("vineyard" in names)
        res["gliner2_delta"] = {"planted_recovery": hits / 40.0,
                                "schema_measured_top12": schema,
                                "note": "reported, non-gating (A8-2); "
                                        "schema = corpus-measured terms"}
        log(f"gliner2 (measured schema): planted recovery {hits/40.0:.2f}")
    except Exception as e:  # graceful skip, recorded
        res["gliner2_delta"] = {"skipped": str(e)[:200]}
        log(f"gliner2 arm skipped: {e}")

    gates = {
        "arm1_ranking": all(v["spearman"] >= 0.8
                            for v in res["arm1"].values()),
        "arm1_consensus_precision": res["arm6_7"][
            "consensus_precision_at_8"] >= 0.8,
        "arm2_negation_dead": res["arm2"]["negated_term_z"] < 1.64,
        "arm3_units": all(mw_found.values()),
        "arm4_multilingual": all(res["arm4"].values()),
        "arm5_style_invariant": (min(res["arm5"]["terse_z"],
                                     res["arm5"]["verbose_z"]) > 3.0),
        "arm6_solo_decoy_dead": decoy_stats["obelisk"]["tier"] == "dead",
        "arm7_samelineage_decoy_dead": decoy_stats["lighthouse"]["tier"]
        == "dead",
        "arm7_crosslineage_decoy_not_T1": decoy_stats["windpump"]["tier"]
        != "T1",
        "arm7_planted_recall_T1": res["arm6_7"]["planted_recall_T1"] >= 0.8,
    }
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for g, v in gates.items():
        log(f"gate {g}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {res['verdict']}")
    with open(os.path.join(BATTERY_DIR, "battery_report.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    if res["verdict"] == "PASS":
        sha = hashlib.sha1(open(__file__, "rb").read()).hexdigest()
        with open(MARKER, "w") as f:
            json.dump({"verdict": "PASS", "module_sha1": sha,
                       "weights": prec,
                       "tiers": "T1 >= 3 lineages; T2 == 2 (annex); "
                                "lineage map " + json.dumps(LINEAGE)}, f)
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if res["verdict"] == "PASS" else 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    rec = json.load(open(MARKER))
    return rec.get("module_sha1") == hashlib.sha1(
        open(__file__, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "selftest"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        t = extract_presence("There is no bridge, but a dry-stone wall and "
                             "terraced vineyards without any fence.", "en")
        log(f"selftest terms: {sorted(t)}")
        ok = ("bridge" not in t and "fence" not in t
              and "dry-stone wall" in t and "vineyard" in t
              and "terraced" in t)
        log("selftest " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    return run_battery()


if __name__ == "__main__":
    raise SystemExit(main())
