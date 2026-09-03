"""
pole_terms.py — collapse the VLM captions into pole-defining CONCEPTS (2026-07-03).
====================================================================================
The captions are verbose instrument readings; this is the deterministic
distillation layer on top of the caches (never a change to captioning):

1. CONTRASTIVE TERM SALIENCE — per part x per model, score every content
   unigram/bigram by "Fightin' Words" log-odds with an informative Dirichlet
   prior (Monroe et al. 2008): axis/ICA poles contrast against their OPPOSITE
   pole (the CONTRAST_PROMPT logic at word level); communities/AA/modes
   contrast against the rest of the corpus. Raw frequency would return
   road/sky/trees everywhere; the contrast returns what DISTINGUISHES the part.
2. CROSS-MODEL CONSENSUS — a term is pole-DEFINING only if it clears the
   salience threshold in BOTH VLMs (consensus z = min of the two); terms only
   one model over-produces are reported separately as model-specific
   (the two-independent-labs principle at vocabulary level).
3. CONCEPT COLLAPSE — surviving terms are embedded (MiniLM via transformers if
   available, else a stem-merge fallback) and agglomeratively clustered
   (cosine) so forest/woodland/wooded become ONE weighted concept.

LENS GUARD: distortion vocabulary (fisheye/warped/panorama/stitching/...) is
blocked from ever becoming a concept, and each part gets a `lens_suspect`
flag when its captions mention that vocabulary at an elevated rate — the
caption-layer symptom of projection/lens artifacts driving content.

Outputs -> outputs/vlm_characterization/pole_terms.json + pole_terms_preview.md
CPU-only; safe to run on PARTIAL caption caches (parts below --min-captions in
either model are skipped and listed). Re-run any time; deterministic.

  python pole_terms.py run [--kinds ...] [--parts axis08+,axis15+]
                           [--min-captions 15] [--z 2.5] [--top 12]
  python pole_terms.py selftest
"""
from __future__ import annotations

import os
import re
import sys
import json
import argparse
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B21/B23): caches + output live in the
# anchor dir, so v2 distils v2 captions only. A v2 pole_terms.json must NEVER
# inherit v1 `causal` fields — causal verdicts are merged in ONLY after the v2
# ws3d battery runs (merge_ws3d_causal.py); this script always writes fresh,
# causal-free json, and stamps the generation.
interp_common.require_anchor_variant("pole_terms")
OUT7 = interp_common.anchor_dir()
if interp_common.is_v2():
    interp_common.assert_v2_write_dir(OUT7, "pole_terms")
CHARDIR = os.path.join(OUT7, "vlm_characterization")
SAMPLES = os.path.join(OUT7, "archetype_samples.parquet")
OUT_JSON = os.path.join(CHARDIR, "pole_terms.json")
OUT_MD = os.path.join(CHARDIR, "pole_terms_preview.md")
MODELS = ("gemma4-e4b", "qwen3.5")

A0 = 1000.0            # Dirichlet prior mass (scaled global frequencies)
Z_KEEP = 2.5           # per-model salience threshold for consensus terms
Z_SPECIFIC = 4.0       # "model-specific" = >= this in one model, < 1 in the other
MIN_CAPTION_FRAC = 0.05
MIN_CAPTION_ABS = 3
TOP_TERMS = 25         # candidates entering concept collapse
CLUSTER_DIST = 0.25    # cosine distance threshold for synonym collapse
LENS_RATE = 0.10       # caption fraction mentioning lens vocab => lens_suspect

# meta/protocol vocabulary — never content. NOTE: the prompt's content
# categories (vegetation, water, sky, ...) are NOT stoplisted — the contrastive
# scoring neutralizes their shared base rate, and they are legitimate concepts
# where genuinely differential (a lakeshore pole SHOULD get "water").
STOP = set("""
a an the and or but of in on at to from with without into onto over under
through across along beside near far this that these those it its is are was
were be been being have has had do does did will would can could may might
shall should must not no nor only very more most much many few some any all
both each either neither one two three several various than then as if while
when where which who whom whose what why how there here also too just even
still yet again ever never often sometimes usually likely possibly perhaps
about above below between behind before after during within against toward
towards up down out off left right center centre middle side sides edge edges
top bottom front back image images photo photos photograph picture scene
scenes view views visible visibly seen shows showing shown depicts depicting
depicted appears appearing appear suggest suggests suggesting indicating
indicates overall likely unclear identify identifiable present presence
foreground background midground distance distant close nearby immediate
frame framing composition condition character general typical note notable
notably feature features featuring described description due clearly creating
created entirely itself forming formed relatively extending extends running
runs located situated consisting containing giving making made appears
landscape
""".split())

# lens/projection vocabulary — blocked from concepts + drives lens_suspect
LENS_VOCAB = {"fisheye", "fish-eye", "warp", "warped", "warping", "distortion",
              "distorted", "distort", "panorama", "panoramic", "stitch",
              "stitched", "stitching", "equirectangular", "wide-angle",
              "wideangle", "lens", "barrel", "curvature-of-the-image",
              "spherical", "projection", "artifact", "artifacts", "glitch",
              "glitched", "pixelated", "pixelation", "corrupted", "corruption"}

_word_re = re.compile(r"[a-zA-Z][a-zA-Z\-]{2,}")


def log(m):
    print(f"[terms] {m}", flush=True)


def normalize(w):
    """Tiny rule normalizer (no spaCy dependency): fold plurals/inflections."""
    w = w.lower().strip("-")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def caption_terms(text):
    """(unigrams, bigrams) sets for one caption: normalized content words,
    bigrams only over originally-adjacent kept words; lens vocab excluded from
    terms but returned separately for the suspect-rate."""
    toks = [normalize(w) for w in _word_re.findall(text or "")]
    lens_hit = any(t in LENS_VOCAB for t in toks)
    uni, bi = set(), set()
    prev_kept = None
    for t in toks:
        if t in STOP or t in LENS_VOCAB or len(t) < 3:
            prev_kept = None
            continue
        uni.add(t)
        if prev_kept is not None:
            bi.add(f"{prev_kept} {t}")
        prev_kept = t
    return uni | bi, lens_hit


def load_captions():
    """{model: {gid: caption}} good captions only (caption_status)."""
    import caption_archetypes as C
    out = {}
    for m in MODELS:
        p = os.path.join(CHARDIR, f"image_captions_{m}.json")
        if not os.path.exists(p):
            out[m] = {}
            continue
        d = json.load(open(p))
        out[m] = {g: (v.get("caption") if isinstance(v, dict) else v)
                  for g, v in d.items() if C._is_good_caption(v)}
        log(f"{m}: {len(out[m]):,} good captions loaded")
    return out


def part_membership():
    import pandas as pd
    df = pd.read_parquet(SAMPLES,
                         columns=["archetype_id", "kind", "global_index"]
                         + (["caption_set"] if "caption_set" in
                            pd.read_parquet(SAMPLES).columns else []))
    if "caption_set" in df.columns:
        df = df[df.caption_set]
    parts = {aid: (g.kind.iloc[0],
                   [str(int(x)) for x in g.global_index.drop_duplicates()])
             for aid, g in df.groupby("archetype_id")}
    return parts


def opposite(aid):
    if aid.endswith("+"):
        return aid[:-1] + "-"
    if aid.endswith("-"):
        return aid[:-1] + "+"
    return None


def fw_z(y_a, n_a, y_b, n_b, prior_p, a0=A0):
    """Fightin'-Words z: log-odds delta of term presence in corpus A vs B with
    Dirichlet prior a_w = a0*prior_p. Vectorized over terms."""
    a_w = a0 * prior_p
    la = np.log((y_a + a_w) / (n_a + a0 - y_a - a_w))
    lb = np.log((y_b + a_w) / (n_b + a0 - y_b - a_w))
    var = 1.0 / (y_a + a_w) + 1.0 / (y_b + a_w)
    return (la - lb) / np.sqrt(var)


# ------------------------- concept collapse -------------------------------- #
_EMB = {"tried": False, "fn": None}


def _embedder():
    """MiniLM mean-pooled embeddings via transformers (CPU) if available;
    None => stem-merge fallback."""
    if _EMB["tried"]:
        return _EMB["fn"]
    _EMB["tried"] = True
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        mod = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()

        def emb(terms):
            with torch.no_grad():
                b = tok(terms, padding=True, truncation=True, return_tensors="pt")
                h = mod(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                v = torch.nn.functional.normalize(v, dim=1)
            return v.numpy()
        emb(["smoke test"])
        _EMB["fn"] = emb
        log("concept collapse: MiniLM embeddings active")
    except Exception as e:
        log(f"concept collapse: embeddings unavailable ({type(e).__name__}) — "
            f"stem-merge fallback")
        _EMB["fn"] = None
    return _EMB["fn"]


def collapse_concepts(terms_scored):
    """[(term, min_z, z_a, z_b)] -> concepts [{label, terms, weight, z_*}]."""
    if not terms_scored:
        return []
    emb = _embedder()
    terms = [t for t, *_ in terms_scored]
    if emb is not None and len(terms) > 1:
        from sklearn.cluster import AgglomerativeClustering
        V = emb(terms)
        cl = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                     linkage="average",
                                     distance_threshold=CLUSTER_DIST)
        labels = cl.fit_predict(V)
    else:
        # stem-merge fallback: identical first-5-char stems merge
        stems = {}
        labels = np.empty(len(terms), int)
        for i, t in enumerate(terms):
            k = t.split()[0][:5]
            labels[i] = stems.setdefault(k, len(stems))
    out = {}
    for (t, mz, za, zb), lab in zip(terms_scored, labels):
        c = out.setdefault(int(lab), {"terms": [], "weight": 0.0,
                                      "label": None, "_best": -1e9})
        c["terms"].append(t)
        c["weight"] += float(mz)
        if mz > c["_best"]:
            c["_best"] = mz
            c["label"] = t
            c["z_gemma"], c["z_qwen"] = round(float(za), 2), round(float(zb), 2)
    concepts = sorted(out.values(), key=lambda c: -c["weight"])
    for c in concepts:
        c.pop("_best", None)
        c["weight"] = round(c["weight"], 2)
    return concepts


# ------------------------------- run --------------------------------------- #
def run(args):
    caps = load_captions()
    parts = part_membership()
    if args.kinds:
        want_kinds = set(args.kinds.split(","))
        parts = {a: v for a, v in parts.items() if v[0] in want_kinds}
    if args.parts:
        want = set(args.parts.split(","))
        parts = {a: v for a, v in parts.items() if a in want}

    # per part x model: term presence counts over that part's good captions
    log(f"tokenizing {len(parts)} parts x {len(MODELS)} models ...")
    counts = {m: {} for m in MODELS}      # m -> aid -> {term: n_captions_with}
    ncap = {m: {} for m in MODELS}        # m -> aid -> n captions
    lens_rate = {m: {} for m in MODELS}
    global_counts = {m: {} for m in MODELS}
    global_n = {m: 0 for m in MODELS}
    for m in MODELS:
        cm = caps[m]
        for aid, (kind, gids) in parts.items():
            tc, n, lens_n = {}, 0, 0
            for g in gids:
                txt = cm.get(g)
                if not txt:
                    continue
                terms, lens_hit = caption_terms(txt)
                n += 1
                lens_n += lens_hit
                for t in terms:
                    tc[t] = tc.get(t, 0) + 1
            counts[m][aid] = tc
            ncap[m][aid] = n
            lens_rate[m][aid] = (lens_n / n) if n else 0.0
            for t, c in tc.items():
                global_counts[m][t] = global_counts[m].get(t, 0) + c
            global_n[m] += n

    results, skipped = {}, []
    for aid, (kind, gids) in sorted(parts.items()):
        ns = {m: ncap[m][aid] for m in MODELS}
        if any(ns[m] < args.min_captions for m in MODELS):
            skipped.append((aid, ns))
            continue
        opp = opposite(aid) if kind in ("axis_pole", "ica_pole") else None
        zs = {}
        for m in MODELS:
            part_c = counts[m][aid]
            if opp and opp in counts[m] and ncap[m][opp] >= args.min_captions:
                bg_c, bg_n = counts[m][opp], ncap[m][opp]
            else:
                bg_c = {t: global_counts[m].get(t, 0) - part_c.get(t, 0)
                        for t in part_c}
                bg_n = global_n[m] - ns[m]
            vocab = [t for t, c in part_c.items()
                     if c >= max(MIN_CAPTION_ABS,
                                 int(MIN_CAPTION_FRAC * ns[m]))]
            if not vocab:
                zs[m] = {}
                continue
            y_a = np.array([part_c[t] for t in vocab], float)
            y_b = np.array([bg_c.get(t, 0) for t in vocab], float)
            gp = np.array([global_counts[m].get(t, 1) for t in vocab], float)
            prior = gp / gp.sum()
            z = fw_z(y_a, ns[m], y_b, bg_n, prior)
            zs[m] = dict(zip(vocab, z))
        common = set(zs[MODELS[0]]) & set(zs[MODELS[1]])
        scored = sorted(
            ((t, min(zs[MODELS[0]][t], zs[MODELS[1]][t]),
              zs[MODELS[0]][t], zs[MODELS[1]][t])
             for t in common
             if min(zs[MODELS[0]][t], zs[MODELS[1]][t]) >= args.z),
            key=lambda x: -x[1])[:TOP_TERMS]
        # drop bigram/unigram redundancy: a unigram fully contained in a
        # higher-ranked bigram (or vice versa) is folded by the collapse anyway
        concepts = collapse_concepts(scored)[:args.top]
        specific = {}
        for m, mo in ((MODELS[0], MODELS[1]), (MODELS[1], MODELS[0])):
            sp = sorted(((t, z) for t, z in zs[m].items()
                         if z >= Z_SPECIFIC and zs[mo].get(t, 0) < 1.0),
                        key=lambda x: -x[1])[:6]
            specific[m] = [{"term": t, "z": round(float(z), 2)} for t, z in sp]
        lr = {m: round(lens_rate[m][aid], 3) for m in MODELS}
        results[aid] = {
            "kind": kind,
            "n_captions": ns,
            "background": ("opposite_pole" if opp else "corpus_rest"),
            "concepts": concepts,
            "model_specific": specific,
            "lens_mention_rate": lr,
            "lens_suspect": bool(max(lr.values()) > LENS_RATE),
        }

    os.makedirs(CHARDIR, exist_ok=True)
    # invariant: parts are written WITHOUT `causal` fields — causal verdicts
    # come only from THIS generation's ws3d battery (merged afterwards);
    # v1 verdicts must never be inherited by a v2 pole_terms.json.
    assert not any("causal" in r for r in results.values()), \
        "pole_terms must never emit causal fields itself"
    json.dump({"models": list(MODELS), "z_keep": args.z,
               "generation": interp_common.generation(),
               "anchor_variant": interp_common.anchor_variant(),
               "n_parts": len(results),
               "skipped_low_captions": [
                   {"part": a, "n": n} for a, n in skipped],
               "parts": results}, open(OUT_JSON, "w"), indent=1)
    n_lens = sum(1 for r in results.values() if r["lens_suspect"])
    log(f"wrote {OUT_JSON}: {len(results)} parts "
        f"({len(skipped)} skipped low-captions, {n_lens} lens-suspect)")

    md = ["# Pole-defining concepts (cross-model consensus)", "",
          f"parts: {len(results)} · skipped (captions<{args.min_captions} in "
          f"either model): {len(skipped)} · lens-suspect: {n_lens}", ""]
    for kind in ("axis_pole", "ica_pole", "aa_archetype", "community", "mode"):
        sub = {a: r for a, r in results.items() if r["kind"] == kind}
        if not sub:
            continue
        md += [f"## {kind} ({len(sub)})", ""]
        for aid, r in sorted(sub.items()):
            cs = " · ".join(f"**{c['label']}** ({c['weight']})"
                            for c in r["concepts"][:8]) or "_none passed_"
            flag = "  ⚠lens" if r["lens_suspect"] else ""
            md += [f"- `{aid}`{flag} ({min(r['n_captions'].values())} caps): {cs}"]
        md += [""]
    open(OUT_MD, "w").write("\n".join(md))
    log(f"wrote {OUT_MD}")


# ----------------------------- selftest ------------------------------------ #
def selftest():
    rng = np.random.default_rng(0)
    filler = ["a quiet rural road runs through the area",
              "the sky is partly cloudy above the scene",
              "vegetation lines both sides of the route",
              "the terrain is gently rolling farmland"]
    A_sig = ["larch trees cover the steep scree slope",
             "a larch forest climbs the rocky scree"]
    A_sig2 = ["larches stand over the scree slopes",     # inflected variants
              "the slope of loose scree is dotted with larch"]
    B_sig = ["vineyard terraces step down to the lakeshore",
             "terraced vineyards meet the lake shore"]

    def mk(sig, n, lens_frac=0.0):
        caps = {}
        for i in range(n):
            parts = [rng.choice(filler), rng.choice(sig)]
            if rng.random() < lens_frac:
                parts.append("the image shows fisheye distortion at the edges")
            caps[str(i)] = {"caption": " ".join(parts) + ".", "detail": {}}
        return caps

    tmp = {"gemma4-e4b": {}, "qwen3.5": {}}
    # pole X+ (signal A, 30% lens mentions in gemma), pole X- (signal B)
    gidsA = [str(i) for i in range(40)]
    gidsB = [str(i) for i in range(100, 140)]
    for m, sig in (("gemma4-e4b", A_sig), ("qwen3.5", A_sig2)):
        capsA = mk(sig, 40, lens_frac=0.3 if m == "gemma4-e4b" else 0.0)
        capsB = mk(B_sig, 40)
        tmp[m] = {**{g: capsA[str(i)] for i, g in enumerate(gidsA)},
                  **{g: capsB[str(i)] for i, g in enumerate(gidsB)}}

    # monkeypatch the loaders AND the output paths: the selftest must NEVER
    # touch the real pole_terms.json (2026-07-16 incident: it overwrote the
    # registered v1 artifact, which had to be regenerated from the caches +
    # the ws3d causal re-merge — write to a scratch dir instead).
    import tempfile
    global load_captions, part_membership, OUT_JSON, OUT_MD
    _lc, _pm, _oj, _om = load_captions, part_membership, OUT_JSON, OUT_MD
    tdir = tempfile.mkdtemp(prefix="pole_terms_selftest_")
    try:
        globals()["OUT_JSON"] = os.path.join(tdir, "pole_terms.json")
        globals()["OUT_MD"] = os.path.join(tdir, "pole_terms_preview.md")
        globals()["load_captions"] = lambda: {
            m: {g: v["caption"] for g, v in d.items()} for m, d in tmp.items()}
        globals()["part_membership"] = lambda: {
            "test01+": ("axis_pole", gidsA), "test01-": ("axis_pole", gidsB)}
        ns = argparse.Namespace(kinds=None, parts=None, min_captions=10,
                                z=2.5, top=12)
        run(ns)
        r = json.load(open(OUT_JSON))["parts"]
        plus = r["test01+"]
        labels = [c["label"] for c in plus["concepts"]]
        terms_all = {t for c in plus["concepts"] for t in c["terms"]}
        assert any("larch" in t for t in terms_all), f"larch missing: {labels}"
        assert any("scree" in t for t in terms_all), f"scree missing: {labels}"
        minus_terms = {t for c in r["test01-"]["concepts"] for t in c["terms"]}
        assert not any("larch" in t for t in minus_terms), "leak into -pole"
        assert any("vineyard" in t or "lakeshore" in t or "lake" in t
                   for t in minus_terms), f"-pole signal missing: {minus_terms}"
        assert not any(t in LENS_VOCAB for t in terms_all | minus_terms), \
            "lens vocab leaked into concepts"
        assert plus["lens_suspect"], "lens_suspect not flagged at 30% rate"
        assert not r["test01-"]["lens_suspect"], "false lens_suspect"
        log("selftest PASS: planted concepts recovered per pole, inflections "
            "merged, lens vocab blocked + suspect flagged")
    finally:
        globals()["load_captions"], globals()["part_membership"] = _lc, _pm
        globals()["OUT_JSON"], globals()["OUT_MD"] = _oj, _om
        import shutil
        shutil.rmtree(tdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--kinds", default=None)
    r.add_argument("--parts", default=None)
    r.add_argument("--min-captions", type=int, default=15)
    r.add_argument("--z", type=float, default=Z_KEEP)
    r.add_argument("--top", type=int, default=12)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    else:
        run(argparse.Namespace(kinds=a.kinds, parts=a.parts,
                               min_captions=a.min_captions, z=a.z, top=a.top))


if __name__ == "__main__":
    main()
