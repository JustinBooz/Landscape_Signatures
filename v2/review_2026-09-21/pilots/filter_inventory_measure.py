# Read-only measurement for the s37c filter inventory (2026-09-21).
# Streams the region-crop caption files (last record per uid, as legc_corpus_extract does), classifies every caption
# with the registered s30_refusal_readout rule (copied verbatim, no import side effects), counts caption-format
# artefacts on ALL crops, and runs the certified A5 extractor on the CONTROL crops only to list which high-frequency
# terms survive the A5 STOP / LENS lists. No atom crop is scored against anything. RSS target < 2 GB.
import json, os, re, sys, collections, resource
import pandas as pd

R = "/home/jubooz/landscape_signatures"
STORE = f"{R}/v2_data/caption_campaign/targeted/region_crops"
sys.path.insert(0, f"{R}/graph_pipeline")

REFUSAL_RE = re.compile(
    r"\b(i can'?t|i cannot|i'?m unable|unable to (see|view|describe|identify)"
    r"|i'?m sorry|cannot assist|can'?t assist|not able to (see|view)"
    r"|no image (is )?(provided|visible|attached))\b", re.I)


def degenerate(t):
    s = (t or "").strip()
    if len(s) < 10:
        return True
    toks = s.split()
    return len(toks) >= 8 and len(set(toks)) <= 3


def classify(text):
    if text is None or degenerate(text):
        return "degenerate"
    if "UNREADABLE" in text[:80]:
        return "unreadable"
    if REFUSAL_RE.search(text[:250]):
        return "refusal_prose" if len(text.split()) < 30 else "disclaimer"
    return "ok"


PATS = {
    "word_image": re.compile(r"\bimages?\b", re.I),
    "opens_the_image": re.compile(r"^\s*(the|this) (image|photo|picture|photograph)\b", re.I),
    "safety_reminder": re.compile(r"safety (reminder|note|disclaimer)|important (safety|note)", re.I),
    "cannot_determine": re.compile(r"(impossible|difficult|hard|not possible) to (say|determine|tell|know)|cannot (determine|tell|confirm)", re.I),
    "question_echo": re.compile(r"\b(the answer is|to answer|your question|based on the image alone)\b", re.I),
    "markdown_bold": re.compile(r"\*\*"),
}

S = pd.read_parquet(f"{STORE}/sample.parquet", columns=["crop_id", "is_control"])
ctrl = set(S.crop_id[S.is_control])
out = {"n_sample": len(S), "n_control_in_sample": len(ctrl), "families": {}}
ctrl_texts = {}
for fam in ("gemma4", "molmo2"):
    last = {}
    n_lines = n_retry = 0
    with open(f"{STORE}/captions/arm-empty_{fam}.jsonl") as f:
        for line in f:
            if not line.startswith('{"type": "caption"'):
                continue
            r = json.loads(line)
            n_lines += 1
            if r.get("refusal_retry"):
                n_retry += 1
            last[r["image_uid"]] = r.get("text", "")
    cls = collections.Counter(classify(t) for t in last.values())
    cls_c = collections.Counter(classify(t) for u, t in last.items() if u in ctrl)
    pat = {k: sum(1 for t in last.values() if p.search(t or "")) for k, p in PATS.items()}
    pat_c = {k: sum(1 for u, t in last.items() if u in ctrl and p.search(t or "")) for k, p in PATS.items()}
    nc = sum(1 for u in last if u in ctrl)
    short = sum(1 for t in last.values() if len(t or "") < 3)
    out["families"][fam] = {"caption_lines": n_lines, "refusal_retry_records": n_retry, "uids": len(last),
                            "uids_control": nc, "len_lt3_dropped_by_extractor": short,
                            "classify_all": dict(cls), "classify_control": dict(cls_c),
                            "pattern_all": pat, "pattern_control": pat_c}
    ctrl_texts[fam] = {u: t for u, t in last.items() if u in ctrl}
    # three verbatim examples of each non-ok class (control crops only, for the reader)
    ex = collections.defaultdict(list)
    for u, t in sorted(ctrl_texts[fam].items()):
        c = classify(t)
        if c != "ok" and len(ex[c]) < 3:
            ex[c].append((u, (t or "")[:300]))
    out["families"][fam]["examples_control"] = ex
    del last
    print(fam, json.dumps({k: v for k, v in out["families"][fam].items() if k != "examples_control"}), flush=True)

# A5 extraction on control crops only
import legc_caption_concept as CC
for fam in ("gemma4", "molmo2"):
    items = sorted(ctrl_texts[fam].items())
    docfreq = collections.Counter(); n = 0
    by_cls = collections.defaultdict(collections.Counter)
    by_lang = collections.Counter()
    for u, t in items:
        if len(t or "") < 3:
            continue
        lang = CC.route_lang(t[:400]); by_lang[lang] += 1
        terms = CC.terms_from_doc(CC._nlp(lang)(t[:2000]))
        docfreq.update(terms); n += 1
        c = classify(t)
        if c != "ok":
            by_cls[c].update(terms)
    top = [(t, c, round(c / n, 4)) for t, c in docfreq.most_common(60)]
    out["families"][fam]["a5_control"] = {
        "n_captions": n, "langs": dict(by_lang), "n_distinct_terms": len(docfreq),
        "top60_docfreq": top,
        "image_term_df": docfreq.get("image", 0) / max(n, 1),
        "terms_ge_50pct": [t for t, c in docfreq.items() if c / n >= 0.5],
        "terms_ge_30pct": sorted([t for t, c in docfreq.items() if c / n >= 0.3]),
        "top_terms_in_nonok_captions": {k: v.most_common(25) for k, v in by_cls.items()},
    }
    print(fam, "A5 control:", n, "top:", top[:30], flush=True)

out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
json.dump(out, open(os.path.join(os.path.dirname(__file__), "filter_inventory_measure.json"), "w"), indent=1, default=list)
print("max RSS MB", out["max_rss_mb"])
