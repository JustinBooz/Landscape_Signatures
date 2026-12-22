# CONTROL CROPS ONLY (filter principle): A5 term prevalence per family over the random control crops of the square-crop
# store. No atom crop is read. Output: counts + top terms by control prevalence (candidates for a data-derived criterion).
import sys, json, re, time, resource, collections
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import pandas as pd, numpy as np
import legc_caption_concept as CC
import caption_archetypes as CA
S = "/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/region_crops/"
s = pd.read_parquet(S + "sample.parquet", columns=["crop_id", "is_control", "n_atoms"])
ctrl = set(s.crop_id[s.is_control & (s.n_atoms == 0)])          # pure controls (118 controls also serve an atom: excluded)
out = {"n_pure_controls": len(ctrl)}
for fam in ("gemma4", "molmo2"):
    last = {}
    with open(S + f"captions/arm-empty_{fam}.jsonl") as fh:
        for line in fh:
            if not line.startswith('{"type": "caption"'):
                continue
            i = line.find('"image_uid": "') + 14; uid = line[i:line.find('"', i)]
            if uid in ctrl:
                last[uid] = json.loads(line).get("text", "")
    n = len(last); t0 = time.time()
    garb = sum(CA._is_garbage(t) for t in last.values())
    md = sum(("**" in t) for t in last.values())
    by_lang = collections.defaultdict(list)
    for u, t in last.items():
        if len(t) >= 3:
            by_lang[CC.route_lang(t[:400])].append((u, t[:2000]))
    pres = collections.Counter(); nterms = []
    for lang, items in by_lang.items():
        nlp = CC._nlp(lang)
        for (u, _), doc in zip(items, nlp.pipe([t for _, t in items], batch_size=64, n_process=1)):
            ts = CC.terms_from_doc(doc); pres.update(ts); nterms.append(len(ts))
    top = [(t, round(c / n, 3)) for t, c in pres.most_common(60)]
    prev = np.array(list(pres.values())) / max(n, 1)
    out[fam] = {"n_control_captioned": n, "garbage_regex": garb, "markdown_bold": md, "langs": {k: len(v) for k, v in by_lang.items()},
                "terms_per_crop_mean": float(np.mean(nterms)) if nterms else None, "sum_prevalence": float(prev.sum()),
                "n_terms": len(pres), "n_terms_prev_ge": {str(q): int((prev >= q).sum()) for q in (0.05, 0.1, 0.2, 0.3, 0.5)},
                "top60": top, "secs": round(time.time() - t0)}
    print(fam, json.dumps({k: v for k, v in out[fam].items() if k != "top60"}), flush=True)
    print(fam, "top60", top, flush=True)
out["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
json.dump(out, open("/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad/ctrl_prevalence.json", "w"), indent=1)
print("maxrss", out["maxrss_mb"])
