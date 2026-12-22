import pandas as pd, numpy as np, pyarrow.parquet as pq, collections, resource, spacy
R = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/"
v = pd.read_parquet(R + "vocabulary.parquet")
core = pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/atoms_selected.parquet")
coreset = set(core.atom.tolist())
# channel-B rankings, core atoms only, top-10 terms (read in batches, keep only what's needed)
pf = pq.ParquetFile(R + "atom_terms_channel_b.parquet")
top1, top5, top10 = [], set(), set(); nrank = []
for b in pf.iter_batches(batch_size=2048, columns=["atom", "ranked_terms"]):
    d = b.to_pydict()
    for a, rt in zip(d["atom"], d["ranked_terms"]):
        if a in coreset:
            nrank.append(len(rt)); top1.append(rt[0]); top5.update(rt[:5]); top10.update(rt[:10])
print("core atoms", len(coreset), "ranked list len median", int(np.median(nrank)))
print("channel-B core top-1 distinct", len(set(top1)), " top-5 union", len(top5), " top-10 union", len(top10))
print("most common core top-1:", collections.Counter(top1).most_common(15))
poles = pd.read_parquet(R + "axis_pole_terms_channel_a.parquet")
sig = set(t for s in poles.sig_terms for t in s); print("pole sig terms distinct", len(sig), "poles with >=1:", int((poles.n_sig > 0).sum()))
print("pole terms sample", sorted(sig)[:60])
# POS of vocabulary: multiword are noun-headed by the extractor's construction; single words tagged in isolation (estimate)
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
single = v[~v.multiword].term.tolist()
pos = collections.Counter(); ex = collections.defaultdict(list)
for t, doc in zip(single, nlp.pipe(single, batch_size=512)):
    p = doc[0].pos_ if len(doc) == 1 else "MULTI_TOKEN"
    pos[p] += 1
    if len(ex[p]) < 12: ex[p].append(t)
print("vocab", len(v), "multiword", int(v.multiword.sum()), "single", len(single))
print("single-word POS in isolation (estimate):", pos.most_common())
for p in ("ADJ", "VERB", "NOUN", "PROPN", "ADV"):
    print(" ", p, ex[p])
for name, S in (("pole sig", sig), ("core top-1", set(top1)), ("core top-10", top10)):
    mw = sum(1 for t in S if " " in t or "-" in t)
    print(name, "multiword share %.2f" % (mw / max(len(S), 1)))
w = v.term.str.split().str.len(); print("words per term: median", w.median(), "max", w.max(), "share >= 4 words %.3f" % (w >= 4).mean())
print("junk-pattern terms (non-alpha start or 'the ')", int(v.term.str.match(r"^[^a-z]|^the ").sum()))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
