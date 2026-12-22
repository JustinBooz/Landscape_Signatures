# READ-ONLY (2026-09-21, statistic spec for s37c): presence-rate spectrum of crude caption terms over the CONTROL crops
# only (uniform random regions; no atom crop is read, so nothing here can be tuned on an atom-vs-control contrast).
# Crude extractor (unigrams, sklearn stop words, len > 2), NOT the certified A5 extractor. Writes the rate vector that
# parameterises s37c_stat_synthetic.py. RSS ~0.25 GB.
import json, re, sys, collections, os
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
STORE = "/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/region_crops"
FAM = sys.argv[1] if len(sys.argv) > 1 else "gemma4"
OUT = os.path.dirname(os.path.abspath(__file__))
S = pd.read_parquet(f"{STORE}/sample.parquet", columns=["image_uid", "is_control"])
ctrl = set(S.image_uid[S.is_control])
tok = re.compile(r"[a-z]+(?:-[a-z]+)*")
seen = {}
with open(f"{STORE}/captions/arm-empty_{FAM}.jsonl") as fh:
    for line in fh:
        if not line.startswith('{"type": "caption"'):
            continue
        k = line.find('"image_uid": "'); u = line[k + 14: line.find('"', k + 14)]
        if u not in ctrl or u in seen:
            continue
        seen[u] = {x for x in tok.findall(json.loads(line)["text"].lower()) if x not in STOP and len(x) > 2}
n = len(seen); cnt = collections.Counter(t for s in seen.values() for t in s)
terms, c = zip(*cnt.most_common())
np.save(os.path.join(OUT, f"s37c_stat_ctrl_rates_{FAM}.npy"), np.array(c) / n)
json.dump({"family": FAM, "n_control_captioned": n, "n_terms": len(terms), "top30": [(t, round(k / n, 4)) for t, k in cnt.most_common(30)]},
          open(os.path.join(OUT, f"s37c_stat_ctrl_rates_{FAM}.json"), "w"), indent=1)
print(n, len(terms), cnt.most_common(5))
