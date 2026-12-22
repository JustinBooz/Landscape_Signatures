import json, glob, re, pandas as pd
v = pd.read_parquet("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet")
V = set(v.term); nf = dict(zip(v.term, v.n_frames))
core_b = None
for name, pat in (("mapillary_vistas", "/media/jubooz/EXTERNAL_4/hf_cache_main/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/*/config.json"),
                  ("ade20k", "/home/jubooz/.cache/huggingface/hub/models--nvidia--segformer-b4-finetuned-ade-512-512/snapshots/*/config.json")):
    fs = glob.glob(pat)
    if not fs: print(name, "no config"); continue
    c = json.load(open(fs[0])); labs = list(c["id2label"].values())
    exact, alias, none = [], [], []
    for L in labs:
        parts = [p.strip().lower() for p in re.split(r"[;,/]| - |--", L) if p.strip()]
        parts = [re.sub(r"\s*\(.*\)", "", p).replace("-", " ").strip() for p in parts]
        hits = [p for p in parts if p in V]
        if parts and parts[0] in V: exact.append((L, parts[0], nf[parts[0]]))
        elif hits: alias.append((L, hits[0], nf[hits[0]]))
        else: none.append(L)
    print(f"== {name}: {len(labs)} classes; first alias verbatim in vocab {len(exact)}, another alias {len(alias)}, absent {len(none)}")
    print("  absent:", none)
    print("  exact sample:", exact[:25])
