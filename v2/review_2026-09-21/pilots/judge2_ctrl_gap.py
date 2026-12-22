import json, os, pandas as pd, resource
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
S = pd.read_parquet(os.path.join(STORE, "sample.parquet"), columns=["crop_id", "is_control"])
ctrl = set(S.crop_id[S.is_control]); print("controls in sample", len(ctrl), "total", len(S))
for fam in ("molmo2", "gemma4"):
    p = os.path.join(STORE, "captions", f"arm-empty_{fam}.jsonl")
    seen = set(); n = 0; refus = 0; nc = 0
    with open(p) as fh:
        for line in fh:
            if not line.startswith('{"type": "caption"'):
                continue
            d = json.loads(line); u = d["image_uid"]
            if u in seen: continue
            seen.add(u); n += 1
            if u in ctrl: nc += 1
    print(fam, "captions", n, "control captions", nc, "mtime", os.path.getmtime(p))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
