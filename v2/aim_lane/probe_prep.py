"""AIM lane — build the two frozen-quality probe sets.

Probe 1 (CIFAR-10): external object-semantic sanity floor. Matches the o4 control precedent.
Probe 2 (STL landscape type): domain-relevant. Labels are the official Swiss
  Landschaftstypologie (point_stl_typology_name), which is LOCATION-derived -> a naive
  random split would let bank/query share a place and measure place recognition, not
  landscape semantics (cf. the F11 leakage finding). We therefore use a SPATIALLY BLOCKED
  bank/query split with a buffer: 5 km blocks, checkerboard-assigned, and blocks touching
  the parity boundary dropped.

Both probes are scored identically for AIM and DINOv3-7B on the IDENTICAL slice.
CPU-only; no GPU here.
"""
import io, os, random
import numpy as np
import pandas as pd
from PIL import Image

ROOT = "/home/jubooz/landscape_signatures"
LANE = os.path.join(ROOT, "v2/aim_lane")
IMGDIR = os.path.join(ROOT, "graph_pipeline/outputs/archetype_images")
CIFDIR = os.path.join(LANE, "cifar_images")
os.makedirs(CIFDIR, exist_ok=True)
rng = random.Random(0)
np.random.seed(0)

# ---------------- Probe 1: CIFAR-10 ----------------
# Source: HF uoft-cs/cifar10 test split (the same dataset the o4 crop-audit control used).
# The 24 MB parquet + the extracted PNGs are deleted after embedding; re-fetch on demand.
N_CIF = 4000  # 400/class -> bank/query split 50/50
CIF_PQ = os.path.join(LANE, "cifar_test.parquet")
if not os.path.exists(CIF_PQ):
    import urllib.request
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/"
        "refs%2Fconvert%2Fparquet/plain_text/test/0000.parquet", CIF_PQ)  # 23,940,850 bytes
cdf = pd.read_parquet(CIF_PQ)
names = {0: "airplane", 1: "automobile", 2: "bird", 3: "cat", 4: "deer",
         5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck"}
rows = []
for lab, nm in names.items():
    sub = cdf[cdf["label"] == lab].head(N_CIF // 10)
    for j, (_, r) in enumerate(sub.iterrows()):
        p = os.path.join(CIFDIR, f"{nm}_{j:04d}.png")
        if not os.path.exists(p):
            Image.open(io.BytesIO(r["img"]["bytes"])).convert("RGB").save(p)
        rows.append((p, lab, nm))
cif = pd.DataFrame(rows, columns=["path", "label_id", "label"])
# deterministic 50/50 bank/query, stratified
cif["split"] = "bank"
for lab in names:
    idx = cif.index[cif["label_id"] == lab].tolist()
    rng.shuffle(idx)
    cif.loc[idx[: len(idx) // 2], "split"] = "query"
cif.to_parquet(os.path.join(LANE, "probe_cifar.parquet"))
print("CIFAR probe:", len(cif), cif["split"].value_counts().to_dict())

# ---------------- Probe 2: STL landscape type on real Swiss crops ----------------
have = {int(f[:-4]) for f in os.listdir(IMGDIR)
        if f.endswith(".jpg") and not f.endswith("_pair.jpg") and f[:-4].isdigit()}
print("archetype cache single frames on disk:", len(have))

m = pd.read_parquet(os.path.join(ROOT, "graph_pipeline/outputs/landscape_embedding_analysis_master.parquet"),
                    columns=["global_index", "point_stl_typology_name"])
man = pd.read_parquet(os.path.join(ROOT, "graph_pipeline/outputs/manifest.parquet"),
                      columns=["global_index", "lv95_easting", "lv95_northing"])
d = m.merge(man, on="global_index", how="inner")
d = d[d["global_index"].isin(have)]
d = d[d["point_stl_typology_name"].notna()]
# "Unknown" is a no-data bucket, not a landscape type -> not a probe class
d = d[d["point_stl_typology_name"] != "Unknown"]
print("archetype frames with STL label:", len(d))

# keep classes with enough support
vc = d["point_stl_typology_name"].value_counts()
keep = vc[vc >= 300].index.tolist()
d = d[d["point_stl_typology_name"].isin(keep)]
print(f"classes kept (>=300 frames): {len(keep)}")

# spatially blocked split with buffer: 5 km blocks, checkerboard
BLK = 5000.0
bx = np.floor(d["lv95_easting"].to_numpy() / BLK).astype(int)
by = np.floor(d["lv95_northing"].to_numpy() / BLK).astype(int)
parity = (bx + by) % 2
# buffer: drop frames within 500 m of a block edge (they are near the other parity)
ex = d["lv95_easting"].to_numpy() % BLK
ey = d["lv95_northing"].to_numpy() % BLK
BUF = 500.0
inner = (ex > BUF) & (ex < BLK - BUF) & (ey > BUF) & (ey < BLK - BUF)
d = d.assign(split=np.where(parity == 0, "bank", "query"), _inner=inner)
d = d[d["_inner"]].drop(columns="_inner")
print("after buffer:", len(d), d["split"].value_counts().to_dict())

# cap per class per split for balance + cost
CAP = 100
parts = []
for (lab, sp), g in d.groupby(["point_stl_typology_name", "split"]):
    parts.append(g.sample(n=min(CAP, len(g)), random_state=0))
d = pd.concat(parts, ignore_index=True)
# require classes present in BOTH splits
ok = d.groupby("point_stl_typology_name")["split"].nunique()
d = d[d["point_stl_typology_name"].isin(ok[ok == 2].index)]
d["path"] = d["global_index"].map(lambda g: os.path.join(IMGDIR, f"{g}.jpg"))
d = d.rename(columns={"point_stl_typology_name": "label"})
d.to_parquet(os.path.join(LANE, "probe_stl.parquet"))
print("STL probe:", len(d), d["split"].value_counts().to_dict())
print(d.groupby(["label", "split"]).size().unstack(fill_value=0))
