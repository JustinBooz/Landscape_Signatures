import numpy as np, pandas as pd, pyarrow.parquet as pq, glob, resource, collections
R = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/"
# (1) channel-B shortlist: distinct region top-3 terms per frame, 3 shards of different sources
for f in sorted(glob.glob(R + "region_top3_terms/*.top3.npz"))[::700][:3]:
    z = np.load(f); print(f.split("/")[-1], {k: z[k].shape for k in z.files})
    k = [k for k in z.files if z[k].ndim >= 2][0]; a = z[k]
    if a.ndim == 2 and a.shape[1] == 3: a = a.reshape(-1, 64, 3)
    if a.ndim == 3:
        d = [len(np.unique(a[i])) for i in range(min(len(a), 5000))]
        print("   distinct top-3 terms per frame: median", np.median(d), "p10", np.percentile(d, 10), "p90", np.percentile(d, 90))
# (2) atom-directed: per source-3 frame, union of channel-B top-10 over the core atoms it hosts
core = set(pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/atoms_selected.parquet").atom)
top10 = {}
for b in pq.ParquetFile(R + "atom_terms_channel_b.parquet").iter_batches(batch_size=2048, columns=["atom", "ranked_terms"]):
    d = b.to_pydict()
    for a, rt in zip(d["atom"], d["ranked_terms"]):
        if a in core: top10[a] = rt[:10]
s = pd.read_parquet("/media/jubooz/DISK_1/v2_caption_stores/region_crops/sample.parquet", columns=["frame_row", "is_control", "atoms"])
s = s[~s.is_control]
print("atoms column example", s.atoms.iloc[0], type(s.atoms.iloc[0]))
fa = collections.defaultdict(set)
for fr, at in zip(s.frame_row.values, s.atoms.values):
    for a in (at if hasattr(at, "__len__") else [at]):
        if int(a) in core: fa[fr].add(int(a))
na = np.array([len(v) for v in fa.values()]); print("frames", len(fa), "core atoms per frame median", np.median(na), "mean %.2f" % na.mean(), "p90", np.percentile(na, 90))
nq = np.array([len(set(t for a in v for t in top10[a])) for v in fa.values()])
print("channel-B top-10 union per frame: median", np.median(nq), "mean %.1f" % nq.mean(), "p90", np.percentile(nq, 90), "max", nq.max())
print("sum over frames of (atoms x 30 queries) naive:", int((na * 30).sum()), " mean per frame %.1f" % (na * 30).mean())
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
