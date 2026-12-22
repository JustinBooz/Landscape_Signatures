# Feasibility of an IN-POOL random-dictionary arm: per random-dictionary atom, how many already-captioned store regions
# (and how many distinct capture sequences among them) carry a non-zero code. Streams fit_codes.npz (CSR) indices only.
import zipfile, numpy as np, pandas as pd, resource, time, json
t0 = time.time()
R = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_random/fit_codes.npz"
S = pd.read_parquet("/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/region_crops/sample.parquet",
                    columns=["region_row", "is_control", "seq_key"])
rows = np.sort(S.region_row.to_numpy().astype(np.int64))
z = zipfile.ZipFile(R)
def load_small(name):
    with z.open(name) as f:
        return np.lib.format.read_array(f)
fmt = load_small("format.npy"); shape = load_small("shape.npy"); indptr = load_small("indptr.npy").astype(np.int64)
assert fmt.item() in (b"csr", "csr") and int(shape[0]) == 12800000, (fmt, shape)
st, en = indptr[rows], indptr[rows + 1]
cnt = np.zeros(int(shape[1]), np.int64)
with z.open("indices.npy") as f:
    ver = np.lib.format.read_magic(f); shp, fo, dt = np.lib.format._read_array_header(f, ver)
    pos = 0; CH = 64_000_000; i0 = 0
    while True:
        buf = f.read(CH * dt.itemsize)
        if not buf:
            break
        a = np.frombuffer(buf, dt); c0, c1 = pos, pos + len(a)
        j0 = np.searchsorted(en, c0, "right"); j1 = np.searchsorted(st, c1, "left")
        parts = [a[max(s, c0) - c0: min(e, c1) - c0] for s, e in zip(st[j0:j1], en[j0:j1]) if min(e, c1) > max(s, c0)]
        if parts:
            cnt += np.bincount(np.concatenate(parts).astype(np.int64), minlength=len(cnt))
        pos = c1
q = np.percentile(cnt, [0, 1, 5, 10, 25, 50, 75, 90, 100]).tolist()
out = {"n_store_regions": int(len(rows)), "n_random_atoms": int(len(cnt)), "store_regions_per_random_atom_q0_1_5_10_25_50_75_90_100": q,
       "random_atoms_ge_100": int((cnt >= 100).sum()), "random_atoms_ge_300": int((cnt >= 300).sum()), "nnz_seen": int(cnt.sum()),
       "secs": round(time.time() - t0), "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
print(json.dumps(out)); json.dump(out, open("/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad/random_dict_inpool.json", "w"))
