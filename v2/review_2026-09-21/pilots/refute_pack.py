import numpy as np, pandas as pd, os, io, resource
os.chdir("/home/jubooz/landscape_signatures/graph_pipeline")
atoms = pd.read_parquet("outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet").set_index("atom")
core = atoms.index[atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)].to_numpy()
cm=np.zeros(32768,bool); cm[core]=True
fit="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
stems=['native__corrected-flickrcore-000065','native_corrected__expansion-mapillary_expansion-000593','native__corrected-mapillary_sequence-000021','fov90__corrected-google-000083']
nfr=0; b_all=0; b_core16=0; b_core16z=0; b_all16z=0
dt16=np.dtype([('atom','<i2'),('r0','u1'),('c0','u1'),('r1','u1'),('c1','u1'),('px','<u2'),('py','<u2'),('n_tokens','<u2'),('mass','<f2'),('peak','<f2')])
for s in stems:
    z=np.load(f"{fit}/{s}.seeds.npz"); sd=z["seeds"]; nfr+=len(z["fit_idx"]); b_all+=os.path.getsize(f"{fit}/{s}.seeds.npz")
    def pack(x):
        o=np.empty(len(x),dt16)
        for k in dt16.names:
            if k in ('px','py'): o[k]=np.clip(np.round(x[k]),0,65535).astype(np.uint16)
            else: o[k]=x[k]
        # per-frame offsets instead of per-seed fit_idx
        _,cnt=np.unique(x['fit_idx'],return_counts=True)
        return o, cnt.astype(np.uint16)
    o,cnt=pack(sd[cm[sd['atom'].astype(np.int64)]])
    b_core16+=o.nbytes+cnt.nbytes
    bio=io.BytesIO(); np.savez_compressed(bio,s=o,c=cnt); b_core16z+=bio.getbuffer().nbytes
    oa,ca=pack(sd); bio=io.BytesIO(); np.savez_compressed(bio,s=oa,c=ca); b_all16z+=bio.getbuffer().nbytes
print("dt16 itemsize",dt16.itemsize,"frames",nfr)
C=16576564/1e9
for name,b in [("stored all 24B",b_all),("core-only 16B raw",b_core16),("core-only 16B zlib",b_core16z),("all 16B zlib",b_all16z)]:
    print(f"{name}: {b/nfr:.0f} B/frame -> corpus {b/nfr*C:.0f} GB (estimate, 4 shards)")
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
