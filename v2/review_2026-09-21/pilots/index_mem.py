import numpy as np, os, gc, psutil
p=psutil.Process()
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
r0=p.memory_info().rss
idx={}
n=0
for stem in ["fov90__corrected-google-000001","native__corrected-flickrcore-000030"]:
    for fi, at, toks, vals in np.load(os.path.join(FIT,stem+".contrib.npy"),allow_pickle=True):
        idx.setdefault((int(fi),int(at)),[]).append((toks,vals)); n+=1
gc.collect(); r1=p.memory_info().rss
print(f"entries {n:,}, keys {len(idx):,}, RSS delta {(r1-r0)/1e6:.1f} MB -> {(r1-r0)/n:.0f} B/entry -> x 438,425,674 = {(r1-r0)/n*438425674/1e9:.0f} GB")
# minimal alternative: seeds-only token lists as one flat int16 array + offsets
tot_tok=sum(len(v[0]) for vs in idx.values() for v in vs)
print(f"mean tokens/seed {tot_tok/n:.2f}; flat int16 tokens + int64 offsets would be {(tot_tok*2+n*8)/n:.0f} B/seed -> {(tot_tok*2+n*8)/n*438425674/1e9:.1f} GB")
