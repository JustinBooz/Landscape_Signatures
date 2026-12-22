import numpy as np, pandas as pd, os
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
p=os.path.join(FIT,"fov90__corrected-google-000001.seeds.npz")
z=np.load(p); s=pd.DataFrame(z["seeds"]); s["stem"]=os.path.basename(p).split(".seeds")[0]
n=len(s); shallow=s.memory_usage(index=True,deep=False).sum()
print(f"rows {n:,}; shallow bytes/row {shallow/n:.1f}; dtypes {dict(s.dtypes.astype(str))}")
print(f"x 438,425,674 rows = {shallow/n*438425674/1e9:.1f} GB resident (concat peak ~2x = {2*shallow/n*438425674/1e9:.1f} GB)")
