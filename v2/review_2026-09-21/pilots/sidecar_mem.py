import torch, psutil, os, gc
p=psutil.Process(); r0=p.memory_info().rss
f="/media/jubooz/DISK_1/v2_patch_vitl/fov90__corrected-google-000001.vitl.sample8x8_fp16.pt"
sc=torch.load(f,map_location="cpu",weights_only=False); gc.collect(); r1=p.memory_info().rss
print("keys", list(sc.keys()) if isinstance(sc,dict) else type(sc))
print(f"file {os.path.getsize(f)/1e6:.1f} MB; RSS delta {(r1-r0)/1e6:.1f} MB; frames {len(sc['uids'])}")
import numpy as np
jb=[len(b) for b in sc['jpeg'] if b is not None]; print(f"jpeg bytes/frame mean {np.mean(jb)/1e3:.1f} KB; aligned {tuple(sc['aligned'].shape)} {sc['aligned'].dtype}")
