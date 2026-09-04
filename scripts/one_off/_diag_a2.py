"""Diagnose arm A2: which caption frames' persisted global != the bridge forward, and whether the
s30 jpg differs from the tar member the stream read."""
import os, sys, io, tarfile
import numpy as np, torch
R="/home/jubooz/landscape_signatures"; sys.path[:0]=[f"{R}/graph_pipeline", f"{R}/scripts/archive_ingestion"]
import extract_vitl_patch_stream as X, certify_patch_stream as C, dinotxt_bridge as DB
from ws3d_causal_ablation import load_crop01
from PIL import Image
idx=X.load_index(); _c,_s,all_uids=C.bridge_candidates()
man=C.manifest_rows(all_uids); man=man[man.image_uid.isin({u for u in man.image_uid if os.path.exists(os.path.join(DB.IMG_DIR,f"{u}.jpg"))})]
samp=man.sample(frac=1,random_state=0).groupby("source").head(200).reset_index(drop=True)
print("sample",len(samp),samp.source.value_counts().to_dict(),flush=True)
got=C.gather_by_uid(samp,idx,want=("global",))
uids=[u for u in samp.image_uid if u in got]
G=torch.from_numpy(np.stack([got[u]["global"] for u in uids]).astype(np.float32))
sub=samp.set_index("image_uid").loc[uids].reset_index()
tower=X.Tower("fp32")
cos=[]
for i in range(0,len(sub),32):
    arrs=[]
    for u in sub.image_uid[i:i+32]:
        a=load_crop01(os.path.join(DB.IMG_DIR,f"{u}.jpg"))          # (3,H,W) float01
        arrs.append(torch.from_numpy((np.asarray(a)*255).round().astype(np.uint8)))
    x=torch.stack(arrs)
    out=tower.forward(x)["global"].float().cpu()
    cos.append(torch.nn.functional.cosine_similarity(out,G[i:i+32],dim=-1))
cos=torch.cat(cos).numpy(); sub["cos"]=cos; sub["bad"]=cos<0.999
print(sub.groupby("source").bad.agg(["mean","sum","count"]),flush=True)
print(sub.groupby("image_type").bad.agg(["mean","sum","count"]),flush=True)
# pixel check on the 12 worst: s30 jpg vs tar member
worst=sub.sort_values("cos").head(12)
for _,r in worst.iterrows():
    stem=r.embedding_file.replace(".pt",""); tp=X.resolve_tar(stem)
    with tarfile.open(tp) as tf:
        mem=tf.extractfile(X.member_name(r.sample_key,r.image_type)).read()
    a=Image.open(io.BytesIO(mem)).convert("RGB"); b=Image.open(os.path.join(DB.IMG_DIR,f"{r.image_uid}.jpg")).convert("RGB")
    d=np.abs(np.asarray(a.resize(b.size),np.float32)-np.asarray(b,np.float32)).mean() if a.size!=b.size else np.abs(np.asarray(a,np.float32)-np.asarray(b,np.float32)).mean()
    print(f"cos {r.cos:.3f} {r.source}/{r.image_type} tar {a.size} s30 {b.size} mean|diff| {d:.1f}  {stem}",flush=True)
