"""Mark tiles inside Switzerland via the swissALTI3D STAC (the national DTM covers all of CH): for every tile with
n_surveys == 0, one STAC query; in_ch = any swissalti3d item for that tile. Cantons are nulled outside CH (the geodata
sidecar assigns the NEAREST canton to out-of-CH frames, which is misleading). Writes in_ch + canton back."""
import os, sys, time, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "pilot")); sys.argv=[sys.argv[0]]
from fetch_pilot_data import stac_items, wgs_bbox_km
sc=pd.read_parquet(f"{HERE}/out/sidecars_national.parquet")
sc["in_ch"]=sc.n_surveys>0
todo=sc.index[sc.n_surveys==0].tolist(); t0=time.time(); n=0
for i in todo:
    tx,ty=int(sc.at[i,"tx"]),int(sc.at[i,"ty"])
    try: items=stac_items("ch.swisstopo.swissalti3d", wgs_bbox_km(tx,tx,ty,ty))
    except Exception: items=[]
    sc.at[i,"in_ch"]=any(f"_{tx}-{ty}" in it["id"] for it in items); n+=1
    if n%500==0: print(f"{n}/{len(todo)} {time.time()-t0:.0f}s in_ch so far {int(sc.loc[todo[:n],'in_ch'].sum())}", flush=True)
out=~sc.in_ch
sc.loc[out,"canton"]=None; sc.loc[out,"canton_source"]="outside_ch"
sc.to_parquet(f"{HERE}/out/sidecars_national.parquet", index=False)
t=pd.read_parquet(f"{HERE}/out/tiles.parquet").drop(columns=["canton","canton_source"],errors="ignore").merge(sc[["tx","ty","canton","canton_source","in_ch"]],on=["tx","ty"],how="left"); t.to_parquet(f"{HERE}/out/tiles.parquet",index=False)
print("DONE in_ch:", int(sc.in_ch.sum()), "outside:", int(out.sum()), "| scene tiles outside:", int((out&sc.is_scene_tile).sum()), "frames outside:", int(sc.loc[out&sc.is_scene_tile,"n_frames"].sum()), "| no-survey but in CH:", int(((sc.n_surveys==0)&sc.in_ch).sum()))
