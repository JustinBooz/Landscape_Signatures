#!/usr/bin/env python3
"""Prepare the certified explanatory-axis population for corrected ViT-L vectors."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
from explanatory_axes import cli as A

SOURCE=GP/'outputs_v2_vitl_tunnel'
OUT=SOURCE/'explanatory_axes_20260924'
RECON=GP/'outputs_v2_vitl_tunnel_filtered_20260924/complete.json'
SELECTOR=GP/'outputs_v2_7b/interrogation/sae_train_selector.npy'
CELLS=ROOT/'v2/partition/frame_cell.npy'
N=16576564

def prepare(chunk=4096):
    A.certificate();r=json.loads(RECON.read_text());A.require(r['complete'] and r['rows']==N,'incomplete corrected reconstruction')
    root=SOURCE;manifest=root/'manifest.parquet';shape_path=root/'embeddings_normed_shape.json';marker=root/'V2_ALIGNMENT_ATTESTED.marker'
    A.require(marker.exists(),'missing corrected alignment marker')
    shape=json.loads(shape_path.read_text());A.require(shape.get('complete') is True and shape.get('variant')=='vitl_tunnel_v2','wrong corrected variant')
    source={'path':str(root/'embeddings_normed.mmap'),'shape':shape['shape'],'dtype':shape['dtype'],'format':'raw','variant':'vitl_tunnel_v2'}
    man=pq.read_table(manifest,columns=['image_uid','lv95_easting','lv95_northing']).to_pandas()
    A.require(len(man)==shape['shape'][0],'manifest size mismatch')
    keep=np.load(SELECTOR);place=np.load(CELLS,mmap_mode='r')
    anchor=pq.read_table(GP/'outputs_v2_7b/manifest.parquet',columns=['image_uid']).to_pandas().image_uid
    A.require(anchor.is_unique and man.image_uid.is_unique,'nonunique UID')
    ix=pd.Index(anchor).get_indexer(man.image_uid);A.require((ix>=0).all(),'UID coverage incomplete')
    keep=keep[ix];place=place[ix]
    xy=man[['lv95_easting','lv95_northing']].to_numpy();valid=np.isfinite(xy).all(1)&(place>=0)
    A.require(len(keep)==len(man),'selector length mismatch')
    rows=np.flatnonzero(keep&valid)
    xs=A.open_embeddings(source);nz=np.ones(len(rows),bool)
    for s in range(0,len(rows),chunk*64):
        b=np.asarray(xs[rows[s:s+chunk*64]],np.float32)
        nz[s:s+len(b)]=np.isfinite(b).all(1)&(np.linalg.norm(b,axis=1)>0)
    excluded_zero=int((~nz).sum());rows=rows[nz]
    prov={'variant':'vitl_tunnel_v2','manifest':A.identity(manifest),'shape':A.identity(shape_path),'alignment':A.identity(marker),
          'selector':A.identity(SELECTOR),'selector_provenance':A.identity(SELECTOR.with_suffix('.provenance.json')),
          'partition':A.identity(CELLS),'excluded_by_selector':int((~keep).sum()),
          'invalid_selected_coordinates_or_place':int((keep&~valid).sum()),'excluded_zero_vectors_in_view':excluded_zero,
          'adapter':A.identity(__file__),'corrected_reconstruction':A.identity(RECON)}
    key=A.digest({'instrument':A.instrument_identity(),'source':A.identity(source['path'],False),'provenance':prov,'weighting':'scene'})
    if A.receipt(OUT,'prepare',key):A.log('corrected prepare checkpoint verified');return
    A.write_bundle(OUT/'input',source,rows,man.image_uid.to_numpy()[rows],xy[rows],place[rows],'scene',prov)
    A.receipt(OUT,'prepare',key,[OUT/'input/bundle.json'])
    A.log(f'corrected ViT-L prepared {len(rows):,} rows; excluded zero {excluded_zero:,}')

if __name__=='__main__':
    with A.output_lock(OUT):prepare()
