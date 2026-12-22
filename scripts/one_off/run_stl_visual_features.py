#!/usr/bin/env python
"""Resumable STL-to-visual evidence table; see v2/stl_visual_features_prereg.md."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'graph_pipeline'))
from explanatory_axes import cli as A
from explanatory_axes.core import weighted_quantile, pole_reading
import stl_visual_features as S

ROOT=REPO/'graph_pipeline/outputs_v2_7b'
POOL=ROOT/'axis_frame_comparison_20260923/common_pool.parquet'
OLD=ROOT/'explanatory_axes_20260923'
OUT=ROOT/'stl_visual_features_20260923'
SPEC=REPO/'v2/stl_visual_features_prereg.md'
STEM=ROOT/'interrogation/sae_native4096conv_m32768_k64'
FAMILIES={'F3':slice(0,35),'FD':slice(35,111),'D64':slice(111,175)}
ATOM_FAMILIES={'scene_atom':slice(175,32943),'region_atom':slice(32943,65711)}
VITL=REPO/'graph_pipeline/outputs_v2_vitl'
PATCH=VITL/'region_sae/lattice8_vitl_m32768_k64_s0_conv'
CACHES={'scene':ROOT/'regional_atoms/fields','region':VITL/'regional_atoms/fields'}


def log(text): print(time.strftime('%H:%M:%S'),text,flush=True)
def ident(p): return A.identity(p)
def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    if isinstance(o,np.ndarray): return clean(o.tolist())
    if isinstance(o,np.generic): return clean(o.item())
    if isinstance(o,float) and not np.isfinite(o): return None
    return o
def js(p,value): A.atomic_json(p,clean(value))
def parquet(p,df):
    tmp=p.with_suffix(p.suffix+'.tmp');df.to_parquet(tmp,index=False);tmp.replace(p)
def csr_write(p,x):
    tmp=p.with_name(p.stem+'.tmp.npz');sparse.save_npz(tmp,x);tmp.replace(p)
def code_id():
    paths=[Path(__file__),Path(S.__file__),SPEC,REPO/'graph_pipeline/s44_content_regions.py',REPO/'graph_pipeline/interrogation/sae.py',REPO/'graph_pipeline/explanatory_axes/core.py',REPO/'graph_pipeline/explanatory_axes/cli.py']
    return {str(p):ident(p) for p in paths}
def certificate():
    p=OUT/'certificate.json';S.require(p.exists(),'run battery first')
    c=json.loads(p.read_text());S.require(c['code']==code_id() and c['verdict']=='PASS','stale certificate')
def stage_key(inputs): return A.digest({'code':code_id(),'inputs':{str(p):ident(p) for p in inputs}})
def done(stage,key):
    p=OUT/(stage+'.done.json')
    if not p.exists(): return False
    d=json.loads(p.read_text());S.require(d['key']==key,'stale '+stage+' inputs: new output generation required')
    for p,i in d['products'].items(): S.require(ident(p)==i,'changed '+stage+' product')
    log('Verified '+stage);return True
def receipt(stage,key,products): js(OUT/(stage+'.done.json'),{'key':key,'products':{str(p):ident(p) for p in products}})
def verify(stage):
    d=json.loads((OUT/(stage+'.done.json')).read_text())
    for p,i in d['products'].items(): S.require(ident(p)==i,'changed product '+p)


def selected_rows(path,rows,cols):
    """Read row groups, keeping only explicitly requested rows in their requested order."""
    q=pq.ParquetFile(path);rows=np.asarray(rows,np.int64)
    S.require(len(np.unique(rows))==len(rows) and rows.min()>=0 and rows.max()<q.metadata.num_rows,'invalid parquet row selection')
    order=np.argsort(rows);sr=rows[order];parts=[];offset=0
    for g in range(q.num_row_groups):
        n=q.metadata.row_group(g).num_rows
        a,b=np.searchsorted(sr,[offset,offset+n])
        if b>a:
            t=q.read_row_group(g,columns=cols).take(sr[a:b]-offset).to_pandas()
            t['_target']=order[a:b];parts.append(t)
        offset+=n
    result=pd.concat(parts).sort_values('_target').drop(columns='_target').reset_index(drop=True)
    S.require(len(result)==len(rows),'selected parquet rows incomplete')
    return result


def prepare():
    inputs=[POOL,ROOT/'manifest.parquet',ROOT/'stl_point_validation.parquet',REPO/'v2/partition/frame_cell.npy',OLD/'input/bundle.json',ROOT/'V2_ALIGNMENT_ATTESTED.marker']
    inputs += [CACHES['region']/f for f in ('caption_codes.npz','caption_uids.npy','fields_meta.json')]
    key=stage_key(inputs)
    if done('prepare',key):return
    m=pd.read_parquet(POOL);rows=m.native_7b_row.to_numpy()
    cols=['image_uid','source','lv95_easting','lv95_northing','capture_date','camera_make','camera_model','camera_type','fov','fov_variant']
    man=selected_rows(ROOT/'manifest.parquet',rows,cols)
    stl=selected_rows(ROOT/'stl_point_validation.parquet',rows,['image_uid','TYP_NR','NAME_DE'])
    S.check_uid_join(m.image_uid,man.image_uid);S.check_uid_join(m.image_uid,stl.image_uid)
    S.require(np.array_equal(m.source.astype(str),man.source.astype(str)),'source mismatch')
    fc=np.load(REPO/'v2/partition/frame_cell.npy',mmap_mode='r')
    S.require(np.array_equal(fc[rows],m.adaptive_cell),'adaptive cell mismatch')
    for col in cols[2:]:m[col]=man[col]
    m['stl_type']=stl.TYP_NR.fillna(-1).astype(int);m['stl_name']=stl.NAME_DE
    # Official landscape types are 1..38. Code 39 is lake surface, retained separately.
    m['stl_landscape_label']=m.stl_type.between(1,38)
    patch_codes=S.align_codes(m.image_uid.to_numpy(str),np.load(CACHES['region']/'caption_uids.npy'),sparse.load_npz(CACHES['region']/'caption_codes.npz'))
    m['region_code_available']=np.diff(patch_codes.indptr)>0
    m['type_valid']=m.stl_landscape_label & m.region_code_available
    del patch_codes
    m['capture_group'],m['capture_known'],m['camera']=S.capture_keys(m)
    m['capture_style']=m.source.astype(str)+'|'+m.camera+'|'+m.fov.fillna('?').astype(str)+'|'+m.fov_variant.fillna('?').astype(str)
    xy=m[['lv95_easting','lv95_northing']].to_numpy(float)
    S.require(np.isfinite(xy).all(),'nonfinite coordinates')
    m['block5']=(np.floor(xy[:,0]/5000).astype(np.int64)<<32)^np.floor(xy[:,1]/5000).astype(np.int64)
    audit=m.groupby(['stl_type','stl_name'],dropna=False).agg(n_images=('image_uid','size'),n_places=('adaptive_cell','nunique'),n_blocks=('block5','nunique'),known_captures=('capture_known','sum')).reset_index()
    report={'n_pool':len(m),'n_landscape_labelled':int(m.stl_landscape_label.sum()),'n_empty_region_codes':int((~m.region_code_available).sum()),'n_analysis_eligible':int(m.type_valid.sum()),'unknown_capture_fraction':float((~m.capture_known).mean()),'lake_surface_code':39,'types':audit.to_dict('records'),'scope':'caption-selected sample; 1..38 landscape types, 39 lake surface retained outside contrasts'}
    for strict in (False,True):
        masks=S.split_masks(m,strict)
        for name,mask in masks.items():m[('strict_' if strict else 'spatial_')+name]=mask
        report['strict' if strict else 'spatial']={k:{'images':int(v.sum()),'places':int(m.loc[v,'adaptive_cell'].nunique()),'blocks':int(m.loc[v,'block5'].nunique()),'known_groups':int(m.loc[v,'capture_group'].nunique())} for k,v in masks.items()}
    dest=OUT/'pool.parquet';parquet(dest,m);js(OUT/'input_audit.json',report)
    receipt('prepare',key,[dest,OUT/'input_audit.json']);log('Prepared '+str(report))


def axis_maps():
    aa=[];bb=[];names=[]
    for family,k in [('F3',35),('FD',76)]:
        root=ROOT/'env_axes'/family;a=np.load(root/'axes_7b_v2.npy')[:,:k];mu=np.load(root/'mu_7b_v2.npy')
        aa.append(a);bb.append(mu@a)
        old=json.loads((root/'names.json').read_text())['names']
        for i in range(k):names.append({'feature':len(names),'id':f'{family}-{i+1:02d}','family':family,'index':i,'historical_positive':old.get(str(i),{}).get('pos_terms',[]),'historical_negative':old.get(str(i),{}).get('neg_terms',[])})
    with np.load(OLD/'axes_k64.npz') as z:a=z['basis'];mu=z['mean']
    aa.append(a);bb.append(mu@a)
    for i in range(64):names.append({'feature':len(names),'id':f'D64-{i+1:02d}','family':'D64','index':i})
    return np.concatenate(aa,axis=1),np.concatenate(bb),names


def score(device,threads):
    verify('prepare')
    ckpath=Path(str(STEM)+'_ckpt.pt')
    inputs=[OUT/'prepare.done.json',ckpath,Path(str(STEM)+'_COOLED'),OLD/'input/bundle.json',OLD/'axes_k64.npz',ROOT/'regional_atoms/registration.json']
    for fam in ('F3','FD'):inputs += [ROOT/'env_axes'/fam/f for f in ('axes_7b_v2.npy','mu_7b_v2.npy','names.json')]
    for cache in CACHES.values():inputs += [cache/f for f in ('caption_codes.npz','caption_uids.npy','fields_meta.json')]
    inputs += [PATCH/f for f in ('summary.json','COOLED','score_meta.json','atoms.parquet','seed_reproducibility_reports.json','link_report.json')]
    key=stage_key(inputs)
    if done('score',key):return
    import torch
    from interrogation.sae import _encode_csr_threshold
    from interrogation.io import require_alignment_marker
    require_alignment_marker('7b_v2')
    torch.set_num_threads(threads);torch.backends.cuda.matmul.allow_tf32=False
    m=pd.read_parquet(OUT/'pool.parquet');bundle=json.loads((OLD/'input/bundle.json').read_text())
    S.require(A.identity(bundle['source']['path'],False)==bundle['source_identity'],'native embeddings changed')
    x=A.open_embeddings(bundle['source']);rows=m.native_7b_row.to_numpy()
    maps,intercepts,info=axis_maps();maps=maps.astype(np.float64)
    ck=torch.load(ckpath,map_location='cpu',weights_only=True,mmap=True)
    S.require(int(Path(str(STEM)+'_COOLED').read_text())==int(ck['epoch']),'checkpoint is not cooled generation')
    p={k:ck['params'][k].detach().float() for k in ('W_enc','b_enc','W_dec','b_dec')}
    threshold=float(ck['thresh_ema']);p['_meta']={'k':64,'dict_size':32768,'thresh_ema':threshold}
    S.require(p['W_enc'].shape==(4096,32768) and p['W_dec'].shape==(32768,4096),'dictionary dimensions changed')
    registration=json.loads((ROOT/'regional_atoms/registration.json').read_text())
    S.require(registration['dictionary']['tag']=='native4096conv','wrong scene cache generation')
    patch_meta=json.loads((CACHES['region']/'fields_meta.json').read_text())
    S.require('UNTRUNCATED' in patch_meta['source'] and 'lattice8_vitl_m32768_k64_s0_conv' in patch_meta['source'],'wrong region aggregation/generation')
    cache_codes={}
    for label,cache in CACHES.items():
        cache_codes[label]=S.align_codes(m.image_uid.to_numpy(str),np.load(cache/'caption_uids.npy'),sparse.load_npz(cache/'caption_codes.npz'))
        S.require(cache_codes[label].shape==(len(m),32768),'cache shape mismatch')
    # Verify the scene cache is actually from this checkpoint, rather than trusting a parent tag.
    ii=np.linspace(0,len(rows)-1,16,dtype=int)
    direct=_encode_csr_threshold(p,iter([np.asarray(x[rows[ii]],np.float32)]),len(ii))
    diff=(direct-cache_codes['scene'][ii]).tocsr()
    maxerr=float(np.max(np.abs(diff.data))) if diff.nnz else 0.
    S.require(maxerr<1e-4,'scene caption cache does not reproduce current checkpoint')
    log(f'Both code caches aligned; current scene checkpoint reproduction max error {maxerr:g}')
    y=np.empty((len(m),175),np.float32)
    for start in range(0,len(rows),2048):
        stop=min(start+2048,len(rows));xb=np.asarray(x[rows[start:stop]],np.float64)
        y[start:stop]=xb@maps-intercepts
        log(f'Axis scores {stop}/{len(rows)}')
    A.atomic_npz(OUT/'axis_scores.npz',scores=y,uids=m.image_uid.to_numpy(str))
    for label,z in cache_codes.items():csr_write(OUT/(label+'_codes.npz'),z)
    identity={'variant':'7b_v2','kind':'scene','tag':'native4096conv','seed':0,'epoch':int(ck['epoch']),'checkpoint':ident(ckpath),'inference':'saved production threshold, cap 256','threshold':threshold,'seed_stability':'unverified','cache_checkpoint_max_error_16_rows':maxerr}
    patch_identity={'variant':'vitl_v2','kind':'region','config':'lattice8_vitl_m32768_k64_s0_conv','epoch':int((PATCH/'COOLED').read_text()),'pooling':'untruncated maximum over 64 image regions','cache':ident(CACHES['region']/'caption_codes.npz'),'seed_and_nuisance_metadata':ident(PATCH/'atoms.parquet')}
    js(OUT/'features.json',{'axes':info,'scene_dictionary':identity,'region_dictionary':patch_identity,'feature_ranges':{'axes':[0,175],'scene_atoms':[175,32943],'region_atoms':[32943,65711]}})
    table=pd.concat([m[['image_uid','native_7b_row','adaptive_cell','fold']].reset_index(drop=True),pd.DataFrame(y,columns=[r['id'] for r in info])],axis=1)
    parquet(OUT/'axis_scores.parquet',table)
    receipt('score',key,[OUT/f for f in ('axis_scores.npz','scene_codes.npz','region_codes.npz','features.json','axis_scores.parquet')])


def analyze():
    verify('prepare');verify('score');inputs=[OUT/'prepare.done.json',OUT/'score.done.json']
    key=stage_key(inputs)
    if done('analyze',key):return
    m=pd.read_parquet(OUT/'pool.parquet');y=np.load(OUT/'axis_scores.npz')['scores'];z=sparse.hstack([sparse.load_npz(OUT/'scene_codes.npz'),sparse.load_npz(OUT/'region_codes.npz')],format='csr')
    features=sparse.hstack([sparse.csr_matrix(y),z],format='csr');types=sorted(m.loc[m.type_valid,'stl_type'].unique())
    arms={};tables={};scale=None
    for arm in ('spatial','strict'):
        for split in ('discovery','validation','test'):
            mask=m[arm+'_'+split].to_numpy(bool);c,v=S.place_means(m,features,mask)
            effects,sc,n=S.contrasts(c,v,types,scale=scale,min_places=10 if split=='discovery' else 5)
            if scale is None:scale=sc
            arms[arm+'_'+split]={'effects':effects,'n':n,'places':len(c)}
            if arm=='spatial' and split=='discovery':tables['train']=(c,v)
    c,v=tables.pop('train');nominations=S.nominate(arms['spatial_discovery']['effects'],c,v,types,FAMILIES,175,atom_families=ATOM_FAMILIES)
    js(OUT/'nomination_freeze.json',{'selection':'discovery only; no validation/test ranking','nominations':nominations})
    unique=sorted(set(j for _,j,_,_ in nominations));selected=features[:,unique];feature_pos={j:i for i,j in enumerate(unique)}
    # Later-fold capture strata remain separate, and do not affect nomination.
    strata=[]
    for arm in ('spatial','strict'):
        later=(m[arm+'_validation']|m[arm+'_test']).to_numpy()
        for field in ('source','capture_style'):
            for value in sorted(m.loc[later,field].dropna().unique()):
                mask=later & (m[field].to_numpy()==value)
                c2,v2=S.place_means(m,selected,mask)
                d,_,ns=S.contrasts(c2,v2,types,scale=scale[unique],min_places=5)
                for typ,j,fam,sign in nominations:
                    ti=types.index(typ);effect=d[ti,feature_pos[j]]
                    if np.isfinite(effect):strata.append({'arm':arm,'stratum_kind':field,'stratum':str(value),'stl_type':typ,'feature':j,'effect':float(effect),'same_sign_as_discovery':bool(effect*sign>0),'n_type_places':int(ns[ti]),'n_other_places':len(c2)-int(ns[ti])})
    strata=pd.DataFrame(strata,columns=['arm','stratum_kind','stratum','stl_type','feature','effect','same_sign_as_discovery','n_type_places','n_other_places'])
    inf=json.loads((OUT/'features.json').read_text());names=m.drop_duplicates('stl_type').set_index('stl_type').stl_name.to_dict()
    region_info=pd.read_parquet(PATCH/'atoms.parquet').set_index('atom')
    rows=[]
    for typ,j,fam,sign in nominations:
        ti=types.index(typ);row={'stl_type':typ,'stl_name':names[typ],'feature':j,'family':fam,'feature_id':inf['axes'][j]['id'] if j<175 else (f'7B-conv145-a{j-175:05d}' if j<32943 else f'ViTL-region149-a{j-32943:05d}'),'axis_or_atom_index':inf['axes'][j]['index'] if j<175 else (j-175 if j<32943 else j-32943),'discovery_sign':sign}
        for arm,rep in arms.items():
            row[arm+'_effect']=rep['effects'][ti,j];row[arm+'_n_type_places']=int(rep['n'][ti]);row[arm+'_n_other_places']=rep['places']-int(rep['n'][ti])
        for arm in ('spatial','strict'):
            for kind in ('source','capture_style'):
                ss=strata[(strata.arm==arm)&(strata.stratum_kind==kind)&(strata.stl_type==typ)&(strata.feature==j)]
                row[arm+'_'+kind+'_comparable']=len(ss);row[arm+'_'+kind+'_same_sign']=int(ss.same_sign_as_discovery.sum())
        mask=m.type_valid & (m.stl_type==typ)
        row['type_unknown_capture_fraction']=float((~m.loc[mask,'capture_known']).mean())
        row['interpretation_status']='photographic review required'
        row['seed_stable_flag_used']=False
        if fam=='region_atom':
            atom_info=region_info.loc[j-32943]
            for col in ('consensus_mutual_best','consensus_transitive','cofire_corr_s1','cofire_corr_s2','nuisance_suspect','nuisance_var','layout','position_r2'):
                row['region_'+col]=atom_info[col]
            row['current_scene_link_available']=False
        rows.append(row)
    table=pd.DataFrame(rows);parquet(OUT/'evidence.parquet',table);parquet(OUT/'capture_strata.parquet',strata)
    A.atomic_npz(OUT/'selected_features.npz',features=selected.toarray().astype(np.float32),feature_indices=np.array(unique),scale=scale[unique])
    js(OUT/'analysis.json',{'n_candidates':len(table),'n_unique_features':len(unique),'n_types':len(types),'axis_candidates':int(table.family.isin(FAMILIES).sum()),'atom_candidates':int(table.family.isin(ATOM_FAMILIES).sum()),'scope':'retrospective caption-selected screen; associations are not accepted landscape axes','coverage':'native reconstruction comparison pending','dictionary_seed_stability':'unverified','type39':'lake surface retained in pool, excluded from landscape-type contrasts','selection_counts':'two axes per frame and six positive atoms per dictionary/type where discovery support permits'})
    receipt('analyze',key,[OUT/p for p in ('evidence.parquet','capture_strata.parquet','selected_features.npz','analysis.json','nomination_freeze.json')]);log('Association table '+str(len(table))+' rows')


def diverse_examples(m,score,mask,sign,n=3,typical=False):
    ix=np.flatnonzero(mask)
    if not len(ix):return []
    target=np.median(score[ix]) if typical else 0
    rank=np.abs(score[ix]-target) if typical else -sign*score[ix]
    ix=ix[np.argsort(rank,kind='stable')]
    selected=[];cells=set();sources=set()
    for diverse in (True,False):
        for i in ix:
            if m.adaptive_cell.iloc[i] in cells or i in selected:continue
            if diverse and m.source.iloc[i] in sources:continue
            selected.append(int(i));cells.add(m.adaptive_cell.iloc[i]);sources.add(m.source.iloc[i])
            if len(selected)>=n:return selected
    return selected


def render():
    verify('analyze');inputs=[OUT/'analyze.done.json',OUT/'prepare.done.json',OUT/'score.done.json',OLD/'captions.npz',OLD/'axes_k64.npz']
    key=stage_key(inputs)
    if done('render',key):return
    from PIL import Image,ImageOps,ImageDraw
    m=pd.read_parquet(OUT/'pool.parquet');e=pd.read_parquet(OUT/'evidence.parquet')
    with np.load(OUT/'selected_features.npz') as z:values=z['features'];ids=z['feature_indices']
    pos={int(j):i for i,j in enumerate(ids)}
    with np.load(OLD/'captions.npz') as z:
        S.check_uid_join(m.image_uid,z['uids']);terms=z['terms'];presence=sparse.csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
    with np.load(OLD/'axes_k64.npz') as z:eligible=z['eligible_terms']
    lookup={str(t):i for i,t in enumerate(terms)};columns=[lookup[str(t)] for t in eligible]
    presence=presence[:,columns];terms=eligible
    train=m.spatial_discovery.to_numpy(bool);later=(m.spatial_validation|m.spatial_test).to_numpy(bool)
    th=weighted_quantile(values[train],m.scene_weight.to_numpy()[train])
    # Nonnegative sparse atoms: firing vs absence; strict >/< thresholds must include zeros.
    for j,idx in enumerate(ids):
        if idx>=175:th[:,j]=[1e-12,0.]
    readings=pole_reading(values[train],presence[train],terms,th,m.scene_weight.to_numpy()[train],m.image_uid.to_numpy()[train],top=5,min_pole=10)
    later_readings=pole_reading(values[later],presence[later],terms,th,m.scene_weight.to_numpy()[later],m.image_uid.to_numpy()[later],top=5,min_pole=5)
    semantics={int(idx):{'training':readings[j],'later':later_readings[j]} for j,idx in enumerate(ids)}
    js(OUT/'term_readings.json',semantics)
    images=OUT/'images';images.mkdir(exist_ok=True);cards=[];photo_records=[];missing=[]
    review=e[((e.family=='F3') & ~e.duplicated(['stl_type','family'])) | ((e.family=='region_atom') & ~e.duplicated(['stl_type','family']))]
    esc=lambda v:html.escape(str(v));fmt=lambda v:'unsupported' if pd.isna(v) else f'{v:+.2f}'
    for record in review.to_dict('records'):
        typ=record['stl_type'];idx=record['feature'];j=pos[idx];score=values[:,j];sign=record['discovery_sign'];sem=semantics[idx]
        words={s:[r['term'] for r in sem['training'].get('poles',{}).get(s,{}).get('terms',[])[:3]] for s in ('positive','negative')}
        title=(' / '.join(words['positive']) or 'unresolved') + (' ↔ '+(' / '.join(words['negative']) or 'unresolved') if idx<175 else '')
        sideparts=[];cardphotos=[]
        if idx<175:
            groups=[('Type-associated pole',sign,later & (score>th[1,j] if sign>0 else score<th[0,j]),False),('Opposite pole',-sign,later & (score<th[0,j] if sign>0 else score>th[1,j]),False),('Typical within this STL type',sign,later & (m.stl_type.to_numpy()==typ),True)]
        else:
            groups=[('Firing within this STL type',1,later & (m.stl_type.to_numpy()==typ)&(score>0),False),('Firing elsewhere',1,later & m.type_valid.to_numpy()&(m.stl_type.to_numpy()!=typ)&(score>0),False),('Typical firing in this type',1,later &(m.stl_type.to_numpy()==typ)&(score>0),True)]
        for label,sg,mask,typical in groups:
            chosen=diverse_examples(m,score,mask,sg,3,typical);photos=[]
            for ii in chosen:
                uid=m.image_uid.iloc[ii];src=REPO/'v2_data/caption_campaign/images'/(uid+'.jpg');dest=images/(uid+'.jpg')
                if src.exists():
                    if not dest.exists():
                        with Image.open(src) as im:
                            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((360,230));im.save(dest,quality=86)
                    photos.append(f'<figure><img loading="lazy" src="images/{uid}.jpg"><figcaption>{esc(m.source.iloc[ii])} · STL {int(m.stl_type.iloc[ii])} · {score[ii]:.3g}</figcaption></figure>')
                    cardphotos.append(str(dest))
                else:missing.append(uid)
                photo_records.append({'card_type':typ,'feature':idx,'image_uid':uid,'group':label,'source':m.source.iloc[ii],'stl_type':int(m.stl_type.iloc[ii]),'adaptive_cell':int(m.adaptive_cell.iloc[ii]),'score':float(score[ii])})
            sideparts.append('<div><h4>'+esc(label)+'</h4><div class="photos">'+(''.join(photos) or '<p>Insufficient examples</p>')+'</div></div>')
        eff=' · '.join(f'{label}: {fmt(record[field])}' for label,field in [('Discovery','spatial_discovery_effect'),('Validation','spatial_validation_effect'),('Replication','spatial_test_effect'),('Capture-disjoint replication','strict_test_effect')])
        supports=f"Later comparable sources: {record['spatial_source_same_sign']}/{record['spatial_source_comparable']} same direction; camera/FOV strata: {record['spatial_capture_style_same_sign']}/{record['spatial_capture_style_comparable']}. Unknown capture in type: {record['type_unknown_capture_fraction']:.0%}."
        if record['family']=='region_atom':
            supports+=f" Region correspondence: mutual-best={record.get('region_consensus_mutual_best')}, transitive={record.get('region_consensus_transitive')}; nuisance flag={record.get('region_nuisance_suspect')}. Scene link unavailable; defective seed_stable flag excluded."
        cardid=f"t{typ}-{record['feature_id']}";cards.append(f'<article id="{cardid}"><p class="eyebrow">STL {typ} · {esc(record["stl_name"])} · {esc(record["feature_id"])}</p><h2>{esc(title)}</h2><p class="notice">Measured caption terms; photographic meaning unreviewed. No landscape-axis admission.</p><p>{esc(eff)}</p><p>{esc(supports)}</p>'+''.join(sideparts)+'</article>')
        # A compact sheet supports actual visual review without relying on a browser.
        sheet=Image.new('RGB',(1080,820),'white');draw=ImageDraw.Draw(sheet);draw.text((12,10),f"STL {typ} | {record['feature_id']} | {title}"[:145],fill='black')
        for n,p in enumerate(cardphotos[:9]):
            with Image.open(p) as im:sheet.paste(ImageOps.contain(im,(350,240)),((n%3)*360,(n//3)*260+40))
        sheet.save(OUT/(cardid+'.jpg'),quality=86)
    table_rows=[]
    for r in e.to_dict('records'):
        table_rows.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [r['stl_type'],r['stl_name'],r['feature_id'],fmt(r['spatial_discovery_effect']),fmt(r['spatial_validation_effect']),fmt(r['spatial_test_effect']),fmt(r['strict_test_effect']),f"{r['spatial_source_same_sign']}/{r['spatial_source_comparable']}",f"{r['spatial_capture_style_same_sign']}/{r['spatial_capture_style_comparable']}"])+'</tr>')
    audit=json.loads((OUT/'input_audit.json').read_text());analysis=json.loads((OUT/'analysis.json').read_text())
    page='''<!doctype html><html><head><meta charset="utf-8"><title>STL to visual features</title><style>body{font:16px/1.5 system-ui;max-width:1250px;margin:40px auto;padding:0 24px;color:#183026;background:#f4f3ed}h1{font-size:40px}article{background:white;padding:24px;margin:24px 0;border:1px solid #c8cec6}.eyebrow{font-size:13px;text-transform:uppercase}.notice{background:#fff0d1;padding:12px}.photos{display:flex;gap:12px}figure{margin:0;width:32%}img{width:100%;object-fit:contain}figcaption{font-size:12px}table{font-size:12px;border-collapse:collapse;width:100%}td,th{text-align:left;padding:6px;border-bottom:1px solid #ccc}input{padding:12px;width:95%;font-size:16px}</style></head><body>'''
    page+=f'<h1>STL to visual features</h1><p>{len(m):,} caption-selected images · {analysis["n_candidates"]} nominated associations · {analysis["n_types"]} represented landscape types.</p><p class="notice">Retrospective screening, not a certified set of landscape meanings. Existing axes and dictionary weights may have seen these places. Effects are place-level type-versus-rest contrasts in discovery SD units. Capture-disjoint means known proxy groups only; missing support is shown explicitly. Native reconstruction coverage is pending. Code 39 (lake surface) is outside the 38-type contrasts. 7B scene-atom seed stability is unverified; ViT-L region metadata is attached separately.</p><p>One F3 and one ViT-L region-atom candidate per supported type are illustrated first. All nominated F3, FD, DINO64, ViT-L region and 7B scene-atom associations appear below. Words are measured without STL labels; sample selection and caption coverage constrain interpretation.</p><input id="search" placeholder="Filter cards by STL type, feature or term" oninput="document.querySelectorAll(\'article\').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(this.value.toLowerCase()))">'
    page+=''.join(cards)+'<h2>All nominated associations</h2><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['STL','Type','Feature','Discovery','Validation','Replication','Strict replication','Sources agreeing','Capture styles agreeing'])+'</tr></thead><tbody>'+''.join(table_rows)+'</tbody></table></body></html>'
    dest=OUT/'index.html';tmp=dest.with_suffix('.tmp');tmp.write_text(page);tmp.replace(dest)
    parquet(OUT/'photo_selections.parquet',pd.DataFrame(photo_records));js(OUT/'render_audit.json',{'cards':len(cards),'photo_slots':len(photo_records),'missing_images':missing,'photos_are':'illustrative, not a probability sample'})
    receipt('render',key,[OUT/p for p in ('index.html','term_readings.json','photo_selections.parquet','render_audit.json')]);log(f'Rendered {len(cards)} cards')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','score','analyze','render','all']);ap.add_argument('--device',default='cpu');ap.add_argument('--threads',type=int,default=12);args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=='battery':
        checks=S.run_battery();js(OUT/'certificate.json',{'verdict':'PASS','checks':checks,'n_checks':len(checks),'code':code_id()});log(f'Battery PASS {len(checks)}');return
    certificate()
    for name,fn in [('prepare',prepare),('score',lambda:score(args.device,args.threads)),('analyze',analyze),('render',render)]:
        if args.stage in (name,'all'):fn()


if __name__=='__main__':main()
