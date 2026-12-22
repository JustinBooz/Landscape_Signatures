"""Verified teacher checkpoints -> native33 student tensors, without vector copies.

Large aligned/atom fields are views into retained uncompressed teacher NPZ files.
Compact supervision uses the registered native33 and train.build_tensors rules.
The legacy tensor key global_index is a LOCAL student row ID; native corpus IDs
remain nullable metadata. No new corpus ID is invented.
"""
import argparse,json,os,shutil,sys
from pathlib import Path
import numpy as np,pandas as pd
from common import sha,digest,save_json
REPO=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(REPO/'graph_pipeline/attention_lane'),str(REPO/'graph_pipeline/attention_lane/place_model')]
import corpus_pass as CP
import dataset as D
import train as TR
import model as M
from scene_graph_assemble import touches
from scene_graph_contract import boundary_evidence
from tensor_store import BIG, TeacherFieldView, load_tensors

def one_tensors(r,meta,row_id):
    if r['status']!='measured':raise ValueError('excluded rows have no student tensors')
    M.set_grid(33);e=np.asarray(r['support33']).reshape(-1)>=.5
    dep=np.asarray(r['cell_depth']).reshape(-1);valid=np.asarray(r['cell_valid']).reshape(-1)
    finite=np.isfinite(dep)&(dep>0)&(valid>=.5);ld=np.where(finite,np.log(np.where(finite,dep,1)),np.nan).astype(np.float32)
    camera=r['camera'];up=camera.get('gravity_up');hrow=camera.get('cy_crop') if camera.get('level_by_construction') else None
    normals=np.asarray(r['cell_normals'],float).reshape(-1,3);ok=np.isfinite(normals).all(1)&(np.linalg.norm(normals,axis=1)>.5)
    nc=np.full(1089,4,np.int8)
    if ok.any():nc[ok]=CP.orientation_classes(normals[ok],CP.orientation_frame(np.asarray(up,float)) if up is not None else None)
    hz=np.full(1089,3,np.int8)
    if hrow is not None:
        top=(np.arange(1089)//33)*518/33;hz=np.where(top+518/33<hrow,0,np.where(top>hrow,1,2)).astype(np.int8)
    known=camera.get('crop_hfov_deg') is not None
    tiers=np.asarray(CP.node_tiers(np.where(finite,dep,np.inf),known))-1;tiers=np.where(finite,np.clip(tiers,0,2),3).astype(np.int8)
    ids=np.asarray(r['biel_atom_ids']).copy();acts=np.asarray(r['biel_atom_values']).copy();ids[~e]=-1;acts[~e]=0
    source=meta['source'];fv=meta.get('fov_variant');mh=camera.get('moge_horizon')
    cam=np.array([float(known),float(camera.get('crop_hfov_deg') or 0)/180,D.GRAVITY.get(camera.get('gravity_source'),0),D.PROVIDERS.index(source) if source in D.PROVIDERS else -1,D.FOV_VARIANTS.index(fv) if fv in D.FOV_VARIANTS else -1,float(hrow is not None),float(hrow or 0)/518,float(mh.get('pitch_down_deg',0))/90 if isinstance(mh,dict) else 0],np.float32)
    labels=np.asarray(r['labels']).astype(np.int16);labels=np.where(labels==255,-1,labels)
    cache=dict(global_index=np.array([row_id]),e_cell=e[None],atoms_id=ids[None],atoms_act=acts[None],al_q=r['al_q'][None],al_s=r['al_s'][None],logd=ld[None],disp=np.zeros((1,1089),np.float32),valid_share=valid[None],tier=tiers[None],normal_class=nc[None],horizon=hz[None],parts=labels[None],camera=cam[None])
    slot=r['labels'][1];_,touch=touches(slot);distance=np.asarray(r['node_dist'])[1];tier=np.asarray(r['node_tier'])[1];pp=np.asarray(r['pp'])[1]
    rel=[]
    for a in range(8):
        for b in range(a+1,8):
            exists=bool(np.any(slot==a) and np.any(slot==b));rd=oc=None
            if exists and np.isfinite(distance[[a,b]]).all() and tier[a]<=1 and tier[b]<=1:
                rd='a_nearer' if distance[a]*1.25<distance[b] else ('b_nearer' if distance[b]*1.25<distance[a] else 'indeterminate')
                boundary=boundary_evidence(slot,r['cell_depth'],a,b,1.25)['boundary_relation']
                oc=({'a_nearer':'a_occludes_b','b_nearer':'b_occludes_a','indeterminate':'undetermined'}[rd] if boundary=='occlusion_boundary' else ('none' if boundary=='touching' else None))
            rel.append(dict(global_index=row_id,layer=12,node_a=a+7,node_b=b+7,both_exist=exists,relative_depth=rd,occludes=oc,touches=bool(touch[a,b]) if exists else False,attention_a_to_b=float(pp[a,b]) if exists else np.nan,attention_b_to_a=float(pp[b,a]) if exists else np.nan))
    return TR.build_tensors(cache,pd.DataFrame(rel))

def build(a):
    a.out.mkdir(parents=True,exist_ok=True)
    binding=dict(images=sha(a.images),partition=sha(a.partition),config=sha(a.config),adapter=sha(__file__),tensor_store=sha(Path(__file__).with_name('tensor_store.py')))
    state_path=a.out/'conversion_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(binding=binding,completed_rows=0)
    if state['binding']!=binding:raise ValueError('stale conversion checkpoint')
    save_json(state_path,state)
    if (a.out/'manifest.json').exists():raise ValueError('completed bundle exists; verify/reuse it or choose a new root')
    metadata=pd.read_parquet(a.images,columns=['observation_id','pixel_sha256','source','fov_variant']).set_index('observation_id',drop=False)
    if metadata.index.duplicated().any():raise ValueError('duplicate input observation IDs')
    part=pd.read_parquet(a.partition).set_index('observation_id',drop=False)
    if part.index.duplicated().any():raise ValueError('duplicate partition identities')
    if not set(part['split']) <= {'train','val','test','excluded'}:raise ValueError('unknown split label')
    index=[];seen=set();archives={};dep=None;generation=None;excluded=[]
    for p in sorted(a.teachers.rglob('*.json')):
        rec=json.loads(p.read_text())
        if rec.get('status')!='teacher_batch_measured':continue
        b=rec['dependencies']['binding']
        current=digest(b)
        if generation is None:generation=current
        if current!=generation:raise ValueError('mixed teacher code/configuration generations')
        if [r['observation_id'] for r in rec['rows']]!=rec['dependencies']['observations']:raise ValueError('receipt row order differs from bound observations')
        identity=b.get('assets',b.get('assets_sha256'))
        if identity is None:raise ValueError('teacher checkpoint lacks assets identity')
        if dep is None:dep=identity
        if dep!=identity:raise ValueError('mixed teacher asset generations')
        npz=p.parent/(digest(rec['dependencies']['observations'])+'.npz')
        if npz.stat().st_size!=rec['bytes']:raise ValueError('changed checkpoint size')
        if sha(npz)!=rec['sha256']:raise ValueError('changed teacher checkpoint')
        name='teacher/'+rec['sha256'][:2]+'/'+rec['sha256']+'.npz';target=a.out/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)!=rec['sha256']:raise ValueError('changed linked checkpoint')
        else:os.link(npz,target) # Must share filesystem; avoids doubling ~520 GB.
        archives[name]=dict(bytes=target.stat().st_size,sha256=rec['sha256'])
        for i,r in enumerate(rec['rows']):
            oid=r['observation_id']
            if oid in seen:raise ValueError('overlapping extraction shards')
            seen.add(oid)
            if oid not in metadata.index or oid not in part.index:raise ValueError('broken metadata/split join')
            if r['pixel_sha256']!=metadata.loc[oid,'pixel_sha256']:raise ValueError('pixel identity differs')
            if r['status']=='measured':index.append(dict(file=name,array_row=i,observation_id=oid,metadata=r))
            elif r['status']=='mask_excluded':excluded.append(dict(observation_id=oid,reason=r['status']))
            else:raise ValueError('unknown teacher row status')
    if not index:raise ValueError('no measured images')
    if not a.diagnostic:
        summary=json.loads(a.extraction_summary.read_text())
        if summary.get('status')!='complete' or summary.get('mode')!='extract' or summary.get('observations')!=len(seen):raise ValueError('full extraction incomplete')
        if summary['input_assets_sha256']!=dep:raise ValueError('summary asset identity differs')
        if set(seen)!=set(metadata.index):raise ValueError('full candidate denominator not covered')
    index.sort(key=lambda r:r['observation_id']);n=len(index);maps={};spec={}
    (a.out/'derived').mkdir(exist_ok=True)
    index_binding=digest([{k:v for k,v in item.items() if k!='metadata'} for item in index])
    if state.get('index_binding',index_binding)!=index_binding:raise ValueError('changed teacher index')
    state['index_binding']=index_binding
    save_json(state_path,state)
    resume=int(state['completed_rows'])
    for i,item in enumerate(index):
        if i and i<resume:continue
        with np.load(a.out/item['file'],allow_pickle=False) as z:
            prefix=str(item['array_row'])+'/';r=dict(item['metadata']);r.update({k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)})
        T=one_tensors(r,metadata.loc[item['observation_id']].to_dict(),i)
        if not maps:
            for key,value in T.items():
                if key in BIG:spec[key]=dict(kind='teacher_checkpoint_view',index='teacher_index.json');continue
                path='derived/'+key+'.npy';spec[key]=path
                maps[key]=np.lib.format.open_memmap(a.out/path,mode='r+' if resume else 'w+',dtype=value.dtype,shape=(n,*value.shape[1:]))
        if i>=resume:
            for key,arr in maps.items():arr[i]=T[key][0]
        if i>=resume and ((i+1)%getattr(a,'checkpoint_rows',256)==0 or i+1==n):
            for arr in maps.values():arr.flush()
            state['completed_rows']=i+1;save_json(state_path,state)
            print(json.dumps(dict(stage='convert',completed=i+1,total=n)),flush=True)
    for arr in maps.values():arr.flush()
    ids=[r['observation_id'] for r in index];p=part.loc[ids].copy();p=p.rename(columns={'global_index':'native_global_index'});p['global_index']=np.arange(n);p['student_row_id']=np.arange(n)
    counts=p['split'].value_counts().to_dict()
    if not a.diagnostic and any(counts.get(k,0)==0 for k in ('train','val','test')):raise ValueError('empty admitted train/validation/test split')
    save_json(a.out/'admitted_support.json',dict(rows=n,split_counts=counts,blocks=p.groupby('split')['block'].nunique().to_dict(),sequence_known_by_split=p.groupby('split')['sequence_known'].sum().astype(int).to_dict(),provider_by_split=p.groupby(['split','provider']).size().unstack(fill_value=0).to_dict(),human_validation='not_run',independent_capture_validation='unsupported_for_unknown_sequences'))
    (a.out/'metadata').mkdir(exist_ok=True);p.to_parquet(a.out/'metadata/partition.parquet',index=False)
    pd.DataFrame(excluded).to_parquet(a.out/'metadata/exclusions.parquet',index=False)
    save_json(a.out/'teacher_index.json',[{k:v for k,v in r.items() if k!='metadata'} for r in index]);save_json(a.out/'tensors.json',spec)
    shutil.copytree(REPO/'graph_pipeline/attention_lane/place_model',a.out/'source/place_model',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    (a.out/'configs').mkdir(exist_ok=True);shutil.copy2(a.config,a.out/'configs/baseline64.json')
    files=dict(archives)
    for p in a.out.rglob('*'):
        if p.is_file() and str(p.relative_to(a.out)) not in files and p.name not in ('manifest.json','conversion_state.json'):files[str(p.relative_to(a.out))]=dict(bytes=p.stat().st_size,sha256=sha(p))
    save_json(a.out/'manifest.json',dict(status='complete',files=files,rows=n,diagnostic=a.diagnostic,identity_namespace='global_index is bundle-local student_row_id; native_global_index retained in partition',atoms_per_patch=64,dispersion_convention='zero for a single pooled patch; not within-patch dispersion',assets_sha256=dep,partition_sha256=sha(a.partition),images_sha256=sha(a.images),adapter_sha256=sha(__file__),teacher_exposure='existing fixed Biel dictionary',human_validation='not_run'))
    print(json.dumps(dict(status='adapter_complete',rows=n,excluded=len(excluded),diagnostic=a.diagnostic)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('teachers','images','partition','config','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--diagnostic',action='store_true');p.add_argument('--extraction-summary',type=Path)
    a=p.parse_args()
    if not a.diagnostic and not a.extraction_summary:p.error('full adapter requires extraction completion summary')
    build(a)
