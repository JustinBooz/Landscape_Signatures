"""Real uploaded-photo inference. Frozen teachers and model; no fit or corpus reads."""
import os,sys,time,fcntl,gc,traceback,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from config import ROOT,FIT,MODEL,MODEL_SHA,GPU,REPO
from storage import read,save,sha,progress,clean


def verify_runtime():
    b=read(ROOT/'runtime_binding.json')
    assert sha(ROOT/'assets/assets.json')==b['assets_manifest_sha256']
    for n,v in b['sources'].items():assert sha(ROOT/'runtime'/n)==v['local_sha256'],n
    assert sha(MODEL)==MODEL_SHA
    m=read(FIT/'source_manifest.json')
    for n,h in m['files'].items():assert sha(FIT/n)==h,n
    sys.path.insert(0,str(ROOT/'runtime'))
    from common import asset_snapshot
    asset_snapshot(ROOT/'assets',ROOT/'assets_verified.json',full=True)
    return b


def wait_gpu(r):
    while True:
        query=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        occupied=[line for line in query.splitlines() if GPU in line and not line.strip().endswith(', '+str(os.getpid()))]
        if not occupied:return
        progress(r,'queued','Waiting for the RTX 5090 to become available')
        time.sleep(15)


def map_values(x,e):return [float(a) if good and np.isfinite(a) else None for a,good in zip(np.asarray(x).reshape(-1),e)]

def analyze(model,b,seed):
    import torch
    import torch.nn.functional as F
    e=b['e_cell'][0].cpu().numpy().astype(bool)
    cells=np.flatnonzero(e);rng=np.random.default_rng(seed)
    hide=np.zeros(1089,bool);hide[rng.choice(cells,max(1,round(.3*len(cells))),replace=False)]=True
    mask=torch.from_numpy(hide[None]).to(b['e_cell'].device)
    with torch.inference_mode():
        out=model(b);hidden=model(b,m_content=mask)
        h=model.decode_scene(out['scene'],b['cell_index'],b['pos'])
        hm=model.decode_scene(hidden['scene'],b['cell_index'],b['pos'])
        cosine=F.cosine_similarity(model.sd_aligned(h),b['aligned'],dim=-1)[0].cpu().numpy()
        masked=F.cosine_similarity(model.sd_aligned(hm),b['aligned'],dim=-1)[0].cpu().numpy()
        content=F.cosine_similarity(model.cd_aligned(out['content']),b['aligned'],dim=-1)[0].cpu().numpy()
        depth=model.sd_geometry(h)[0,:,0].cpu().numpy()
        ld=b['logd'][0].cpu().numpy();tier=b['tier'][0].cpu().numpy();valid=e & np.isfinite(ld)
        mse=float(np.mean((depth[valid]-ld[valid])**2)) if valid.any() else None
        perm=np.arange(1089);perm[cells]=rng.permutation(cells)
        perm=torch.from_numpy(perm).to(b['e_cell'].device)
        changed=dict(b,aligned=b['aligned'][:,perm],atom_ids=b['atom_ids'][:,perm],atom_act=b['atom_act'][:,perm])
        shuffled=model(changed)
        distance=float(torch.linalg.vector_norm(shuffled['scene']-out['scene']))
        # A point in the 33x33 field is a cell, not a named object or causal attribution.
        maps=dict(scene_cosine=map_values(cosine,e),content_cosine=map_values(content,e),masked_cosine=map_values(masked,hide),
                  depth_log=map_values(depth,valid),depth_error=map_values(np.abs(depth-ld),valid))
        for k,attention in enumerate(out['slot_attention'][0].cpu().numpy()):maps['slot'+str(k)]=map_values(attention,e)
        features=dict(content=out['content'][0].cpu().numpy(),arrangement=out['cells'][0].cpu().numpy(),scene=out['scene'][0].cpu().numpy())
        metrics=dict(scene_cosine=float(cosine[e].mean()),content_cosine=float(content[e].mean()),masked_scene_cosine=float(masked[hide].mean()),
                     observed_same_hidden_cells=float(cosine[hide].mean()),log_depth_mse=mse,depth_cells=int(valid.sum()),qualified_depth_cells=int((valid&(tier<=1)).sum()),
                     content_reassignment_scene_l2=distance)
    return dict(maps=maps,metrics=metrics,hidden_cells=hide.tolist()),features


def main(r):
    r=Path(r).resolve();request=read(r/'request.json');total=len(request['images'])
    with (r/'worker.lock').open('a') as lock,(ROOT/'gpu.lock').open('a') as gpu_lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (r/'result.json').exists():return
        fcntl.flock(gpu_lock,fcntl.LOCK_EX)
        wait_gpu(r);progress(r,'loading','Verifying and loading the frozen image processors',completed=0,total=total)
        binding=verify_runtime()
        inspector_sources={str(p.relative_to(REPO)):sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from teacher_engine import load_assets
        engine=load_assets(ROOT/'assets',expected_gpu='RTX 5090',cpu_workers=4,cache_root=ROOT/'cache',assets_receipt=ROOT/'assets_verified.json')
        # Import the sealed student first: the adapter reuses these original module instances.
        source=FIT/'source/place_model'
        sys.path[:0]=[str(source/'eval3'),str(source),str(FIT/'tools')]
        import train3 as t3
        import model as M
        M.set_grid(33)
        import teacher_adapter
        images=[]
        for meta in request['images']:
            i=meta['id'];progress(r,'extracting',f'Preparing image {i+1} of {total}: {meta["name"]}',completed=i,total=total)
            tensor_path=r/f'{i}-tensors.npz';receipt=r/f'{i}-teacher.json'
            pixels=np.ascontiguousarray(np.asarray(Image.open(r/f'{i}.png').convert('RGB')).transpose(2,0,1))
            import hashlib
            pixelhash=hashlib.sha256(pixels.tobytes()).hexdigest()
            row=dict(observation_id='upload:'+request['id']+':'+str(i),pixel_sha256=pixelhash,generation='user_upload',source='user',
                     stored_hfov_deg=meta['fov'],stored_width=meta['width'],stored_height=meta['height'],fov_source='archive_manifest' if meta['fov'] else 'unavailable',metadata_json='{}',image_type='user',fov_variant=None)
            # Canonical crop is already stored, while camera geometry uses original dimensions.
            rec=engine.batch(pixels[None],[row],check_hooks=True)[0]
            item=dict(id=i,name=meta['name'],pixel_sha256=pixelhash,status=rec['status'],exterior_cells8=int(rec['E'].sum()),
                      excluded_cells8=int(rec['C'].sum()),uncertain_cells8=int(rec['U'].sum()),mask8=np.where(rec['E'],0,np.where(rec['C'],1,2)).tolist(),
                      crop=meta['crop_box'],geometry='relative / field of view unknown' if meta['fov'] is None else 'field of view supplied; estimated depth')
            save(receipt,{k:v for k,v in rec.items() if not isinstance(v,np.ndarray)})
            if rec['status']=='measured':
                T=teacher_adapter.one_tensors(rec,row,i)
                np.savez_compressed(tensor_path,**T)
                item['support']=T['e_cell'][0].tolist();item['teacher_depth_log']=map_values(T['logd'][0],T['e_cell'][0])
            else:item['reason']='The original exterior-mask rule does not admit this crop. No model representation is fabricated.'
            images.append(item)
        engine.close();del engine;gc.collect();torch.cuda.empty_cache()
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
        ck=torch.load(MODEL,map_location='cpu',weights_only=False)
        vocab=t3.TR.VocabMap(np.asarray(ck['vocab_atoms'])[None],np.ones(1,bool))
        bank={}
        for label in ('trained','untrained'):
            torch.manual_seed(ck['cfg']['seed']);model=t3.build_model(vocab.size-1,ck['cfg'],'cuda').eval()
            if label=='trained':model.load_state_dict(ck['state'])
            for item in images:
                if item['status']!='measured':continue
                i=item['id'];progress(r,'analyzing',f'Inspecting image {i+1} of {total} · {label} model',completed=i,total=total)
                with np.load(r/f'{i}-tensors.npz',allow_pickle=False) as z:T={k:z[k] for k in z.files}
                b=t3.TR.batch_tensors(T,np.array([0]),vocab,'cuda')
                result,features=analyze(model,b,20261014)
                item.setdefault('models',{})[label]=result
                bank.setdefault(i,dict(support=T['e_cell'][0],input=b['aligned'][0].cpu().numpy()))
                bank[i].update({label+'_'+k:v for k,v in features.items()})
            del model;gc.collect();torch.cuda.empty_cache()
        for i,features in bank.items():np.savez_compressed(r/f'{i}-features.npz',**features)
        assert sha(MODEL)==MODEL_SHA
        result=dict(id=request['id'],images=images,model=dict(name='Biel v3',sha256=MODEL_SHA,best_epoch=53,training_rows=178684,grid=33),
                    method=dict(crop='EXIF orientation, shortest edge resized to 518, centre crop 518×518',mask='Original E≥8 and U≤8 eligibility; native-cell support≥0.5',
                                hidden='30% of admitted content cells, fixed seed 20261014; position and geometry remain available',comparison='Same architecture and seed at initialization',
                                patch_similarity='Cosine between actual cell representations; not a calibrated probability or human similarity score',
                                slots='Learned pooling weights, not object masks or causal explanations'),
                    provenance=dict(runtime=binding,inspector_sources=inspector_sources,checkpoint=MODEL_SHA,torch=torch.__version__,device=torch.cuda.get_device_name(),outer_test_rows_read=0),
                    completed=time.time(),elapsed_seconds=time.time()-request['created'])
        save(r/'result.json',result);progress(r,'complete','Ready to inspect',completed=total,total=total)

if __name__=='__main__':
    r=Path(sys.argv[1])
    try:main(r)
    except Exception as exc:
        save(r/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        progress(r,'failed',str(exc));raise
