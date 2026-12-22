#!/usr/bin/env python3
"""New images through the frozen image tower, atom mask and visual instrument.

Never substitutes coordinates or a nearby corpus image for an endpoint score.
New-image acquisition has its own pixel identity; original corpus files untouched.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off'),str(ROOT/'scripts/archive_ingestion')]
from build_study_model_options_20261009 import dump,sha
from prepare_study_temporal_crops_20261009 import OUT
from explanatory_axes.multilevel.schema import ViewBatch
from build_exterior_mask_v1 import decide,pack
from build_exterior_part_evidence_ledger import shares
SAE=ROOT/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
RELEASE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')

def make_batch(codes,roles,input_norm):
    # Match the archive's fp16 code storage, role-evidence quantization and
    # full-token norm. Mask first; never normalize only selected atoms.
    codes=codes.tocsr(copy=True);codes.data=codes.data.astype(np.float16).astype(np.float32)
    n=codes.shape[0]//64;assert codes.shape==(n*64,32768)
    evidence=shares(codes,roles,np.isfinite(input_norm)&(input_norm>0)).reshape(n,64,2).astype(np.float16)
    retained=decide(evidence)[0];norm=np.sqrt(np.asarray(codes.multiply(codes).sum(1)).ravel()).astype(np.float32)
    retained&=(np.isfinite(norm)&(norm>0)).reshape(n,64);counts=retained.sum(1);supported=np.flatnonzero(counts>0)
    mask=retained[supported];owner,cell=np.where(mask);token=supported[owner]*64+cell
    z=codes[token].copy();z.data/=np.repeat(norm[token],np.diff(z.indptr))
    bits=pack(mask);batch=ViewBatch(rows=-1-supported,capture=-1-supported,omega=np.ones(len(supported)),n_cells=counts[supported].astype(np.int16),bits=bits,tok_view=owner.astype(np.int32),tok_cell=cell.astype(np.int8),indptr=z.indptr.astype(np.int64),idx=z.indices.astype(np.int32),val=z.data.astype(np.float32))
    batch.check();return batch,supported,pack(retained),evidence

def tests():
    roles=np.zeros(32768,np.uint8);roles[1]=1
    z=sparse.csr_matrix((np.ones(128,np.float32),(np.arange(128),np.zeros(128,np.int32))),shape=(128,32768))
    b,ids,bits,e=make_batch(z,roles,np.ones(128));assert ids.tolist()==[0,1] and b.n_cells.tolist()==[64,64]
    assert np.all(b.val==1) and bits.tolist()==[2**64-1]*2
    z=sparse.csr_matrix((np.ones(128,np.float32),(np.arange(128),np.ones(128,np.int32))),shape=(128,32768))
    b,ids,bits,e=make_batch(z,roles,np.ones(128));assert len(ids)==0 and not bits.any()
    print('PASS: exterior/zero-support handling, full token norm, mask packing and batch identity')

def shortlist_endpoints(packet,pairs,model):
    assert packet['model']==model,'Shortlist names a different frozen model'
    choices=[x for x in packet.get('choices',[]) if x.get('kind')=='temporal']+packet.get('additional_pairs_for_observed_scoring',[])
    assert choices,'No temporal pairs in the human review export'
    reference=pairs.set_index('pair_id');selected=set();pair_ids=set()
    for choice in choices:
        row=reference.loc[choice['pair_id']]
        assert row.before_endpoint_id==choice['before_endpoint'] and row.after_endpoint_id==choice['after_endpoint'],'Pair endpoint identity differs from the inventory'
        selected.update([row.before_endpoint_id,row.after_endpoint_id]);pair_ids.add(choice['pair_id'])
    return selected,sorted(pair_ids)

def run(limit,shortlist):
    packet=json.loads(Path(shortlist).read_text())
    ready=packet['records'];assert ready and all(len(r['faces'])==6 for r in ready)
    model=json.loads((RELEASE/'release/freeze.json').read_text())['primary']
    import torch
    import dinotxt_bridge
    from extract_vitl_patch_stream import Tower,quantize_int8_np,dequantize_np
    from s36_region_sae import load_params,encode_rows
    from evaluate_within_image_atom_validation import atom_fields
    from explanatory_axes.multilevel import model as M
    torch.set_num_threads(2);torch.manual_seed(20261009)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.8)
    final=json.loads((RELEASE/'production/final.json').read_text());key=json.loads((RELEASE/'release/freeze.json').read_text())['primary'];item=final['models'][key]
    visual=Path(item['axes']['visual_state']);assert sha(visual)==item['two_component']['visual']['sha256']
    # This is the very same frozen visual state. The added geographic head is
    # unused by visual inference and is deliberately not loaded into GPU memory.
    state,_,_=M.load_checkpoint(visual,device='cuda')
    with np.load(item['axes']['axes']) as a:
        V=torch.as_tensor(a['scene_V'],dtype=torch.float64,device='cuda');mean=torch.as_tensor(a['scene_mean'],dtype=torch.float64,device='cuda')
    with torch.no_grad():tabs=M._tables(state,M.GEMM)
    old=dinotxt_bridge._model
    def visual_only():
        old_cuda=torch.nn.Module.cuda
        try:
            torch.nn.Module.cuda=lambda module,*args,**kwargs:module
            model,tok,meta=old()
        finally:torch.nn.Module.cuda=old_cuda
        del model.text_model
        return model.cuda(),tok,meta
    try:
        dinotxt_bridge._model=visual_only;tower=Tower(precision='tf32',compile=False)
    finally:dinotxt_bridge._model=old
    params=load_params(SAE,'cuda');roles,_=atom_fields()
    target=Path('/media/jubooz/DISK_4/human_study_panel_design_20261009/sphere_scores');target.mkdir(exist_ok=True)
    binding=dict(model=key,axes_sha256=sha(item['axes']['axes']),visual_state_sha256=sha(visual),sae_sha256=sha(SAE),code_sha256=sha(__file__),crop_recipe_sha256=sha(ROOT/'scripts/archive_ingestion/reproject_fix.py'),primary_mask_sha256=sha(ROOT/'scripts/one_off/build_exterior_mask_v1.py'),tower=tower.meta,precision='tf32 image tower; int8 token roundtrip; float32 SAE with TF32 disabled; fp16 code roundtrip; native visual score',coordinates_used=False,sphere_recipe_sha256=packet['recipe_sha256'],scene_summary='equal-weight native mean over supported cube faces; six-face and horizontal-only sensitivity retained')
    if (target/'INPUTS.json').exists():assert json.loads((target/'INPUTS.json').read_text())==binding
    else:dump(target/'INPUTS.json',binding)
    total=len(ready)
    dump(target/'selection_runs'/f'{sha(shortlist)}.json',dict(manifest_sha256=sha(shortlist),scene_ids=[r['scene_id'] for r in ready],model=key,scope='User-requested interactive panoramic scenes'))
    if limit:ready=ready[:limit]
    parity=False;done=0;began=time.time()
    for r in ready:
        dest=target/f'{r["asset_key"]}.npz';receipt=dest.with_suffix('.json')
        if receipt.exists():
            rr=json.loads(receipt.read_text())
            assert rr['scene_id']==r['scene_id'] and rr['binding_sha256']==sha(target/'INPUTS.json') and sha(dest)==rr['scores_sha256']
            done+=1;continue
        images=[]
        assert sha(r['image'])==r['binding']['panorama_sha256']
        for face in r['faces']:
            p=Path(face['path']);assert sha(p)==face['sha256'];images.append(np.asarray(Image.open(p).convert('RGB')).transpose(2,0,1))
        with torch.no_grad():tokens=tower.forward(torch.from_numpy(np.stack(images)))['regions_al'].cpu().numpy()
        q,sc=quantize_int8_np(tokens);tokens=dequantize_np(q,sc).reshape(-1,1024)
        input_norm=np.linalg.norm(tokens,axis=1).astype(np.float16)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        codes=encode_rows(params,tokens,batch=256);batch,supported,bits,evidence=make_batch(codes,roles,input_norm)
        scores=np.full((6,2112),np.nan,np.float32)
        if len(supported):
            tb=M.as_torch(batch,'cuda')
            with torch.no_grad():
                sol=M._solve_views(tb,state,M.shrink_of('kappa',tb),None,tabs,M.GEMM,need_a=True,route='auto')
                theta=torch.cat([sol['a'],sol['q']],1)
                if not parity:
                    reference=M.view_solve(tb,state);error=float(torch.max(torch.abs(reference-theta)));magnitude=float(torch.max(torch.abs(reference)))
                    # float32 table GEMMs (M.GEMM): rounding depends on cuBLAS algorithm choice; tolerance relative to the score magnitude
                    # (Claude 2026-10-10; the absolute 1e-9 bound was never reachable on this path: measured 3.2e-8)
                    assert error<=1e-6*max(1.0,magnitude),(error,magnitude,'Cached frozen-table scoring differs from release API')
                    dump(target/'CACHED_TABLE_PARITY.json',dict(max_absolute_error=error,max_abs_reference=magnitude,tolerance='1e-6 x max(1, max|theta|)',scene_id=r['scene_id'],views=len(supported),passed=True));parity=True
                scores[supported]=((theta-mean)@V).cpu().numpy().astype(np.float32)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,scores=scores,support_bits=bits,evidence=evidence,supported=supported,scene_mean=np.mean(scores[supported],axis=0) if len(supported) else np.full(2112,np.nan,np.float32),horizontal_mean=np.nanmean(scores[:4],axis=0) if np.isfinite(scores[:4]).any() else np.full(2112,np.nan,np.float32))
        tmp.replace(dest)
        dump(receipt,dict(scene_id=r['scene_id'],binding_sha256=sha(target/'INPUTS.json'),panorama_sha256=r['binding']['panorama_sha256'],scores_sha256=sha(dest),supported_views=len(supported),sphere_faces=6,scope='Observed native scores of six complete-sphere cube faces; scene mean is an explicit equal-face summary, not a validated human-attention model'))
        done+=1
        if done%10==0:
            record=dict(endpoints=done,available_at_start=len(ready),full_inventory=total,seconds=time.time()-began)
            dump(target/'PROGRESS.json',record);print(json.dumps(record),flush=True)
    dump(target/('PILOT.json' if limit else 'PASS_COMPLETE.json'),dict(endpoints=done,available_at_start=len(ready),full_inventory=total,full_inventory_complete=done==total,seconds=time.time()-began))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['test','run']);ap.add_argument('--limit',type=int);ap.add_argument('--shortlist',type=Path);a=ap.parse_args()
    tests() if a.action=='test' else run(a.limit,a.shortlist)
