"""Independent CPU/API check of a finished inspector batch; no corpus or test reads."""
import os,sys,json,time
sys.dont_write_bytecode=True
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from config import ROOT,FIT,MODEL,MODEL_SHA,REPO
from storage import read,save,sha

def verify(uid):
    import requests
    r=ROOT/'runs'/uid;data=read(r/'result.json');torch.set_num_threads(1)
    assert sha(MODEL)==MODEL_SHA==data['model']['sha256']
    assert data['provenance']['outer_test_rows_read']==0
    for name,h in read(FIT/'source_manifest.json')['files'].items():assert sha(FIT/name)==h
    source=FIT/'source/place_model';sys.path[:0]=[str(source/'eval3'),str(source)]
    import train3 as t3
    import model as M
    M.set_grid(33)
    ck=torch.load(MODEL,map_location='cpu',weights_only=False)
    vocab=t3.TR.VocabMap(np.asarray(ck['vocab_atoms'])[None],np.ones(1,bool))
    checks=[]
    for label in ['trained','untrained']:
        torch.manual_seed(ck['cfg']['seed']);model=t3.build_model(vocab.size-1,ck['cfg'],'cpu').eval()
        if label=='trained':model.load_state_dict(ck['state'])
        for item in data['images']:
            if item['status']!='measured':continue
            i=item['id'];T=dict(np.load(r/f'{i}-tensors.npz',allow_pickle=False));b=t3.TR.batch_tensors(T,np.array([0]),vocab,'cpu')
            stored=dict(np.load(r/f'{i}-features.npz',allow_pickle=False));e=T['e_cell'][0]
            assert e.shape==(1089,) and np.array_equal(e,item['support'])
            assert np.array_equal(stored['input'],b['aligned'][0].numpy())
            mask=np.array(item['models'][label]['hidden_cells'],bool)
            assert not (mask&~e).any() and mask.sum()==max(1,round(.3*e.sum()))
            assert item['models']['trained']['hidden_cells']==item['models']['untrained']['hidden_cells']
            with torch.inference_mode():
                out=model(b);hidden=model(b,m_content=torch.from_numpy(mask[None]))
                h=model.decode_scene(out['scene'],b['cell_index'],b['pos']);hm=model.decode_scene(hidden['scene'],b['cell_index'],b['pos'])
                expected={'content_cosine':torch.nn.functional.cosine_similarity(model.cd_aligned(out['content']),b['aligned'],dim=-1)[0].numpy(),
                          'scene_cosine':torch.nn.functional.cosine_similarity(model.sd_aligned(h),b['aligned'],dim=-1)[0].numpy(),
                          'masked_cosine':torch.nn.functional.cosine_similarity(model.sd_aligned(hm),b['aligned'],dim=-1)[0].numpy()}
                max_error=0.
                for key,v in expected.items():
                    support=mask if key=='masked_cosine' else e
                    actual=np.array([np.nan if x is None else x for x in item['models'][label]['maps'][key]])
                    assert np.isnan(actual[~support]).all()
                    error=float(np.max(np.abs(actual[support]-v[support])));assert error<2e-4,(label,i,key,error);max_error=max(error,max_error)
                for key,v in [('content',out['content'][0]),('arrangement',out['cells'][0]),('scene',out['scene'][0])]:
                    actual=stored[label+'_'+key];assert np.isfinite(actual).all()
                    np.testing.assert_allclose(actual,v.numpy(),rtol=1e-4,atol=2e-4)
                for k in range(4):
                    attention=np.array([0 if x is None else x for x in item['models'][label]['maps']['slot'+str(k)]])
                    assert abs(attention.sum()-1)<1e-5
                cell=int(np.flatnonzero(e)[len(np.flatnonzero(e))//2]);endpoint=f'http://127.0.0.1:8874/api/runs/{uid}/similarity'
                response=requests.get(endpoint,params=dict(source=i,target=i,cell=cell,model=label,space='content'));response.raise_for_status();response=response.json()
                q=stored[label+'_content'][cell].astype(float);v=stored[label+'_content'].astype(float)
                values=(v@q)/(np.linalg.norm(v,axis=1)*np.linalg.norm(q)+1e-12)
                np.testing.assert_allclose(np.array([x for x in response['values'] if x is not None]),values[e],rtol=1e-9)
                assert response['top'][0]['cosine']>0.99999
            checks.append(dict(image=i,model=label,max_cpu_gpu_cosine_error=max_error,retained_cells=int(e.sum()),hidden_cells=int(mask.sum())))
        del model
    result=dict(status='passed',run=uid,checks=checks,model_sha256=MODEL_SHA,fit_source_files_verified=130,torch_cpu=torch.__version__,outer_test_rows_read=0,
                tolerance='CPU/GPU cosine absolute error <2e-4; feature rtol1e-4 atol2e-4',
                inspector_sources={str(p.relative_to(REPO)):sha(p) for d in [REPO/'scripts/biel_inspector',REPO/'webapp_v2/biel-inspector'] for p in d.iterdir() if p.is_file()},
                scope='Engineering verification of supplied batch, not a generalization measurement',verified=time.time())
    save(ROOT/'engineering/verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':verify(sys.argv[1])
