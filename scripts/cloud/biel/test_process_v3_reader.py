"""Focused parity, ordering and failure checks; run through the memory gate."""
from copy import deepcopy
from pathlib import Path
import multiprocessing as mp
import numpy as np
import pytest
import torch

import train_v3_cloud as C
from process_v3_reader import ProcessPrefetcher
from test_v3_cloud import case, SOURCE


def test_order_partial_and_rng(case, tmp_path):
    t3, T, tr, va, cfg = case
    # Exercise read-only reopening as well as small in-memory fields.
    for key in ['atom_ids_raw', 'al_q', 'part_raw_q', 'camera']:
        p=tmp_path/(key+'.npy'); np.save(p,T[key]); T[key]=np.load(p,mmap_mode='r')
    vocab=t3.TR.VocabMap(T['atom_ids_raw'][tr],T['e_cell'][tr])
    batches=[np.array([4,0]),np.array([3,1]),np.array([2])]
    expected=[t3.D3.batch_numpy(T,ii,vocab) for ii in batches]
    before=torch.get_rng_state().clone(); children={c.pid for c in mp.active_children()}
    pf=ProcessPrefetcher(T,vocab,2,2,data3=t3.D3,source=SOURCE)
    try:
        for _ in range(2):
            for want,got in zip(expected,pf.batches(batches),strict=True):
                assert got.keys()==want.keys()
                for k in want: np.testing.assert_array_equal(want[k],got[k],err_msg=k)
        stream=pf.batches(batches)
        next(stream)
        stream.close()
        assert not pf.closed
        for want,got in zip(expected,pf.batches(batches),strict=True):
            for k in want: np.testing.assert_array_equal(want[k],got[k],err_msg=k)
    finally: pf.close()
    assert torch.equal(before,torch.get_rng_state())
    assert {c.pid for c in mp.active_children()} <= children
    assert not pf.slots


def test_optimizer_update_exact(case):
    t3,T,tr,va,cfg=case
    vocab=t3.TR.VocabMap(T['atom_ids_raw'][tr],T['e_cell'][tr])
    ids=[np.array([0,1]),np.array([2,3]),np.array([4])]
    models=[]; losses=[]; states=[]
    for mode in ['thread','process']:
        torch.manual_seed(91); model=t3.build_model(vocab.size-1,cfg,torch.device('cpu'))
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        rng=np.random.default_rng(91)
        reader=(C.ThreadPrefetcher(T,vocab,2,2,data3=t3.D3) if mode=='thread' else
                ProcessPrefetcher(T,vocab,2,2,data3=t3.D3,source=SOURCE))
        observed=[]
        try:
            for k,bn in enumerate(reader.batches(ids)):
                b=t3.D3.to_device(bn,torch.device('cpu')); b['use_attention']=cfg['use_attention']
                mc,mp_,mg,_=t3.TR.sample_masks(b,cfg['mask_rate'],np.array(cfg['scheme_probs']),rng)
                terms=t3.losses3(model,model(b,mc,mp_,mg),b,mc,mp_,mg,t3.batch_gen(91,0,k,False),
                    cfg['preserve_cells'],cfg['local_content_cells'],cfg['scene_queries'])
                loss=sum(terms.values()); observed.append(float(loss.detach()))
                opt.zero_grad();loss.backward();C.clip_isolated(model);opt.step()
        finally: reader.close()
        models.append(model.state_dict());losses.append(observed);states.append(deepcopy(opt.state_dict()))
    assert losses[0]==losses[1]
    for k in models[0]: assert torch.equal(models[0][k],models[1][k]),k
    for i,s in states[0]['state'].items():
        for k,x in s.items(): assert torch.equal(x,states[1]['state'][i][k])


def test_worker_error_and_close(case):
    t3,T,tr,va,cfg=case; T['tier'][0,0]=9
    vocab=t3.TR.VocabMap(T['atom_ids_raw'][tr],T['e_cell'][tr])
    pf=ProcessPrefetcher(T,vocab,2,2,data3=t3.D3,source=SOURCE)
    try:
        with pytest.raises(RuntimeError,match='out of range'):
            list(pf.batches([np.array([1,2]),np.array([0,3])]))
    finally: pf.close()
    assert pf.closed and not pf.slots
