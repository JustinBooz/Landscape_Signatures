"""Tiny import/arithmetic check in the pinned teacher environment, without CUDA."""
import argparse
from pathlib import Path
import numpy as np
import torch
import teacher_engine
import teacher_batches
from teacher_core import mask_from_codes,reduce_attention
from pixels import decoder_identity
from common import sha,save_json


def check(out):
    ids=np.zeros((1,64,1),np.int32);values=np.ones_like(ids,dtype=np.float16)
    mask=mask_from_codes(ids,values,np.array([0],np.uint8),np.ones((1,64),bool))
    assert mask['E'].all() and mask['eligible'][0]
    q=torch.zeros((2,9,4));labels=np.array([0,0,1,1])
    attention=reduce_attention(q,q,.5,labels,parts=2,query_chunk=3)
    torch.testing.assert_close(attention['pp_heads'],torch.full((2,2,2),.5))
    assert not torch.cuda.is_initialized()
    names=('teacher_core.py','teacher_engine.py','teacher_batches.py','pixels.py','teacher_cpu_check.py')
    rec=dict(status='passed',imports=['teacher_engine','teacher_batches','teacher_core','pixels'],
        cuda_initialized=False,torch=torch.__version__,numpy=np.__version__,decoder=decoder_identity(),
        scope='worker imports and tiny CPU mask/attention operations only',
        code={n:sha(Path(__file__).with_name(n)) for n in names})
    save_json(out,rec);print('teacher runtime CPU check passed; CUDA uninitialized')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    check(ap.parse_args().out)
