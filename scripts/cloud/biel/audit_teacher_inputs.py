"""Read-only real-data oracle: national sparse codes reproduce stored Biel masks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import save_json,sha
from teacher_core import MASK_ROLES,mask_from_codes


def run(repo,root):
    frame=pd.read_parquet(root/'candidates.parquet')
    frame=frame[frame.generation.eq('native_corpus')].sort_values('observation_id')
    selected=frame.groupby('source',sort=True).head(2)
    flat=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
    layout=json.loads((flat/'layout.json').read_text())
    ptr=np.load(flat/'indptr.npy',mmap_mode='r')
    ids=np.memmap(flat/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(flat/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    role_path=repo/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
    roles=pd.read_parquet(role_path).sort_values('atom')
    rr=np.array([MASK_ROLES.index(r) for r in roles.corrected_role],np.uint8)
    evidence=repo/'graph_pipeline/outputs_v2_vitl_exterior_part_evidence_20260925/parts'
    records=[]
    for row in selected.itertuples():
        gi=int(row.global_index);lens=np.diff(ptr[gi*64:gi*64+65]);cap=int(lens.max())
        ix=np.full((1,64,cap),-1,np.int32);acts=np.zeros((1,64,cap),np.float16)
        for c in range(64):
            lo,hi=map(int,ptr[gi*64+c:gi*64+c+2]);ix[0,c,:hi-lo]=ids[lo:hi];acts[0,c,:hi-lo]=val[lo:hi].view(np.float16)
        stored=np.load(evidence/f'{row.stem}.scores.npy',mmap_mode='r')[int(row.row_index_in_file)]
        result=mask_from_codes(ix,acts,rr,np.isfinite(stored[:,0])[None,:])
        np.testing.assert_array_equal(result['scores'][0],stored)
        bit=sum(1<<int(j) for j in np.flatnonzero(result['E'][0]))
        assert bit==int(row.historical_E_bits_hex,16)
        assert bool(result['eligible'][0])==bool(row.historical_mask_eligible)
        records.append(dict(global_index=gi,source=row.source,observation_id=row.observation_id,
            code_sha256=hashlib.sha256(ix.tobytes()+acts.tobytes()).hexdigest(),
            cells=64,score_equal=True,mask_equal=True,eligibility_equal=True))
    save_json(root/'real_mask_oracle.json',dict(status='passed',rows=len(records),cells=64*len(records),records=records,
        binding=dict(candidates=sha(root/'candidates.parquet'),roles=sha(role_path),layout=sha(flat/'layout.json'),
        core=sha(Path(__file__).with_name('teacher_core.py')),oracle=sha(Path(__file__))),
        scope='code-to-score/mask parity only; new-image encoder and H100 parity not tested'))
    print(f'real mask oracle PASS: {len(records)} photographs, {len(records)*64} cells',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);a=ap.parse_args();run(a.repo,a.root)
