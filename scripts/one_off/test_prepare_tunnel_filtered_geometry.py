#!/usr/bin/env python3
"""Fixture for separate corrected-geometry source and identity wiring."""
import json,tempfile
from pathlib import Path
import numpy as np
import prepare_tunnel_filtered_geometry as M

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
def main():
    old=M.SOURCE,M.OLD,M.OUT,M.N,M.D
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);M.SOURCE=root/'source';M.OLD=root/'old';M.OUT=root/'new';M.N=4;M.D=2
            M.SOURCE.mkdir();(M.OLD/'reconstruction').mkdir(parents=True)
            mm=np.memmap(M.SOURCE/'iso_embeddings_normed.mmap',mode='w+',dtype=np.float16,shape=(4,2));mm[:]=1;mm.flush();del mm
            put(M.SOURCE/'contract.json',{'test':True})
            put(M.SOURCE/'complete.json',dict(complete=True,rows=4,parts=2028,sampled_exact=257,contract_sha256=M.sha(M.SOURCE/'contract.json')))
            put(M.OLD/'reconstruction/attestation.json',dict(ok=True,coverage_ok=True,contiguity_ok=True,uid_ok=True,covered=4))
            (M.OLD/'manifest.parquet').write_bytes(b'manifest');(M.OLD/'geodata_enriched.parquet').write_bytes(b'geodata')
            M.main();M.main()
            assert (M.OUT/'embeddings_normed.mmap').resolve()==(M.SOURCE/'iso_embeddings_normed.mmap').resolve()
            assert json.loads((M.OUT/'V2_ALIGNMENT_ATTESTED.marker').read_text())['variant']=='vitl_tunnel_v2'
            (M.OUT/'manifest.parquet').unlink();(M.OUT/'manifest.parquet').write_bytes(b'wrong')
            try:M.main()
            except AssertionError:pass
            else:raise AssertionError('Existing conflicting manifest accepted')
    finally:M.SOURCE,M.OLD,M.OUT,M.N,M.D=old
    print('Separate-variant geometry fixture PASS')
if __name__=='__main__':main()
