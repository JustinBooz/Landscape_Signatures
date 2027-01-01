"""One sequential original-fit h pass for preregistered solver RHS columns."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import numpy as np


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'receipt.json').exists(): raise RuntimeError('staging already complete')
    t=time.monotonic(); stat=a.source.stat(); src=np.load(a.source,mmap_mode='r')
    columns=np.r_[0,512,1024,1536,np.arange(2048,2112)]
    if src.shape!=(6707421,2112) or src.dtype!=np.float32: raise ValueError('unexpected h binding')
    out=np.lib.format.open_memmap(a.out/'h68.npy',mode='w+',dtype=src.dtype,shape=(len(src),len(columns)))
    digest=hashlib.sha256()
    for start in range(0,len(src),32768):
        stop=min(start+32768,len(src))
        block=np.array(src[start:stop],copy=True) # deliberate single row-contiguous read
        selected=np.ascontiguousarray(block[:,columns]); out[start:stop]=selected
        digest.update(selected.tobytes())
        if start%(32768*32)==0: print(json.dumps(dict(rows=stop,seconds=time.monotonic()-t)),flush=True)
    out.flush(); now=a.source.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(now.st_size,now.st_mtime_ns): raise ValueError('h source changed')
    receipt=dict(status='complete',source=str(a.source),source_size=stat.st_size,source_mtime_ns=stat.st_mtime_ns,
                 columns=columns.tolist(),shape=list(out.shape),dtype=str(out.dtype),
                 selected_payload_sha256=digest.hexdigest(),source_payload_logical_read_bytes=src.nbytes,
                 output_bytes=(a.out/'h68.npy').stat().st_size,wall_seconds=time.monotonic()-t,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 use='original fit numerical readiness only; no held-out access')
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__': main()
