"""One-pass original segment-length conditioning inventory; no graph mutation."""
from __future__ import annotations
import json,os,resource,time
from pathlib import Path
import numpy as np

ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
SOURCE=ROOT/'national_network_conditioning_20261230/graph/segments.npy'
OUT=ROOT/'bodily_network_field_20270101/solver_revision/connections/segment_length.json'

def io():
    return {k:int(v) for line in Path('/proc/self/io').read_text().splitlines() for k,v in [line.split(':',1)]}

def main():
    start=time.monotonic();before=io()
    segments=np.load(SOURCE,mmap_mode='r',allow_pickle=False)
    if len(segments)!=17907903:raise RuntimeError('Original segment count changed')
    lengths=np.empty(len(segments),np.float64)
    for a in range(0,len(segments),500000):
        b=min(len(segments),a+500000)
        lengths[a:b]=segments[a:b]['length_m']
    finite=np.isfinite(lengths)
    pos=finite&(lengths>0)
    if not pos.all():raise RuntimeError('Nonpositive/nonfinite segment length; preserve for diagnosis')
    q=[0,.000001,.00001,.0001,.001,.01,.1,.5,.9,.99,1]
    after=io()
    report=dict(schema='bodily_segment_length_diagnosis/1',status='complete',
        segment_count=len(lengths),positive_finite_count=int(pos.sum()),
        min_positive_m=float(lengths.min()),max_m=float(lengths.max()),
        counts_below_m={str(t):int(np.count_nonzero(lengths<t)) for t in (.01,.1,1.,10.)},
        quantile_probabilities=q,quantiles_m=np.quantile(lengths,q).tolist(),
        source_bytes=SOURCE.stat().st_size,logical_read_upper_bytes=SOURCE.stat().st_size,
        process_io_delta={k:after[k]-before[k] for k in after.keys()&before.keys()},
        wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        interpretation='Original positive-length geometry retained. Descriptive lengths do not themselves diagnose solver failure or authorize deletion/coarsening.')
    tmp=Path(str(OUT)+'.tmp')
    if OUT.exists() or tmp.exists():raise RuntimeError('Output exists')
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');os.replace(tmp,OUT)
    print(json.dumps({k:report[k] for k in ('min_positive_m','max_m','counts_below_m','wall_seconds','peak_rss_kib')}))

if __name__=='__main__':main()
