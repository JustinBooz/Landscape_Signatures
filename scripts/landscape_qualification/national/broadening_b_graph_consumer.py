"""Use the already-qualified saved-graph adapter on five new perspective rows."""
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from graph_from_saved_measurements import graph_from_saved_measurements

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_B_20261230')


def read_bound(record):
    data=Path(record['path']).read_bytes()
    assert len(data)==record['bytes']
    assert hashlib.sha256(data).hexdigest()==record['sha256']
    return data


def main():
    import io
    start=time.monotonic();cpu=time.process_time()
    source=ROOT/'perspective_teacher_remaining12/receipt.json'
    data=source.read_bytes(); receipt=json.loads(data)
    out=ROOT/'graph_consumption';out.mkdir(exist_ok=True)
    rows=[];read_bytes=len(data)
    for yaw in [90,180,270]:
        for i,row in enumerate(receipt[f'yaw{yaw:03d}']['rows']):
            if row['status']!='measured':continue
            raw=read_bound(row['arrays']);read_bytes+=len(raw)
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                arrays={k:z[k] for k in z.files}
            raw=read_bound(row['scalars']);read_bytes+=len(raw)
            meta=json.loads(raw);t=time.monotonic()
            graph=graph_from_saved_measurements(arrays,meta)
            path=out/f'yaw{yaw:03d}_q{i}.json'
            encoded=(json.dumps(graph,indent=2,allow_nan=False)+'\n').encode()
            path.write_bytes(encoded)
            rows.append({'yaw':yaw,'capture_index':i,'teacher_arrays':row['arrays'],
                         'teacher_scalars':row['scalars'],
                         'wall_seconds':time.monotonic()-t,'graph_status':graph['graph_status'],
                         'output':{'path':str(path),'bytes':len(encoded),'sha256':hashlib.sha256(encoded).hexdigest()}})
    assert len(rows)==5 and all(x['graph_status']=='measured_public_graph' for x in rows)
    report={'status':'complete_saved_consumer_extension','rows':rows,
            'producer_receipt_sha256':hashlib.sha256(data).hexdigest(),
            'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,
            'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'read_bytes':read_bytes,'output_bytes':sum(x['output']['bytes'] for x in rows),
            'limits':['Frozen previously qualified graph adapter reused; no new model or text associations.',
                      'Perspective component/part relationships; no cross-seam/world-coordinate graph or depth truth.']}
    (out/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':
    main()
