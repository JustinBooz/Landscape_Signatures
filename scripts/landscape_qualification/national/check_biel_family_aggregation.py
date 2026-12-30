"""Independent selected-row face aggregation check; no original-source reads."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/family_map')


def run():
    start=time.monotonic()
    selected={0,1,17,101,600,2599}
    attention=np.load(ROOT/'full/attention_moments.npy',mmap_mode='r')
    support=np.load(ROOT/'full/support_moments.npy',mmap_mode='r')
    errors={}
    with (ROOT/'full/local.jsonl').open() as stream:
        for i,line in enumerate(stream):
            if i not in selected:continue
            row=json.loads(line);assert row['parent_index']==i
            face_values=[];support_values=[]
            for face in row['face_local']:
                face_values.append([np.array(layer['cls_part_distributed_moments_real'])+
                                    1j*np.array(layer['cls_part_distributed_moments_imag'])
                                    for layer in face['layers']])
                support_values.append(np.array(face['attention_support_moments_real'])+
                                      1j*np.array(face['attention_support_moments_imag']))
            # Explicit sum/divide gives a separate aggregation path.
            expected=sum(face_values[j] if isinstance(face_values[j],np.ndarray)
                         else np.asarray(face_values[j]) for j in range(4))/4
            expected_support=sum(support_values)
            ea=float(np.max(abs(expected-attention[i])))
            es=float(np.max(abs(expected_support-support[i])))
            assert ea<2e-12 and es<2e-12
            errors[str(i)]=dict(attention_max_abs=ea,support_max_abs=es)
    assert len(errors)==len(selected)
    result=dict(status='pass',rows=errors,source='full/local.jsonl retained per-face coefficients',
                distinction='Atlas.local is slimmed; full source JSONL retains face coefficients',
                seconds=time.monotonic()-start,logical_metadata_bytes=(ROOT/'full/local.jsonl').stat().st_size,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'query_check/aggregation_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':run()
