"""Exercise receipt, generation and row-count guards with weighted moments."""
import json
import tempfile
from pathlib import Path
import numpy as np
import f3_landscape_coverage as C

def main():
    with tempfile.TemporaryDirectory() as tmp:
        C.ROOT=Path(tmp);C.BASE=C.ROOT/'fit';d=C.BASE/'iso';d.mkdir(parents=True)
        root=C.ROOT/'graph_pipeline/outputs_v2_vitl_iso/explanatory_axes_20260924'
        (root/'input').mkdir(parents=True)
        source=C.ROOT/'source';source.write_bytes(b'fixture')
        prep=C.BASE/'prepared.json';prep.write_text('{}')
        np.savez(d/'iso_axes.npz',basis=np.eye(3)[:,:2],mean=np.zeros(3))
        (d/'discovery_report.json').write_text('{"K":1}')
        (d/'complete.json').write_text(json.dumps(dict(complete=True,prepared_sha256=C.sha(prep),products={p.name:C.sha(p) for p in d.iterdir()})))
        rng=np.random.default_rng(24);arr=dict(cursor=np.array(80))
        for i in range(4):
            m=C.Moments(3);m.update(rng.normal(size=(20,3)),np.ones(20));arr.update(m.arrays(f'f{i}_'))
        mp=root/'moments.npz';np.savez(mp,**arr)
        bundle=root/'input/bundle.json'
        bundle.write_text(json.dumps(dict(source=dict(path=str(source)),source_identity=C.identity(source),n_selected=80,split_counts=[20]*4,weighting='scene',provenance={})))
        (root/'stats.done.json').write_text(json.dumps(dict(bundle=dict(sha256=C.sha(bundle)),products={str(mp):dict(sha256=C.sha(mp))})))
        C.run('iso');r=json.loads((d/'coverage/complete.json').read_text())
        assert len(r['records'])==15 and r['population_rows']==80
        source.write_bytes(b'changed')
        try:C.run('iso')
        except AssertionError:pass
        else:raise AssertionError('Changed source accepted')
    print('PASS: end-to-end receipt adapter, populations, changed-source refusal')

if __name__=='__main__':main()
