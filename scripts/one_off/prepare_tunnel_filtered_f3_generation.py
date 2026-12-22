#!/usr/bin/env python3
"""Archive interrupted pre-tunnel F3 inputs before clean corrected preparation."""
import json,os
from pathlib import Path
from f3_landscape_anchor import OUT,GP,sha,save_receipt

def main():
    new=GP/'outputs_v2_vitl_tunnel_filtered_20260924/complete.json'
    r=json.loads(new.read_text());assert r['complete'] and r['sampled_exact']==257
    archive=OUT/'pre_tunnel_generation';archive.mkdir(exist_ok=True)
    marker=archive/'archive.json'
    if marker.exists():
        assert not (OUT/'prepared.json').exists() or json.loads((OUT/'prepared.json').read_text()).get('tunnel_filter')
        return
    old=OUT/'prepared.json'
    if not old.exists():old=archive/'prepared.json'
    assert old.exists()
    receipt=json.loads(old.read_text());assert 'tunnel_filter' not in receipt
    for name,h in receipt['products'].items():
        p=OUT/name if (OUT/name).exists() else archive/name
        assert p.exists() and sha(p)==h,name
    files=['prepared.json','input_audit.json',*receipt['products'].keys()]
    for name in files:
        p=OUT/name
        q=archive/name;q.parent.mkdir(exist_ok=True,parents=True)
        if p.exists():
            assert not q.exists();os.replace(p,q)
        else:assert q.exists(),name
    axisdir=archive/'partial_iso_axes';axisdir.mkdir(exist_ok=True)
    partial={}
    for name in ['iso_axes.npz','aim_v2_axes.npz','vjepa2_v2_axes.npz']:
        p=OUT/'iso'/name
        q=axisdir/name
        if p.exists():
            partial[name]=sha(p);assert not q.exists();os.replace(p,q)
        elif q.exists():partial[name]=sha(q)
    assert not (OUT/'iso/complete.json').exists()
    save_receipt(marker,dict(complete=True,old_prepared_sha256=sha(archive/'prepared.json'),
        old_products=receipt['products'],partial_axes=partial,new_reconstruction_sha256=sha(new),
        scope='Moves only old gathered F3 inputs and unfinished axes; old photographs/reports remain labelled provisional.'))
if __name__=='__main__':main()
