#!/usr/bin/env python3
"""Attest a separate geometry variant for the tunnel-filtered ViT-L carrier."""
import json,os
from pathlib import Path
from f3_landscape_anchor import sha,identity,save_receipt,ROOT,GP

SOURCE=GP/'outputs_v2_vitl_tunnel_filtered_20260924'
OLD=GP/'outputs_v2_vitl_iso'
OUT=GP/'outputs_v2_vitl_tunnel'
SPEC=ROOT/'v2/tunnel_atom_filter_amendment_20260924.md'
N,D=16576564,1024

def main():
    rec=SOURCE/'complete.json';r=json.loads(rec.read_text())
    assert r['complete'] and r['rows']==N and r['parts']==2028 and r['sampled_exact']==257
    assert r['contract_sha256']==sha(SOURCE/'contract.json')
    old=json.loads((OLD/'reconstruction/attestation.json').read_text())
    assert old['ok'] and old['coverage_ok'] and old['contiguity_ok'] and old['uid_ok'] and old['covered']==N
    OUT.mkdir(exist_ok=True,parents=True)
    links={'embeddings_normed.mmap':SOURCE/'iso_embeddings_normed.mmap',
           'manifest.parquet':OLD/'manifest.parquet',
           'geodata_enriched.parquet':OLD/'geodata_enriched.parquet'}
    for name,src in links.items():
        assert src.exists()
        dst=OUT/name
        if dst.is_symlink():assert dst.resolve()==src.resolve(),name
        else:
            assert not dst.exists(),f'Existing non-symlink {dst}'
            dst.symlink_to(src)
    assert links['embeddings_normed.mmap'].stat().st_size==N*D*2
    shape=OUT/'embeddings_normed_shape.json'
    meta=dict(shape=[N,D],dtype='float16',complete=True,variant='vitl_tunnel_v2',
        source='mean-code ViT-L reconstruction excluding 293 supported tunnel-associated atoms plus capture/mixed atoms',
        reconstruction_receipt_sha256=sha(rec),source_identity=identity(links['embeddings_normed.mmap']))
    if shape.exists():assert json.loads(shape.read_text())==meta
    else:save_receipt(shape,meta)
    marker=OUT/'V2_ALIGNMENT_ATTESTED.marker'
    m=dict(schema='v2_alignment_attestation/v1',variant='vitl_tunnel_v2',arm='tunnel',
        rows_by='7B row (global_index)',rows=N,source_reconstruction=str(rec),
        source_reconstruction_sha256=sha(rec),prior_manifest_attestation=str(OLD/'reconstruction/attestation.json'),
        prior_manifest_attestation_sha256=sha(OLD/'reconstruction/attestation.json'),spec_sha256=sha(SPEC))
    if marker.exists():assert json.loads(marker.read_text())==m
    else:save_receipt(marker,m)
    print('Tunnel-filtered geometry input prepared:',N,'rows')
if __name__=='__main__':main()
