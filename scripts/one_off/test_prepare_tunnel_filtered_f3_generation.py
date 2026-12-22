#!/usr/bin/env python3
"""Fixture for preserving interrupted old-F3 inputs before corrected refit."""
import json,tempfile
from pathlib import Path
import prepare_tunnel_filtered_f3_generation as M

def main():
    original=M.OUT,M.GP
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);M.GP=root;M.OUT=root/'fit';(M.OUT/'iso').mkdir(parents=True)
            new=root/'outputs_v2_vitl_tunnel_filtered_20260924';new.mkdir()
            (new/'complete.json').write_text(json.dumps(dict(complete=True,sampled_exact=257)))
            (M.OUT/'iso.npy').write_bytes(b'old-view')
            (M.OUT/'alignment.parquet').write_bytes(b'old-ids')
            (M.OUT/'input_audit.json').write_text('{}')
            (M.OUT/'iso/iso_axes.npz').write_bytes(b'partial-axis')
            (M.OUT/'prepared.json').write_text(json.dumps(dict(complete=True,products={
                'iso.npy':M.sha(M.OUT/'iso.npy'),'alignment.parquet':M.sha(M.OUT/'alignment.parquet')})))
            arc=M.OUT/'pre_tunnel_generation';arc.mkdir()
            # Simulate interruption immediately after moving the preparation receipt.
            (M.OUT/'prepared.json').replace(arc/'prepared.json')
            M.main();M.main()
            assert (arc/'iso.npy').read_bytes()==b'old-view' and (arc/'partial_iso_axes/iso_axes.npz').read_bytes()==b'partial-axis'
            assert not (M.OUT/'prepared.json').exists() and not (M.OUT/'iso/iso_axes.npz').exists()
    finally:M.OUT,M.GP=original
    print('Old-F3 preservation fixture PASS')
if __name__=='__main__':main()
