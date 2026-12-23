"""Export an exact certified source NPZ to a new explicit destination (no deletion)."""
import argparse
import json
from pathlib import Path
from .sparse import DEFAULT_CERT, FlatBank, require, restore, sha_file

def export(stem,destination,certificate=DEFAULT_CERT):
    cert=Path(certificate);complete=json.loads((cert/'COMPLETE.json').read_text())
    require(complete.get('complete') is True,'Full certification required')
    require(complete['contract_sha256']==sha_file(cert/'contract.json') and complete['manifest_sha256']==sha_file(cert/'manifest.json'),'Certificate metadata changed')
    manifest=json.loads((cert/'manifest.json').read_text());require(stem in manifest,'Unknown source shard')
    m=manifest[stem];tp=cert/'templates'/f'{stem}.json';rp=cert/'parts'/f'{stem}.json'
    require(sha_file(tp)==m['template_sha256'] and sha_file(rp)==m['receipt_sha256'],'Shard certificate changed')
    contract=json.loads((cert/'contract.json').read_text());bank=FlatBank(contract['flat'])
    require(sha_file(bank.root/'layout.json')==contract['layout_sha256'],'Canonical layout changed')
    require(bank.digest(stem)==json.loads(rp.read_text())['flat_output_sha256'],'Canonical payload changed')
    return restore(bank,json.loads(tp.read_text()),Path(destination),m['source_sha256'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stem');p.add_argument('destination',type=Path);p.add_argument('--certificate',type=Path,default=DEFAULT_CERT)
    a=p.parse_args();print(json.dumps(export(a.stem,a.destination,a.certificate)))
if __name__=='__main__':main()
