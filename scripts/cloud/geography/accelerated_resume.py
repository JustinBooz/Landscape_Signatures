"""Explicit identity-checked migration of a completed solver iterate."""
import copy,hashlib,json
from pathlib import Path
import torch

def invariant(identity):
    value=copy.deepcopy(identity)
    large=value['settings']['large']
    for key in ('precision','margin','operator','compact_csr'):
        large.pop(key,None)
    return value

def migrate(checkpoint,source,sha):
    source=Path(source)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==sha,'Source checkpoint hash mismatch'
    old=torch.load(source,map_location='cpu',weights_only=True)
    assert old['phase']=='stats' and old['cycle']>0,'Require completed cycle'
    assert invariant(old['identity'])==invariant(checkpoint.identity),'Scientific/start/input checkpoint identity changed'
    assert all(torch.isfinite(x).all() for x in old['D']+old['L'])
    target=dict(old,key=checkpoint.key,identity=checkpoint.identity,
                accelerated_migration=dict(source=str(source),sha256=sha,source_key=old['key'],cycle=old['cycle']))
    tmp=checkpoint.path.with_suffix('.migration.tmp');torch.save(target,tmp);tmp.replace(checkpoint.path)
    receipt=checkpoint.path.with_suffix('.migration.json')
    receipt.write_text(json.dumps(target['accelerated_migration']|{'target_key':checkpoint.key},indent=2))
    return target['accelerated_migration']
