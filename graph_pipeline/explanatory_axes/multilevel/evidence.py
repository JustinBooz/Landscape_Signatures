"""Immutable trial versions and explicit, directional code compatibility."""
import hashlib
import json
import time
from pathlib import Path

def key(code):
    return hashlib.sha256(json.dumps(code,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def compatible(store,old,new):
    if old==new:return True
    path=store.out/'trial_compatibility.json'
    if not path.exists():return False
    for row in json.loads(path.read_text()).get('approved',[]):
        if row.get('from')!=old or row.get('to')!=new:continue
        proofs=row.get('proofs',{})
        if proofs and all(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in proofs.items()):
            return True
    return False

def directory(store,base,code):
    base=Path(base);pointer=base/f'CURRENT.{key(code)}.json'
    if pointer.exists():
        target=base/json.loads(pointer.read_text())['relative_path']
        if target.resolve().is_relative_to(base.resolve()):return target
        raise RuntimeError('Trial pointer escapes its evidence root')
    config=base/'config.json'
    if not config.exists():return base
    old=json.loads(config.read_text()).get('code')
    return base if compatible(store,old,code) else base/'versions'/key(code)

def fresh_attempt(store,base,code):
    from .store import atomic_json
    base=Path(base);target=base/'attempts'/f'{time.time_ns()}-{key(code)[:12]}'
    target.mkdir(parents=True,exist_ok=False)
    atomic_json(base/f'CURRENT.{key(code)}.json',dict(relative_path=str(target.relative_to(base)),
        reason='explicit restart; previous evidence unchanged',code=code,time=time.time()))
    return target
