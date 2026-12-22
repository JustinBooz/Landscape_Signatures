"""Shared roots, code identity, import closure and stage receipts of the acquisition package. Code paths derive from the loaded source tree (never a
fixed live repository path); data roots are fixed and separate."""
import json, sys, time
from pathlib import Path
from metadata_intake import common as MC

HERE = Path(__file__).resolve().parent; LANE = HERE.parent; SOURCE_ROOT = HERE.parents[2]
WORK = Path('/home/jubooz/landscape_signatures/v2_data/predictive_landscape_acquisition_20261028'); BULK = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_acquisition_20261028')
M6 = Path('/home/jubooz/landscape_signatures/v2_data/predictive_landscape_metadata_recovery_20261027/generations/m6'); M6_MANIFEST = '51611345d9d6878bb4b13f5e04c92b38f2469fd57917a300bc61aa131345cabb'
sha, load_json, save_json, save_parquet, digest, now = MC.sha_file, MC.load_json, MC.save_json, MC.save_parquet, MC.digest, MC.now


def lane(*names): return {n: LANE / n for n in names}


def import_closure(code, packages):
    """{key: sha256} of every loaded module of the local packages; refuses one that is not a registered code file of this tree."""
    known = {Path(p).resolve(): k for k, p in code.items()}; out = {}
    for name, m in list(sys.modules.items()):
        if name.split('.')[0] not in packages or getattr(m, '__file__', None) is None: continue
        f = Path(m.__file__).resolve()
        if f not in known or not str(f).startswith(str(LANE.resolve())): raise RuntimeError(f'loaded local module {name} ({f}) is not in the registered code identity of this tree: refused')
        out[known[f]] = sha(f)
    return dict(sorted(out.items()))


def code_hashes(code): return {k: sha(p) for k, p in code.items()}


def authenticate_m6(consume):
    """{name: path} of attested m6 generation files (generation manifest digest first, every consumed file against it)."""
    mp = M6 / 'source_manifest.json'
    if sha(mp) != M6_MANIFEST: raise RuntimeError('m6 source manifest differs from the accepted digest: refused')
    man = load_json(mp); out = {}
    for k, rel in consume.items():
        if man['files'].get(rel) is None or sha(M6 / rel) != man['files'][rel]: raise RuntimeError(f'm6 file {rel} not attested: refused')
        out[k] = M6 / rel
    return out, {k: man['files'][rel] for k, rel in consume.items()}


def authenticate_files(pins):
    """pins: {name: dict(path, sha256)} -> {name: path}; refuses any difference."""
    out = {}
    for k, e in pins.items():
        if sha(e['path']) != e['sha256']: raise RuntimeError(f'{k} ({e["path"]}) differs from its pinned digest: refused')
        out[k] = Path(e['path'])
    return out


class Stage:
    """Registered outputs, receipt and authenticated reuse of one stage (exact output keys / paths, code identity, inputs, recipe)."""
    def __init__(self, name, outputs, code, packages):
        self.name, self.outputs, self.code, self.packages = name, outputs, code, packages

    def receipt(self, rsha, inputs, sd, extra=None):
        outs = {k: Path(sd) / v for k, v in self.outputs.items()}
        missing = [k for k, p in outs.items() if not p.exists()]
        if missing: raise RuntimeError(f'{self.name}: outputs {missing} were not written: refused')
        return dict(stage=self.name, written=now(), recipe_sha256=rsha, code=code_hashes(self.code), import_closure=import_closure(self.code, self.packages), inputs=inputs,
                    outputs={k: dict(path=self.outputs[k], sha256=sha(p), bytes=p.stat().st_size) for k, p in outs.items()}, **(extra or {}))

    def complete(self, sd, rsha, inputs, log=print):
        p = Path(sd) / f'{self.name}.json'
        if not p.exists(): return None
        r = load_json(p).get('receipt') or {}
        if r.get('recipe_sha256') != rsha: raise RuntimeError(f'{self.name}: completed under another recipe: refused')
        if r.get('inputs') != inputs: raise RuntimeError(f'{self.name}: completed from other input identities: refused')
        if r.get('code') != code_hashes(self.code): raise RuntimeError(f'{self.name}: completed under another code identity: refused')
        if set(r.get('outputs', {})) != set(self.outputs) or any(e.get('path') != self.outputs[k] for k, e in r['outputs'].items()): raise RuntimeError(f'{self.name}: receipt outputs differ from the registered outputs: refused')
        for k, e in r['outputs'].items():
            q = Path(sd) / e['path']
            if not q.exists() or sha(q) != e['sha256']: raise RuntimeError(f'{self.name}: output {k} is missing or differs from its receipt: refused')
        log(f'{self.name}: complete (authenticated reuse)'); return load_json(p)

    def write(self, sd, rsha, inputs, record, log=print):
        record = dict(record, stage=self.name, written=now(), recipe_sha256=rsha); record['receipt'] = self.receipt(rsha, inputs, sd); save_json(Path(sd) / f'{self.name}.json', record); return record
