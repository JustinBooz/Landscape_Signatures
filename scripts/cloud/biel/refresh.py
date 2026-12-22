"""Refresh small tooling/docs and reseal an already prepared immutable dataset.

Only unchanged stat-bound files reuse hashes from preparation; changed files are
hashed again. This permits documentation/tool fixes without re-exporting arrays.
"""
import argparse
import json
from pathlib import Path
import shutil
from common import sha, save_json


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('prep', type=Path)
    a = ap.parse_args(); payload = a.prep / 'payload'
    man = json.loads((payload / 'manifest.json').read_text())
    cachepath = a.prep / 'hash_progress.json'
    cache = json.loads(cachepath.read_text())
    for p in Path(__file__).parent.iterdir():
        if p.is_file(): shutil.copy2(p, payload / 'tools' / p.name)
    plan = Path(__file__).resolve().parents[3] / 'v2/biel_cloud_execution_plan_20261005.md'
    if plan.exists(): shutil.copy2(plan, payload / 'registrations' / plan.name)
    native = Path('/media/jubooz/DISK_3/biel_native33/run_manifest.json')
    if native.exists(): shutil.copy2(native, payload / 'metadata/native_extraction_manifest.json')
    reference = Path(__file__).resolve().parents[3] / 'graph_pipeline/outputs_v2_vitl/attention_lane/place_model/s1b_biel_D_20261002/main'
    (payload / 'reference').mkdir(exist_ok=True)
    cp = payload / 'reference/full_model.pt'
    if not cp.exists(): cp.symlink_to(reference / 'full_model.pt')
    shutil.copy2(reference / 'full.json', payload / 'reference/full.json')
    runtime = a.prep / 'runtime/environment.sha256'
    if runtime.exists():
        save_json(payload / 'metadata/runtime_snapshot.json', dict(
            sha256=runtime.read_text().split()[0], format='same-prefix-conda-snapshot',
            prefix='/home/jubooz/anaconda3/envs/baukultur_vpr',
            destination_cuda_certification='not_run'))
    expansion = a.prep / 'expansion_transfer_manifest.json'
    if expansion.exists(): shutil.copy2(expansion, payload / 'expansion/transfer_manifest.json')
    ref = json.loads((payload / 'metadata/reference_binding.json').read_text())
    changed = {}
    for key, folder in [('parent_code', payload / 'source/place_model'), ('code', payload / 'source/place_model/eval2')]:
        changed[key] = [n for n, h in ref[key].items() if sha(folder / n) != h]
    man['source_changes_since_reference'] = changed
    entries = {}
    for p in sorted(payload.rglob('*')):
        if not p.is_file() or p.name in ('manifest.json', 'verified_local.json') or '__pycache__' in p.parts: continue
        name = p.relative_to(payload).as_posix(); st = p.stat()
        stamp = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        old = cache.get(name, {})
        h = old.get('sha256') if old.get('stat') == stamp else sha(p)
        st2 = p.stat()
        if stamp != [st2.st_size, st2.st_mtime_ns, st2.st_ctime_ns]: raise ValueError(f'changed while hashing: {name}')
        cache[name] = dict(stat=stamp, sha256=h)
        entries[name] = dict(bytes=st.st_size, sha256=h)
    save_json(cachepath, cache)
    man['files'] = entries; save_json(payload / 'manifest.json', man)
    stamp = dict(root=str(payload.resolve()), manifest_sha256=sha(payload / 'manifest.json'), files={})
    for name in entries:
        st = (payload / name).stat(); stamp['files'][name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    save_json(payload / 'verified_local.json', stamp)
    save_json(a.prep / 'preparation_receipt.json', dict(status='complete', manifest_sha256=sha(payload / 'manifest.json'),
              transfer_bytes=sum(x['bytes'] for x in entries.values()), files=len(entries), rows=man['rows'],
              expanded_training_ready=False, local_gpu_jobs_started=0))
    print(f"Sealed {len(entries)} files; {sum(x['bytes'] for x in entries.values()) / 1e9:.3f} GB")
