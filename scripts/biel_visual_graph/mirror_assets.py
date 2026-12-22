"""Byte-identical mirror of the frozen teacher assets on the EXTERNAL_2 SSD (cold worker starts read 5.5 GB of weights; the original sits on
a slow USB drive). Every file of assets.json is copied and verified by its recorded sha256; the mirror is refused (nothing published) on any
mismatch; teacher_local uses it only when its own receipt verifies. The original assets stay the source of identity.

  mirror_assets.py  -> BULK/teacher_assets_mirror/ (+ assets.json) and BULK/teacher_assets_mirror_verified.json (asset_snapshot receipt)"""
import hashlib, json, os, shutil, sys, time
from pathlib import Path
SRC = Path('/media/jubooz/Data_1/cloud_biel_full_20261005/teachers'); BULK = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022'); DST = BULK / 'teacher_assets_mirror'
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/cloud/biel')
from common import asset_snapshot


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time(); rec = json.loads((SRC / 'assets.json').read_text()); tmp = DST.with_name(DST.name + '.tmp'); tmp.mkdir(parents=True, exist_ok=True)
    for name, e in rec['files'].items():
        s, d = SRC / name, tmp / name; d.parent.mkdir(parents=True, exist_ok=True)
        if not (d.exists() and d.stat().st_size == e['bytes'] and sha(d) == e['sha256']): shutil.copyfile(s, d)
        if sha(d) != e['sha256']: raise SystemExit(f'mirror refused: {name} differs after copy')
    shutil.copyfile(SRC / 'assets.json', tmp / 'assets.json')
    if sha(tmp / 'assets.json') != sha(SRC / 'assets.json'): raise SystemExit('assets.json differs')
    if DST.exists(): shutil.rmtree(DST)
    os.replace(tmp, DST); asset_snapshot(DST, BULK / 'teacher_assets_mirror_verified.json', full=True)
    print(json.dumps(dict(files=len(rec['files']), bytes=rec['bytes'], seconds=round(time.time() - t0, 1), assets_json_sha256=sha(DST / 'assets.json'))))


if __name__ == '__main__': main()
