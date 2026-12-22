"""Pixel identity of archive members in the TEACHER runtime (attention_pass): the frozen teacher's read_image verifies the canonical decode
(scripts/cloud/biel/pixels.decode) against each row's pixel_sha256 in ITS runtime, so the identity must be computed there, with that Pillow.

  pixel_identity.py --items ITEMS.parquet --out OUT.parquet [--workers 4]
ITEMS columns: member, archive_path, offset_data, size. OUT columns: member, jpeg_sha256, pixel_sha256, width, height, decode_ok, decode_error;
the decoder identity (Pillow / Python versions) is printed as one JSON line."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/cloud/biel')


def _work(item):
    member, path, offset, size = item
    try:
        from pixels import decode
        with open(path, 'rb') as f: f.seek(int(offset)); data = f.read(int(size))
        chw, w, h = decode(data); return dict(member=member, jpeg_sha256=hashlib.sha256(data).hexdigest(), pixel_sha256=hashlib.sha256(chw.tobytes()).hexdigest(), width=int(w), height=int(h), decode_ok=True, decode_error='')
    except Exception as ex: return dict(member=member, jpeg_sha256='', pixel_sha256='', width=-1, height=-1, decode_ok=False, decode_error=f'{type(ex).__name__}: {ex}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--items', required=True); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    import pandas as pd, multiprocessing as mp, PIL
    items = pd.read_parquet(a.items); todo = [(r.member, r.archive_path, int(r.offset_data), int(r.size)) for r in items.sort_values(['archive_path', 'offset_data']).itertuples(index=False)]
    with mp.get_context('fork').Pool(a.workers) as pool: rows = list(pool.imap(_work, todo, chunksize=64))
    out = pd.DataFrame(rows); tmp = Path(a.out).with_suffix('.tmp.parquet'); out.to_parquet(tmp, index=False); tmp.replace(a.out)
    print(json.dumps(dict(decoder=dict(python=sys.executable, python_version=sys.version.split()[0], pillow=PIL.__version__), rows=len(out), decode_ok=int(out.decode_ok.sum()))))


if __name__ == '__main__': main()
