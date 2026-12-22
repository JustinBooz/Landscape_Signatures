"""Bound pixel decode of archive members in the TEACHER runtime (attention_pass: Pillow 12.3.0, libjpeg-turbo), verified against the expected pixel
identity BEFORE any feature or convention estimate consumes the pixels (Codex d1-boundary-20261026T0747Z F2). The canonical decode is
scripts/cloud/biel/pixels.decode (the frozen teacher's). A member whose decode differs from its expected digest is marked unverified and its pixels
are NOT emitted (refusal, never the alternate decode).

  pixel_decode.py --items ITEMS.parquet --out OUT.npz [--workers 4]
ITEMS columns: key, archive_path, offset_data, size, expected_pixel_sha256. OUT arrays: keys (verified members only), rgb (n, 518, 518, 3) uint8,
all_keys, verified (bool per all_keys), errors; the decoder identity is printed as one JSON line."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/cloud/biel')


def _work(item):
    key, path, offset, size, expected = item
    try:
        from pixels import decode
        import numpy as np
        with open(path, 'rb') as f: f.seek(int(offset)); data = f.read(int(size))
        chw, w, h = decode(data); digest = hashlib.sha256(chw.tobytes()).hexdigest(); ok = (digest == expected)
        return key, ok, '' if ok else f'pixel digest {digest[:12]} differs from the expected {str(expected)[:12]}', (np.ascontiguousarray(chw.transpose(1, 2, 0)) if ok else None)
    except Exception as ex: return key, False, f'{type(ex).__name__}: {ex}', None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--items', required=True); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    import numpy as np, pandas as pd, multiprocessing as mp, PIL
    items = pd.read_parquet(a.items); todo = [(r.key, r.archive_path, int(r.offset_data), int(r.size), str(r.expected_pixel_sha256)) for r in items.itertuples(index=False)]
    with mp.get_context('fork').Pool(a.workers) as pool: res = list(pool.imap(_work, todo, chunksize=16))
    keys = [r[0] for r in res if r[1]]; rgb = np.stack([r[3] for r in res if r[1]]) if keys else np.zeros((0, 518, 518, 3), np.uint8)
    tmp = Path(a.out).with_suffix('.tmp.npz'); np.savez(tmp, keys=np.array(keys, dtype=str), rgb=rgb, all_keys=np.array([r[0] for r in res], dtype=str), verified=np.array([r[1] for r in res], bool), errors=np.array([r[2] for r in res], dtype=str)); tmp.replace(a.out)
    print(json.dumps(dict(decoder=dict(python=sys.executable, python_version=sys.version.split()[0], pillow=PIL.__version__), items=len(res), verified=len(keys))))


if __name__ == '__main__': main()
