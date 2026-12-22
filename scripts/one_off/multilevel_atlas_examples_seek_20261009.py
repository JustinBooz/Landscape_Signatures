#!/usr/bin/env python3
"""Fast extraction of the remaining atlas example frames by direct seeks (Claude, New Maps lane, 2026-10-09; user: "I need it").

Same frames, same outputs and receipts as multilevel_atlas_examples_20261009.extract (thumbnail 256 px, JPEG quality 85,
CACHE/<global_index>.jpg, retrieval.jsonl {global_index, tar, identity_status, pixel_sha256 of the raw member}); only the access
pattern differs. The corrected-crop tars store `{sample_key}.img.jpg` / `.meta.json` pairs in the order of the embedding rows
(row_index_in_file; checked per archive: every member reached must map to its row in order), so a wanted member is found by
interpolation: jump to ~size * row / rows minus a margin, locate the next valid tar header (ustar magic + checksum), stream from
there with tarfile until the member by its exact name. Reads a few MB per frame instead of the archive front to the frame.
Archives are opened through corpus_tars.resolve + verify_identity (the sanctioned identity check). After this finishes, the
original script (v2) is rerun: it finds every frame present, builds the contact sheets and examples.json unchanged.
"""
import hashlib, io, json, os, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds
from PIL import Image

ROOT = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(ROOT / 'graph_pipeline'))
import corpus_tars as T
OUT = Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009'); CACHE = OUT / 'example_work'
MARGIN_ROWS = 6; WINDOW = 1 << 20


def log(m): print(f'[{time.strftime("%H:%M:%S")}] examples_seek: {m}', flush=True)


def header_at(buf, i):
    blk = buf[i:i + 512]
    if len(blk) < 512 or blk[257:262] != b'ustar': return False
    try: stored = int(blk[148:156].split(b'\0')[0].strip() or b'0', 8)
    except ValueError: return False
    calc = sum(blk[:148]) + 256 + sum(blk[156:512])
    return stored == calc


def next_header(fh, offset, size):
    """Offset of the first valid tar header at or after `offset` (512-aligned scan)."""
    pos = (offset // 512) * 512
    while pos < size:
        fh.seek(pos); buf = fh.read(WINDOW)
        for i in range(0, len(buf) - 511, 512):
            if header_at(buf, i): return pos + i
        pos += max(512, len(buf) - 511) // 512 * 512
    return None


class Window(io.RawIOBase):
    """Read-only view of a file from a start offset (tarfile stream mode reads sequentially)."""
    def __init__(self, fh, start): self.fh = fh; self.fh.seek(start)
    def readable(self): return True
    def readinto(self, b):
        data = self.fh.read(len(b)); b[:len(data)] = data; return len(data)


def main():
    frames = pd.read_parquet(CACHE / 'frames.parquet')
    todo = frames[~frames.global_index.map(lambda g: (CACHE / f'{g}.jpg').exists())]
    efs = sorted(todo.embedding_file.unique())
    if os.environ.get('EXAMPLES_SEEK_LIMIT'): efs = efs[-int(os.environ['EXAMPLES_SEEK_LIMIT']):]; todo = todo[todo.embedding_file.isin(efs)]   # test on the last archives (the sequential job works from the front)
    log(f'{len(todo)} frames in {len(efs)} archives to extract')
    man = ds.dataset(ROOT / 'graph_pipeline/outputs_v2_vitl/manifest.parquet')
    rows = man.to_table(columns=['embedding_file', 'row_index_in_file', 'sample_key', 'image_type'],
                        filter=ds.field('embedding_file').isin(efs)).to_pandas()
    log(f'manifest rows for those archives: {len(rows)}')
    t0 = time.time(); done = 0; bytes_read = 0; logf = (CACHE / 'retrieval.jsonl').open('a'); fallback = []
    for a, ef in enumerate(efs):
        tab = rows[rows.embedding_file == ef].sort_values('row_index_in_file'); M = len(tab)
        stems = tab.sample_key.astype(str).tolist(); row_of = {}
        for r, s in zip(tab.row_index_in_file.to_numpy(), stems):
            row_of[f'{s}.img.jpg'] = int(r); row_of[f'{s}.meta.json'] = int(r)
        want = {T.member_name(r): r for r in todo[todo.embedding_file == ef].itertuples()}
        rowmap = dict(zip(tab.sample_key.astype(str) + '.' + tab.image_type.astype(str) + '.jpg', tab.row_index_in_file.astype(int)))
        targets = sorted(want, key=lambda nm: rowmap[nm])
        try:
            tp, status = T.resolve(ef, True); T.verify_identity(tp, T.stem_of(ef)); size = os.path.getsize(tp)
            with open(tp, 'rb', buffering=0) as fh:
                for nm in targets:
                    r = rowmap[nm]; back = MARGIN_ROWS; found = False
                    for attempt in range(8):
                        start = max(0, int(size * (r - back) / M)); h = next_header(fh, start, size)
                        if h is None: back *= 2; continue
                        tf = tarfile.open(fileobj=io.BufferedReader(Window(fh, h), buffer_size=1 << 20), mode='r|'); first = None; last = -1
                        for m in tf:
                            mr = row_of.get(m.name)
                            if mr is None: continue                                   # member not in the manifest (curated out): skip, keep the order check on known members
                            if mr < last: raise RuntimeError(f'member order not monotone in {tp}')
                            last = mr
                            if first is None:
                                first = mr
                                if first > r: break                                   # started past the target: back off
                            if m.name == nm:
                                raw = tf.extractfile(m).read(); bytes_read += (m.offset_data + m.size)
                                g = want[nm]; im = Image.open(io.BytesIO(raw)).convert('RGB'); im.thumbnail((256, 256))
                                tmp = CACHE / f'{g.global_index}.tmp.jpg'; im.save(tmp, quality=85); tmp.replace(CACHE / f'{g.global_index}.jpg')
                                logf.write(json.dumps({'global_index': int(g.global_index), 'tar': str(tp), 'identity_status': status,
                                                       'pixel_sha256': hashlib.sha256(raw).hexdigest(), 'access': 'seek'}) + '\n'); logf.flush()
                                found = True; done += 1; break
                            if mr > r: break                                          # passed it without the name: inconsistent
                        if found: break
                        back *= 2
                    if not found: fallback.append(nm)
        except Exception as ex:
            logf.write(json.dumps({'archive': str(ef), 'error': str(ex), 'access': 'seek'}) + '\n'); logf.flush(); fallback.extend(targets)
        if a % 50 == 0: log(f'archive {a + 1}/{len(efs)}: {done} frames extracted ({time.time() - t0:.0f} s)')
    logf.close()
    log(f'done: {done} frames by seek in {time.time() - t0:.0f} s; {len(fallback)} left for the sequential path')
    (CACHE / 'seek_extraction.json').write_text(json.dumps(dict(extracted=done, fallback=len(fallback), seconds=time.time() - t0,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))


if __name__ == '__main__':
    main()
