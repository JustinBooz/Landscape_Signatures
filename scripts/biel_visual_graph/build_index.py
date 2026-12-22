"""Build (or resume) the retrieval index of the eligible Biel reference from stored teacher features (no extraction, no model, no card).

  build_index.py [--root DIR] [--limit N] [--workers 8]      a bounded prefix (--limit) goes to its own root and is never served
Disk reserve: refuses to start when EXTERNAL_2 has under 50 GiB free; the full index is about 6 GiB."""
import argparse, shutil, sys, time
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_visual_graph import archive as AR, index as IX
from biel_visual_graph.common import BULK, save_json, now

RESERVE_GIB = 50


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=str(IX.ROOT)); ap.add_argument('--limit', type=int); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    root = Path(a.root)
    if a.limit is not None and root == IX.ROOT: sys.exit('a bounded build needs its own --root')
    free = shutil.disk_usage(BULK).free / 2 ** 30
    if free < RESERVE_GIB: sys.exit(f'refused: {free:.0f} GiB free on {BULK} (reserve {RESERVE_GIB} GiB)')
    t0 = time.time(); refs, ident = AR.reference_table(); bundle = AR.Bundle(index_npz=BULK / 'bundle_index.npz')
    man = IX.build(refs, bundle, root, a.workers, a.limit, lambda s: print(f'[bvg {time.strftime("%m-%d %H:%M:%S")}] {s}', flush=True))
    save_json(root / 'build_receipt.json', dict(reference=ident, manifest_rows=man['rows'], nodes=man['nodes'], wall_seconds=round(time.time() - t0, 1), workers=a.workers, bounded=a.limit is not None, written=now()))


if __name__ == '__main__': main()
