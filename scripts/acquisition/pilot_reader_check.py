"""Read every bound pilot row back through the ACTUAL accepted teacher reader, in the consumer runtime (attention_pass), CPU only, no model:
scripts/cloud/biel/teacher_batches.read_image checks:
  * the payload at the recorded archive offset / size;
  * the JPEG digest against the row's jpeg_sha256;
  * the canonical decode (pixels.decode) against the row's pixel_sha256;
  * the stored dimensions.

  pilot_reader_check.py --rows ROWS.parquet --images-root ROOT --out OUT.json
OUT: rows, all_ok, per_row [observation_id, ok, error, pixel_sha256], decoder identity (Pillow / codec), runtime. One JSON summary line on stdout."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/cloud/biel')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--images-root', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    import pandas as pd, PIL
    import teacher_batches as TB, pixels as PX
    rows = pd.read_parquet(a.rows); rows = rows.where(pd.notna(rows), None); res = []
    for r in rows.to_dict('records'):
        try: chw = TB.read_image(Path(a.images_root), r); res.append(dict(observation_id=r['observation_id'], ok=True, error='', pixel_sha256=hashlib.sha256(chw.tobytes()).hexdigest(), shape=list(chw.shape)))
        except Exception as ex: res.append(dict(observation_id=r['observation_id'], ok=False, error=f'{type(ex).__name__}: {ex}', pixel_sha256='', shape=[]))
    out = dict(schema='a7-pilot-reader-check-v1', reader='scripts/cloud/biel/teacher_batches.read_image', rows=len(res), all_ok=all(x['ok'] for x in res), per_row=res, decoder=PX.decoder_identity(), runtime=dict(python=sys.executable, python_version=sys.version.split()[0], pillow=PIL.__version__))
    tmp = Path(a.out).with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(a.out)
    print(json.dumps(dict(rows=out['rows'], all_ok=out['all_ok'], decoder=out['decoder'])))


if __name__ == '__main__': main()
