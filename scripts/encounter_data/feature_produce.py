"""Feature producer in the BOUND decoder runtime (attention_pass: Pillow 12.3.0 / libjpeg-turbo, the frozen teacher's canonical decode): for each
admitted archive member, decode with scripts/cloud/biel/pixels.decode, verify the pixel digest against the EXPECTED identity (the inventory's
teacher-runtime digest for later crops, the images ledger's digest for anchors), and only then compute SIFT (1,000 features, OpenCV of this runtime)
and the vertical-line tilt estimate (gravity_inventory.vvp_up settings). A member whose decode differs is marked unverified and gets NO features
and NO tilt (refusal, never the alternate decode). Codex d1-boundary-20261026T0747Z F1 / F2: the caller passes a POSITIVELY admitted item list;
nothing here reads any member outside it.

  feature_produce.py --items ITEMS.parquet --out SHARD.npz [--workers 4]
ITEMS columns: key, archive_path, offset_data, size, expected_pixel_sha256, fov_deg, face_name, pitch, roll (pitch / roll NaN = no tilt estimate).
SHARD arrays: keys, item_sha (the caller's input identity, carried verbatim), ok (verified), errors, offsets, kp (+0.5 continuous pixel centres), desc (uint8), size, tilt_ok, est_pitch, est_roll, n_inl,
sd_pitch, sd_roll, rec_pitch, rec_roll, tilt_why; the runtime identity is printed as one JSON line and stored in `runtime` (JSON string)."""
import argparse, hashlib, json, math, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/cloud/biel'); sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/pilots/gravity')
RIG_MAP = {'front': ((1, 0), (0, -1)), 'back': ((-1, 0), (0, 1)), 'left': ((0, -1), (-1, 0)), 'right': ((0, 1), (1, 0))}   # corpus_pass.APPLE_RIG_MAP
CROP = 518


def _init():
    import cv2; cv2.setNumThreads(1)


def _work(item):
    key, path, offset, size, expected, fov, face, pitch, roll = item
    import numpy as np
    out = dict(key=key, ok=False, error='', kp=np.zeros((0, 2), np.float32), desc=np.zeros((0, 128), np.uint8), size=np.zeros(0, np.float32), tilt_ok=False, est_pitch=np.nan, est_roll=np.nan, n_inl=0, sd_pitch=np.nan, sd_roll=np.nan, rec_pitch=np.nan, rec_roll=np.nan, tilt_why='')
    try:
        from pixels import decode
        import cv2
        with open(path, 'rb') as f: f.seek(int(offset)); data = f.read(int(size))
        chw, w, h = decode(data); digest = hashlib.sha256(chw.tobytes()).hexdigest()
        if digest != expected: out['error'] = f'pixel digest {digest[:12]} differs from the expected {str(expected)[:12]}: refused'; return out
        rgb = np.ascontiguousarray(chw.transpose(1, 2, 0)); gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); kps, d = cv2.SIFT_create(nfeatures=1000).detectAndCompute(gray, None)
        if d is not None: out['kp'] = np.array([k.pt for k in kps], np.float32) + 0.5; out['desc'] = np.clip(np.rint(d), 0, 255).astype(np.uint8); out['size'] = np.array([k.size for k in kps], np.float32)
        out['ok'] = True
        if fov is not None and math.isfinite(float(fov)) and pitch is not None and math.isfinite(float(pitch)) and math.isfinite(float(roll)) and face in RIG_MAP:
            import gravity_inventory as GI
            f_px = (CROP / 2.0) / math.tan(math.radians(float(fov)) / 2.0); est = GI.vvp_up(gray, f_px, (CROP - 1) / 2.0, (CROP - 1) / 2.0); m = RIG_MAP[face]; pr = (math.degrees(float(pitch)), math.degrees(float(roll)))
            out.update(tilt_ok=bool(est.get('ok')), est_pitch=float(est.get('pitch_down_deg', np.nan)), est_roll=float(est.get('roll_deg', np.nan)), n_inl=int(est.get('n_inl', 0)), sd_pitch=float(est.get('sd_pitch', np.nan)), sd_roll=float(est.get('sd_roll', np.nan)), rec_pitch=float(m[0][0] * pr[0] + m[0][1] * pr[1]), rec_roll=float(m[1][0] * pr[0] + m[1][1] * pr[1]), tilt_why=str(est.get('why', '')))
        return out
    except Exception as ex: out['error'] = f'{type(ex).__name__}: {ex}'; out['ok'] = False; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--items', required=True); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    import numpy as np, pandas as pd, multiprocessing as mp, PIL, cv2
    items = pd.read_parquet(a.items); item_sha = items['item_sha'].astype(str).tolist() if 'item_sha' in items.columns else [''] * len(items); todo = [(r.key, r.archive_path, int(r.offset_data), int(r.size), str(r.expected_pixel_sha256), float(r.fov_deg) if pd.notna(r.fov_deg) else None, str(r.face_name), float(r.pitch) if pd.notna(r.pitch) else None, float(r.roll) if pd.notna(r.roll) else None) for r in items.itertuples(index=False)]
    with mp.get_context('fork').Pool(a.workers, initializer=_init) as pool: res = list(pool.imap(_work, todo, chunksize=8))   # the parent made no native call before forking
    runtime = dict(python=sys.executable, python_version=sys.version.split()[0], pillow=PIL.__version__, opencv=cv2.__version__, numpy=np.__version__)
    off = np.cumsum([0] + [len(r['kp']) for r in res]); arrays = dict(keys=np.array([r['key'] for r in res], dtype=str), ok=np.array([r['ok'] for r in res], bool), errors=np.array([r['error'] for r in res], dtype=str), offsets=off, kp=np.concatenate([r['kp'] for r in res]) if res else np.zeros((0, 2), np.float32), desc=np.concatenate([r['desc'] for r in res]) if res else np.zeros((0, 128), np.uint8), size=np.concatenate([r['size'] for r in res]) if res else np.zeros(0, np.float32),
                                                                         tilt_ok=np.array([r['tilt_ok'] for r in res], bool), est_pitch=np.array([r['est_pitch'] for r in res], np.float64), est_roll=np.array([r['est_roll'] for r in res], np.float64), n_inl=np.array([r['n_inl'] for r in res], np.int64), sd_pitch=np.array([r['sd_pitch'] for r in res], np.float64), sd_roll=np.array([r['sd_roll'] for r in res], np.float64), rec_pitch=np.array([r['rec_pitch'] for r in res], np.float64), rec_roll=np.array([r['rec_roll'] for r in res], np.float64), tilt_why=np.array([r['tilt_why'] for r in res], dtype=str), runtime=np.array(json.dumps(runtime)), item_sha=np.array(item_sha, dtype=str))
    tmp = Path(a.out).with_suffix('.tmp.npz'); np.savez(tmp, **arrays); tmp.replace(a.out); print(json.dumps(dict(runtime=runtime, items=len(res), verified=int(arrays['ok'].sum()), tilt_ok=int(arrays['tilt_ok'].sum()))))


if __name__ == '__main__': main()
