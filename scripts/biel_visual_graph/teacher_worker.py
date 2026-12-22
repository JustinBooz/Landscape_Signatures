"""Teacher worker of the visual-graph service: one process in the teacher runtime (attention_pass), started by the service when uploads are
queued. It admits ONE card (teacher_local.admit: no national unit addressing it, no compute process, host memory reserve, shared UUID lock
non-blocking), loads the frozen teacher once and analyses jobs sent as JSON lines on stdin; it exits after --linger idle seconds (releasing
the card and its lock) or on EOF. Each answer is one JSON line on stdout; results are written atomically into the job folder.

Job line: {"job": id, "kind": "upload", "input": path, "out": dir}  -> decode.analyse_upload (validation, EXIF orientation, frozen crop)
          {"job": id, "kind": "attention_backfill", "out": existing work dir} -> capture the saved crop against its measured teacher row
          {"job": id, "kind": "archived", "observation_id": oid, "out": dir}  -> the stored JPEG through the frozen read_image (parity only)
          {"job": id, "kind": "archived_as_upload", "observation_id": oid, "out": dir}  -> the stored JPEG bytes through the upload decode
Answer: {"job": id, "status": "complete" | "unsupported" | "failed", "code": ..., "message": ..., "seconds": ...}
Exit codes: 0 idle / EOF, 3 card refused (the service keeps jobs queued), 4 load failure."""
import argparse, json, os, select, sys, time, traceback
from pathlib import Path

REPO = Path('/home/jubooz/landscape_signatures')
sys.path[:0] = [str(REPO / 'scripts/biel_visual_graph'), str(REPO / 'graph_pipeline/attention_lane/biel_visual_graph')]
import teacher_local as TL
import decode as DC

BULK = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022'); IMAGES_ROOT = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images')
ASSETS_JSON_SHA256 = 'c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20'   # the frozen teacher assets' identity (the extraction's)


def assets_root():
    """(root, stat receipt, cache) of the teacher assets: the verified SSD mirror when its assets.json is the frozen one and its receipt exists
    (asset_snapshot then stat-checks every file), else the original folder."""
    import hashlib
    m = BULK / 'teacher_assets_mirror'; r = BULK / 'teacher_assets_mirror_verified.json'
    if r.exists() and (m / 'assets.json').exists() and hashlib.sha256((m / 'assets.json').read_bytes()).hexdigest() == ASSETS_JSON_SHA256: return m, r, BULK / 'teacher_cache_mirror'
    return TL.ASSETS, BULK / 'teacher_assets_verified.json', BULK / 'teacher_cache'


def say(**kw): sys.stdout.write(json.dumps(kw, default=str) + '\n'); sys.stdout.flush()


def write_result(out, res, meta):
    import numpy as np
    out = Path(out); out.mkdir(parents=True, exist_ok=True); arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    tmp = out / f'teacher.tmp{os.getpid()}.npz'; np.savez(tmp, **arrays); os.replace(tmp, out / 'teacher.npz')
    scal = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}; scal.update(meta)
    tmp = out / f'teacher.tmp{os.getpid()}.json'; tmp.write_text(json.dumps(scal, default=lambda o: o.item() if hasattr(o, 'item') else str(o))); os.replace(tmp, out / 'teacher.json')


def capture_for_result(eng, chw, res, pixel_sha256):
    """Capture the frozen tower's patch attention and bind it to this crop and teacher row before publication."""
    import numpy as np
    import attention_fields as AF
    cap = AF.capture_attention(eng, chw)
    patch = AF.validate_attention(cap, pixel_sha256)
    labels = np.asarray(res['labels'][1], np.int64)
    labels[labels == 255] = -1
    difference = AF.genuineness(patch, labels, res['pp'][1], res['counts'][1])
    if difference > AF.CONSISTENCY_TOL:
        raise ValueError(f'attention refused: captured part attention differs from the teacher row by {difference:.4f}')
    return cap, difference


def write_attention(out, cap):
    import numpy as np
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / f'attention.tmp{os.getpid()}.npz'
    try:
        np.savez(tmp, **cap)
        os.replace(tmp, out / 'attention.npz')
    finally:
        tmp.unlink(missing_ok=True)


def backfill_attention(eng, out):
    """Repair a completed local upload without replacing its frozen teacher result or owner key."""
    import numpy as np
    from PIL import Image
    out = Path(out)
    meta = json.loads((out / 'teacher.json').read_text())
    if meta.get('kind') != 'upload' or meta.get('status') != 'measured':
        raise ValueError('attention backfill needs a measured upload')
    chw = np.ascontiguousarray(np.asarray(Image.open(out / 'crop.png').convert('RGB'), np.uint8).transpose(2, 0, 1))
    with np.load(out / 'teacher.npz', allow_pickle=False) as z:
        res = {k: z[k] for k in ('labels', 'pp', 'counts')}
    cap, difference = capture_for_result(eng, chw, res, meta['decode']['pixel_sha256'])
    write_attention(out, cap)
    return difference


def upload_row(job, chw_sha, w, h):
    return dict(observation_id=f'upload:{job}', pixel_sha256=chw_sha, generation='upload', source='upload', fov_source='unavailable', stored_hfov_deg=None, stored_width=int(w), stored_height=int(h),
                metadata_json='{}', image_type='upload', reference_camera_json=None, reference_pixel_sha256=None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cards', default='1'); ap.add_argument('--linger', type=float, default=90.0); a = ap.parse_args()
    lockf = adm = None; why = []
    for c in [int(x) for x in a.cards.split(',') if x.strip()]:
        try: lockf, adm = TL.admit(c); break
        except TL.CardRefused as e: why.append(str(e))
    if adm is None: say(event='refused', reasons=why); sys.exit(3)
    os.environ['CUDA_VISIBLE_DEVICES'] = adm['uuid']; t0 = time.time()
    try:
        import numpy as np, torch
        sys.path.insert(0, str(REPO / 'scripts/cloud/biel'))
        import teacher_batches as TB, pandas as pd
        root, rcpt, cache = assets_root(); eng = TL.load_assets(root, device='cuda:0', cpu_workers=4, cache_root=cache, assets_receipt=rcpt, admission=adm)
    except Exception as e:
        say(event='load_failed', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-2000:]); sys.exit(4)
    say(event='ready', card=adm, load_seconds=round(time.time() - t0, 2), pid=os.getpid(), assets=str(root)); ledger = []
    led = None
    while True:
        r, _, _ = select.select([sys.stdin], [], [], a.linger)
        if not r: say(event='idle_exit', jobs=len(ledger), card=adm['index']); break
        line = sys.stdin.readline()
        if not line: say(event='eof_exit', jobs=len(ledger)); break
        try: job = json.loads(line)
        except ValueError: say(event='bad_line'); continue
        t1 = time.time(); jid = job.get('job'); out = Path(job['out'])
        try:
            if job['kind'] == 'attention_backfill':
                difference = backfill_attention(eng, out)
                say(job=jid, status='complete', kind='attention_backfill', consistency_max_abs=round(difference, 6), seconds=round(time.time() - t1, 3))
                continue
            if job['kind'] == 'upload':
                data = Path(job['input']).read_bytes()
                try: chw, rec = DC.analyse_upload(data)
                except DC.Unsupported as e: say(job=jid, status='unsupported', code=e.code, message=str(e), seconds=round(time.time() - t1, 3)); continue
                row = upload_row(jid, rec['pixel_sha256'], *rec['upright_wh'])
                from PIL import Image
                im, _ = DC.validate(data); up, _ = DC.orient(im); out.mkdir(parents=True, exist_ok=True)
                up.thumbnail((1600, 1600)); tmp = out / f'display.tmp{os.getpid()}.jpg'; up.save(tmp, 'JPEG', quality=90); os.replace(tmp, out / 'display.jpg')   # metadata-free display copy (no EXIF written)
                rec['display_wh'] = list(up.size)
                tmp = out / f'crop.tmp{os.getpid()}.png'; Image.fromarray(np.ascontiguousarray(chw.transpose(1, 2, 0))).save(tmp, 'PNG'); os.replace(tmp, out / 'crop.png')   # the scored crop
            elif job['kind'] in ('archived', 'archived_as_upload'):
                if led is None: led = pd.read_parquet(IMAGES_ROOT / 'images.parquet').set_index('observation_id', drop=False)
                row = led.loc[job['observation_id']].to_dict()
                if job['kind'] == 'archived': chw = TB.read_image(IMAGES_ROOT, row); rec = dict(pixel_sha256=row['pixel_sha256'], route='frozen read_image')
                else:
                    p = IMAGES_ROOT / DC_safe(row['payload_archive'])
                    with open(p, 'rb') as f: f.seek(int(row['payload_offset'])); data = f.read(int(row['payload_size']))
                    chw, rec = DC.analyse_upload(data); rec['route'] = 'stored JPEG bytes through the upload decode'; rec['matches_stored_pixel_digest'] = rec['pixel_sha256'] == row['pixel_sha256']
                    if job.get('as_upload_metadata'): row = upload_row(jid, rec['pixel_sha256'], *rec['upright_wh'])   # unknown FOV, no gravity, fresh mask: the upload contract
                    else: row = dict(row, pixel_sha256=rec['pixel_sha256'])
            else:
                raise ValueError('unknown teacher worker job kind')
            torch.cuda.synchronize(); t2 = time.time(); res = eng.batch(chw[None], [row], check_hooks=bool(job.get('check_hooks', False)))[0]; torch.cuda.synchronize(); t3 = time.time()
            attention_s = None; attention_difference = None
            if job['kind'] == 'upload' and res['status'] == 'measured':
                a0 = time.time(); cap, attention_difference = capture_for_result(eng, chw, res, rec['pixel_sha256'])
                write_attention(out, cap); attention_s = round(time.time() - a0, 3)
            meta = dict(job=jid, kind=job['kind'], decode=rec, teacher_seconds=round(t3 - t2, 3),
                        attention_seconds=attention_s, attention_consistency_max_abs=attention_difference,
                        card=adm, peak_cuda_bytes=int(torch.cuda.max_memory_allocated()))
            write_result(out, res, meta); ledger.append(t3 - t2)
            say(job=jid, status='complete' if res['status'] == 'measured' else 'unsupported', code=None if res['status'] == 'measured' else 'mask_excluded',
                message=None if res['status'] == 'measured' else 'the registered exterior-support rule is not met (fewer than 8 landscape-consistent or more than 8 uncertain 8 x 8 cells)', seconds=round(time.time() - t1, 3), teacher_seconds=round(t3 - t2, 3))
        except Exception as e:
            say(job=jid, status='failed', code='worker_error', message=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:], seconds=round(time.time() - t1, 3))
    sys.exit(0)


def DC_safe(p):
    q = Path(p)
    if q.is_absolute() or '..' in q.parts: raise ValueError('unsafe payload path')
    return q


if __name__ == '__main__': main()
