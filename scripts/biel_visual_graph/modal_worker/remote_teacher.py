"""Biel teacher in its frozen runtime, inside a dedicated Modal GPU container.

The long-lived socket mode loads the unchanged teacher once per container. Each
request still gets an isolated temporary directory and the same output checks.
"""
import hashlib, json, os, socket, struct, sys, time
from pathlib import Path
sys.path[:0] = ['/opt/biel/service', '/opt/biel/cloud']
import teacher_local as TL
TL.CLOUD = Path('/opt/biel/cloud')


EXPECTED = 'c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20'
NBYTES = 3 * 518 * 518


def _assets(out):
    root = out / 'assets'; root.mkdir()
    for name in ['weights', 'vendor', 'reference', 'assets.json']:
        (root / name).symlink_to(Path('/models/biel/teacher_assets') / name)
    (root / 'runtime').mkdir(); (root / 'runtime/attention_pass.tar.gz').symlink_to('/opt/attention.tar.gz')
    if hashlib.sha256((root / 'assets.json').read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('Biel teacher asset manifest differs')
    return root


def _load(out):
    import torch
    root = _assets(out)
    adm = dict(name=torch.cuda.get_device_name(0), owner='Modal Native7B single-container pool', device='cuda:0')
    start = time.time()
    eng = TL.load_assets(root, cache_root=out / 'cache', admission=adm, cpu_workers=2)
    return eng, adm, time.time() - start


def _analyse(eng, adm, out, w, h, raw, load_s):
    import numpy as np, torch
    if len(raw) != NBYTES or not (33 <= w <= 40_000_000 and 33 <= h <= 40_000_000 and w*h <= 40_000_000):
        raise ValueError('Invalid Biel canonical input')
    chw = np.frombuffer(raw, np.uint8).copy().reshape(3, 518, 518)
    row = dict(observation_id='upload:modal', pixel_sha256=hashlib.sha256(raw).hexdigest(), generation='upload', source='upload',
               fov_source='unavailable', stored_hfov_deg=None, stored_width=w, stored_height=h, metadata_json='{}',
               image_type='upload', reference_camera_json=None, reference_pixel_sha256=None)
    start = time.time(); res = eng.batch(chw[None], [row], check_hooks=True)[0]
    torch.cuda.synchronize(); teacher_s = time.time() - start
    np.savez(out / 'teacher.npz', **{k:v for k,v in res.items() if isinstance(v,np.ndarray)})
    meta = {k:v for k,v in res.items() if not isinstance(v,np.ndarray)}
    if res.get('status') == 'measured':
        from attention_fields import capture_attention
        np.savez(out / 'attention.npz', **capture_attention(eng, chw))
    meta.update(assets_sha256=EXPECTED, load_seconds=load_s, teacher_seconds=teacher_s, card=adm,
                peak_cuda_bytes=int(torch.cuda.max_memory_allocated()), runtime=dict(torch=torch.__version__, numpy=np.__version__))
    (out / 'teacher.json').write_text(json.dumps(meta, default=lambda x:x.item() if hasattr(x,'item') else str(x)))


def _recv_exact(conn, n):
    parts = []
    while n:
        b = conn.recv(n)
        if not b: raise EOFError('Biel worker socket closed during request')
        parts.append(b); n -= len(b)
    return b''.join(parts)


def serve(sockpath, root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    eng, adm, first_load = _load(root)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(sockpath); os.chmod(sockpath, 0o600); server.listen(1)
        Path(sockpath + '.ready').write_text(json.dumps(dict(load_seconds=first_load, gpu=adm['name'])))
        count = 0
        while True:
            with server.accept()[0] as conn:
                conn.settimeout(250)
                try:
                    size, w, h = struct.unpack('!III', _recv_exact(conn, 12))
                    if size > 1024: raise ValueError('Biel output path too long')
                    out = Path(_recv_exact(conn, size).decode('utf-8')).resolve()
                    if not out.is_dir() or not str(out).startswith('/tmp/biel-'): raise ValueError('Invalid Biel output directory')
                    raw = _recv_exact(conn, NBYTES)
                    _analyse(eng, adm, out, w, h, raw, first_load if count == 0 else 0.0)
                    count += 1
                    conn.sendall(b'OK')
                except Exception as exc:
                    print(f'Biel worker request failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
                    conn.sendall(b'ER')


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--serve':
        serve(sys.argv[2], sys.argv[3]); return
    out = Path(sys.argv[1]); w, h = map(int, sys.argv[2:4])
    eng, adm, load_s = _load(out)
    _analyse(eng, adm, out, w, h, (out / 'crop.bin').read_bytes(), load_s)


if __name__ == '__main__': main()
