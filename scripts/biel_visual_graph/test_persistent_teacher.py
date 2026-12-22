"""CPU protocol check: one verified model load serves multiple isolated crops."""
import importlib.util
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path


def test_worker_reuses_engine_and_isolates_outputs(monkeypatch, tmp_path):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    spec = importlib.util.spec_from_file_location('persistent_teacher', here / 'modal_worker/remote_teacher.py')
    worker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = worker
    spec.loader.exec_module(worker)
    calls = []

    def load(root):
        calls.append('load')
        return object(), {'name': 'test GPU'}, 1.0

    def analyse(eng, adm, out, w, h, raw, load_s):
        assert w == 518 and h == 518 and len(raw) == worker.NBYTES
        assert eng is engine[0]
        calls.append((out.name, load_s, raw[0]))
        (out / 'teacher.json').write_text(json.dumps({'input_byte': raw[0]}))

    engine = [None]
    def load_once(root):
        result = load(root)
        engine[0] = result[0]
        return result

    monkeypatch.setattr(worker, '_load', load_once)
    monkeypatch.setattr(worker, '_analyse', analyse)
    root = tmp_path / 'model'
    sock = str(root / 'teacher.sock')
    thread = threading.Thread(target=worker.serve, args=(sock, root), daemon=True)
    thread.start()
    for _ in range(100):
        if Path(sock + '.ready').exists(): break
        time.sleep(.01)
    else: raise AssertionError('worker did not become ready')
    for i in range(2):
        out = Path('/tmp') / f'biel-protocol-{tmp_path.name}-{i}'
        out.mkdir(exist_ok=True)
        try:
            data = bytes([i]) * worker.NBYTES
            path = str(out).encode()
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.connect(sock)
                conn.sendall(struct.pack('!III', len(path), 518, 518) + path + data)
                assert conn.recv(2) == b'OK'
            assert json.loads((out / 'teacher.json').read_text()) == {'input_byte': i}
        finally:
            (out / 'teacher.json').unlink(missing_ok=True)
            out.rmdir()
    assert calls[0] == 'load'
    assert calls[1][1] == 1.0
    assert calls[2][1] == 0.0
    assert len(calls) == 3
