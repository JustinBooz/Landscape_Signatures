"""Deploy national and Biel encoders in separate on-demand GPU pools.

Original national method code and its authenticated receipts remain unchanged.
The frozen Biel conda runtime runs as a persistent process in a separate Biel
container, so its exact teacher dependencies cannot replace national imports.
No public web endpoint.
"""
from pathlib import Path
import sys
import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if len(HERE.parents) > 2 else Path('/opt/landscape')
sys.path.insert(0, str(REPO / 'scripts/landscape_index/modal_worker') if (REPO / 'scripts/landscape_index/modal_worker').exists() else '/opt/landscape/national-worker')
import modal_app as national

ASSETS = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/teacher_assets_mirror')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.8.0', 'torchvision==0.23.0', 'safetensors==0.5.3', 'numpy==1.26.4', 'Pillow==11.1.0')
         .apt_install('libgl1', 'libglib2.0-0', 'libgomp1'))
if ASSETS.exists():
    image = (image.add_local_file(str(ASSETS / 'runtime/attention_pass.tar.gz'), '/opt/attention.tar.gz', copy=True)
             .run_commands('mkdir -p /opt/biel-env && tar -xzf /opt/attention.tar.gz -C /opt/biel-env',
                           'mkdir -p /media/jubooz/DISK_2/conda_envs && ln -s /opt/biel-env /media/jubooz/DISK_2/conda_envs/attention_pass',
                           '/opt/biel-env/bin/python -c "import torch, numpy; assert torch.__version__ == \'2.11.0+cu128\'; assert numpy.__version__ == \'2.4.6\'"')
             .add_local_dir(str(REPO / 'tools/dinov3/dinov3'), '/opt/landscape/tools/dinov3/dinov3')
             .add_local_file(str(REPO / 'scripts/landscape_index/modal_worker/vendor/national_quant.py'), '/opt/landscape/quant/national_quant.py')
             .add_local_file(str(REPO / 'scripts/landscape_index/modal_worker/vendor/native7b_query.py'), '/opt/landscape/quant/native7b_query.py')
             .add_local_dir(str(REPO / 'scripts/landscape_index/modal_worker'), '/opt/landscape/national-worker')
             .add_local_dir(str(REPO / 'scripts/cloud/biel'), '/opt/biel/cloud')
             .add_local_dir(str(REPO / 'scripts/biel_visual_graph'), '/opt/biel/service'))

app = modal.App('landscape-index-upload-encoders', image=image)
# SDK-pinned composition seam: the local class is exposed by Modal 1.6.2. Fail
# at import/deploy if that seam changes. Inherited methods are tested unchanged.
NationalClass = national.Native7B._get_user_cls()

def _ensure_biel_worker(self) -> None:
        import subprocess, tempfile, time
        worker = getattr(self, '_biel_worker', None)
        if worker is None or worker.poll() is not None:
            root = Path(tempfile.mkdtemp(prefix='biel-model-', dir='/tmp'))
            sock = str(root / 'teacher.sock')
            log = open(root / 'worker.log', 'wb')
            worker = subprocess.Popen(['/opt/biel-env/bin/python', '/opt/biel/service/modal_worker/remote_teacher.py', '--serve', sock, str(root)],
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            self._biel_worker, self._biel_sock, self._biel_root = worker, sock, root
            deadline = time.monotonic() + 120
            while not Path(sock + '.ready').exists():
                if worker.poll() is not None:
                    raise RuntimeError('Biel teacher exited during model load: ' + (root / 'worker.log').read_text(errors='replace')[-1000:])
                if time.monotonic() >= deadline: raise TimeoutError('Biel teacher model load exceeded 120 seconds')
                time.sleep(.2)


def _encode_biel(self, crop_chw: bytes, width: int, height: int) -> dict:
        import hashlib, json, socket, struct, tempfile
        if len(crop_chw) != 3 * 518 * 518 or not (33 <= width <= 40_000_000 and 33 <= height <= 40_000_000 and width * height <= 40_000_000):
            raise ValueError('Invalid Biel canonical input')
        _ensure_biel_worker(self)
        with tempfile.TemporaryDirectory(prefix='biel-') as directory:
            d = Path(directory); (d / 'crop.bin').write_bytes(crop_chw)
            path = str(d).encode('utf-8')
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(250); conn.connect(self._biel_sock)
                conn.sendall(struct.pack('!III', len(path), width, height) + path + crop_chw)
                ok = bytearray()
                while len(ok) < 2:
                    part = conn.recv(2 - len(ok))
                    if not part: break
                    ok.extend(part)
            if ok != b'OK':
                print((self._biel_root / 'worker.log').read_text(errors='replace')[-4000:])
                raise RuntimeError('Biel teacher did not complete')
            meta = json.loads((d / 'teacher.json').read_text())
            return dict(schema='modal-biel-teacher-v1', crop_sha256=hashlib.sha256(crop_chw).hexdigest(),
                        assets_sha256=meta.pop('assets_sha256'), meta=meta,
                        teacher=(d / 'teacher.npz').read_bytes(),
                        attention=(d / 'attention.npz').read_bytes() if (d / 'attention.npz').exists() else None,
                        worker_sha256=hashlib.sha256(Path('/opt/biel/service/modal_worker/remote_teacher.py').read_bytes()).hexdigest())


@app.cls(gpu=['L4', 'A10'], cpu=4, memory=24576, volumes={'/models': national.VOLUME},
         min_containers=0, max_containers=1, buffer_containers=0,
         scaledown_window=15, timeout=300)
class Native7B(NationalClass):
    """Existing national encoder. Keep its original autoscaling contract."""
    @modal.method()
    def encode_biel(self, crop_chw: bytes, width: int, height: int) -> dict:
        """Compatibility with the previous integrated class during rollout."""
        return _encode_biel(self, crop_chw, width, height)


@app.cls(gpu=['L4', 'A10'], cpu=4, memory=24576, volumes={'/models': national.VOLUME},
         min_containers=1, max_containers=1, buffer_containers=0,
         startup_timeout=180, scaledown_window=300, timeout=300)
class BielTeacher:
    """Dedicated warm Biel capacity; no national 7B initialization on a Biel call."""
    @modal.enter()
    def warm_model(self):
        _ensure_biel_worker(self)

    @modal.method()
    def encode_biel(self, crop_chw: bytes, width: int, height: int) -> dict:
        return _encode_biel(self, crop_chw, width, height)
