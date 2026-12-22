"""Load implementation certificates only while their code and test receipts match.

Does not alter the scientific contract or certify anything merely because a
module exists. A missing/stale certificate keeps its production gate closed.
"""
import hashlib
import json
from pathlib import Path
from . import config as C

CERTIFICATE = C.GP.parent / 'v2_data' / 'logs' / 'mlaxes_20261002_amendment_certification.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_certifications(path=CERTIFICATE):
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    loaded = []
    for name, cert in data.get('items', {}).items():
        if name not in C.PENDING or cert.get('status') != 'passed':
            continue
        files = cert.get('files', {})
        checks = cert.get('checks', {})
        if not files or not checks.get('cpu_passed') or not checks.get('cuda_passed'):
            continue
        if not all(Path(p).is_file() and sha(p) == h for p,h in files.items()):
            continue
        if cert.get('amendment_sha256') != C.amendment_sha256():
            continue
        C.certify_amendment(name, dict(path=str(path), item=name, certificate_sha256=sha(path)))
        loaded.append(name)
    return loaded
