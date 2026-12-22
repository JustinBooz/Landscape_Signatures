#!/usr/bin/env python3
"""run_acquisition under a no-network, no-pixel guard (a22: the actual G2-DX preflight and G2-P plan). In this process, refused before any byte
moves:
  - every DNS lookup and socket connect;
  - every tarfile / PIL / cv2 image open;
  - every Python-level file open under a protected corpus root, except the files named as allowed (the images ledger parquet, whose digest is
    pinned).
Any attempt raises, so the stage fails rather than reading. A completed stage therefore made no request and read no pixel.

  run_guarded.py --protect ROOT [--allow FILE ...] -- --recipe R --out OUT STAGE"""
import builtins, io, json, socket, sys, tarfile
from pathlib import Path

argv = sys.argv[1:]; cut = argv.index('--'); own, rest = argv[:cut], argv[cut + 1:]
roots, allow = [], set()
while own:
    k = own.pop(0); v = own.pop(0)
    if k == '--protect': roots.append(str(Path(v).resolve()))
    elif k == '--allow': allow.add(str(Path(v).resolve()))
    else: sys.exit(f'unknown option {k}')
ATTEMPTS = []


def refuse(what):
    def f(*a, **k): ATTEMPTS.append(what); raise PermissionError(f'guarded run: {what} attempted: refused')
    return f


socket.getaddrinfo = refuse('network lookup'); socket.socket.connect = refuse('network connect'); socket.create_connection = refuse('network connect'); tarfile.open = refuse('tar open')
_open = builtins.open


def guarded_open(file, *a, **k):
    if isinstance(file, (str, bytes, Path)):
        p = str(Path(file if not isinstance(file, bytes) else file.decode()).resolve())
        if any(p == r or p.startswith(r + '/') for r in roots) and p not in allow: ATTEMPTS.append(f'open {p}'); raise PermissionError(f'guarded run: open of protected corpus path {p}: refused')
    return _open(file, *a, **k)


builtins.open = guarded_open; io.open = guarded_open
import PIL.Image as PI
PI.open = refuse('image decode')
try:
    import cv2; cv2.imread = refuse('image decode')
except ImportError: pass
sys.argv = ['run_acquisition.py', *rest]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_acquisition
run_acquisition.main()
print(json.dumps(dict(guard='no-network / no-pixel', protected=roots, allowed=sorted(allow), refused_attempts=ATTEMPTS)), flush=True)
