"""teacher_local.load_assets must be the frozen teacher_engine.load_assets except the cloud GPU-name guard (source comparison, no model load)."""
import ast
from pathlib import Path

FROZEN = Path('/home/jubooz/landscape_signatures/scripts/cloud/biel/teacher_engine.py')
LOCAL = Path('/home/jubooz/landscape_signatures/scripts/biel_visual_graph/teacher_local.py')
GUARD = {"if expected_gpu not in ('H100','L40S'):", "raise ValueError('unregistered GPU type')",
         "if device.startswith('cuda') and (not torch.cuda.is_available() or expected_gpu not in torch.cuda.get_device_name(device)):",
         "raise ValueError('cloud engine requires the explicitly selected GPU')"}


def body_lines(path, name):
    src = path.read_text(); tree = ast.parse(src); fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name][0]
    lines = ast.get_source_segment(src, fn).splitlines()[1:]; doc = ast.get_docstring(fn) or ''
    out = [l.strip() for l in lines if l.strip() and not l.strip().startswith('#')]
    return [l for l in out if l not in set(x.strip() for x in doc.splitlines()) and not l.startswith(('"""', "'''"))]


def test_local_loader_is_the_frozen_loader_minus_the_cloud_guard():
    frozen = [l for l in body_lines(FROZEN, 'load_assets') if l not in GUARD]
    local = [l.replace('TE.bind_caches', 'bind_caches').replace('TE.portable_tower', 'portable_tower').replace('TE.TeacherEngine', 'TeacherEngine') for l in body_lines(LOCAL, 'load_assets')]
    missing = [l for l in frozen if l not in local]
    assert not missing, missing
    added = [l for l in local if l not in frozen]
    allowed = {"sys.path.insert(0, str(CLOUD))", 'import torch', 'import pandas as pd', 'import numpy as np', 'import inspect', 'import teacher_engine as TE', 'from common import asset_snapshot, sha', 'from teacher_core import MASK_ROLES',
               "if not device.startswith('cuda') or admission is None or not torch.cuda.is_available():", "raise ValueError('the local teacher needs an admitted card (MoGe-3 has no CPU path)')"}
    assert set(added) <= allowed, set(added) - allowed
