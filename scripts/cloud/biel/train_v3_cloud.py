"""Portable adapter for the frozen, adopted eval3 recipe; no model/loss rewrite.

The upstream fit3 bytecode and _fit body run in a PRIVATE globals dictionary.
Explicit injected services: bounded thread readers (no fork after CUDA), a
dependency-bound training vocabulary, atomic JSON and enriched checkpoints.
The sole numerical adaptation is one checked AST call replacement in _fit:
global clip_grad_norm_(model.parameters(), 1) -> clip_isolated(model, 1).
Separate groups realize the adopted gradient isolation while retaining the
original clip-1 threshold; this is an explicit implementation choice.
No imported module/function globals or upstream files are monkeypatched.

Production uses train3.CFG exactly, the full frozen partition, and the five
original targets3 files in extras/v3_part_targets_full/. --prepare-vocab performs
only the train-row vocabulary pass and can run on CPU before GPU allocation.
Only this adapter's exact dependency receipt (or a bound latest checkpoint) can
reuse vocab_atoms.npy; upstream's global-ID-only vocab_binding.txt is ignored.
The standalone launcher pins BLAS/OpenMP to one thread before NumPy imports;
embedded callers must set those environment variables before starting Python.
"""
import argparse
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType, SimpleNamespace

if __name__ == '__main__':
    for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[_name] = '1'

import numpy as np
import torch

from common import digest, save_json, sha, verified_manifest
from tensor_store import TeacherFieldView, load_tensors

RECIPE = 'place_v3_20261012'
TARGET_DIR = 'extras/v3_part_targets_full'
TARGET_FILES = ('global_index.npy', 'part_raw_q.npy', 'part_raw_s.npy', 'part_raw_ok.npy', 'targets.json')
ADAPTATIONS = dict(
    trainer='upstream fit3; private dependency-injected namespace',
    readers='bounded ordered threads; no fork/CUDA/RNG in readers',
    vocabulary='train-only exact-dependency cache; no weak global-ID cache',
    outputs='atomic JSON; export metadata and progress at every checkpoint',
    clipping='separate disjoint content and remaining parameter groups, norm 1 each',
)


def import_v3(source):
    """Fail on stale imports from another checkout rather than silently mix code."""
    source = Path(source).resolve()
    expected = {k: source / f'{k}.py' for k in ('model', 'train', 'dataset')}
    expected.update({k: source / 'eval3' / f'{k}.py' for k in ('train3', 'data3', 'model3', 'targets3')})
    for name, path in expected.items():
        old = sys.modules.get(name)
        if old is not None and Path(old.__file__).resolve() != path:
            raise ValueError(f'already imported {name} from another source; use a fresh process')
    sys.path[:0] = [str(source / 'eval3'), str(source)]
    trainer = importlib.import_module('train3')
    for name, path in expected.items():
        if Path(sys.modules[name].__file__).resolve() != path:
            raise ValueError(f'v3 imported an unexpected source for {name}')
    if trainer.RECIPE != RECIPE:
        raise ValueError('unexpected v3 recipe')
    return trainer


def _entry(man, name):
    if Path(name).is_absolute() or '..' in Path(name).parts or name not in man['files']:
        raise ValueError(f'input is not sealed in bundle manifest: {name}')
    return man['files'][name]


def _rows(rows, n, label):
    a = np.asarray(rows)
    if a.ndim != 1 or a.dtype.kind not in 'iu' or not len(a):
        raise ValueError(f'{label} rows must be nonempty one-dimensional integer IDs')
    if a.min() < 0 or a.max() >= n:
        raise ValueError(f'{label} row out of range')
    if len(np.unique(a)) != len(a):
        raise ValueError(f'duplicate {label} rows')
    return a


def _partition(part, global_index):
    gi = np.asarray(global_index)
    if gi.ndim != 1 or gi.dtype.kind not in 'iu' or len(np.unique(gi)) != len(gi):
        raise ValueError('duplicate or invalid tensor global identities')
    if part.global_index.duplicated().any():
        raise ValueError('duplicate partition global identities')
    if not np.array_equal(part.global_index.to_numpy(), gi):
        raise ValueError('partition / tensor row order mismatch')
    if not part.split.isin(['train', 'val', 'test', 'excluded']).all():
        raise ValueError('unknown or missing frozen split')
    eligible = part[part.split != 'excluded']
    if 'observation_id' in part and part.observation_id.duplicated().any():
        raise ValueError('duplicate observation identities')
    # Read metadata only, including the sealed outer test; never its teachers.
    for key in ('pixel_sha256', 'source_capture_group', 'source_view_group',
                'recorded_sequence_group', 'capture_component', 'block'):
        if key in eligible:
            known = eligible[eligible[key].notna() & eligible[key].ne('')]
            if (known.groupby(key).split.nunique() > 1).any():
                raise ValueError(f'frozen split leakage: {key}')
            if key == 'pixel_sha256' and known[key].duplicated().any():
                raise ValueError('duplicate eligible pixel identities')
    tr = _rows(np.flatnonzero(part.split == 'train'), len(gi), 'train')
    va = _rows(np.flatnonzero(part.split == 'val'), len(gi), 'validation')
    return tr, va


def load_bundle(bundle, *, expected_rows=278751, expected_grid=33):
    """Stat-verified immutable copy; strict target order, schema and provenance.

    expected_* overrides exist solely for synthetic loader checks; the CLI always
    requires the complete 278,751 native33 rows and all 64 atom coefficients.
    """
    import pandas as pd
    root = Path(bundle).resolve()
    man = verified_manifest(root)
    if man.get('diagnostic') or man.get('rows') != expected_rows or man.get('grid') != expected_grid:
        raise ValueError('requires the frozen full-population v3 bundle')
    for name in ('tensors.json', 'teacher_index.json', 'metadata/partition.parquet'):
        _entry(man, name)
    spec = json.loads((root / 'tensors.json').read_text())
    for field in spec.values():
        if not isinstance(field, str) and (field.get('kind') != 'teacher_checkpoint_view'
                                          or field.get('index') != 'teacher_index.json'):
            raise ValueError('teacher views must use the target-bound teacher_index.json')
        _entry(man, field if isinstance(field, str) else field['index'])
    T = load_tensors(root)
    if T['e_cell'].shape != (expected_rows, expected_grid ** 2):
        raise ValueError('tensor grid/population mismatch')
    if T['atom_ids_raw'].shape != (expected_rows, expected_grid ** 2, 64) or T['atom_act'].shape != T['atom_ids_raw'].shape:
        raise ValueError('requires all 64 atom coefficients')
    checked = set()
    for value in T.values():
        if value.shape[0] != expected_rows:
            raise ValueError('tensor row count mismatch')
        if isinstance(value, TeacherFieldView) and id(value.index) not in checked:
            checked.add(id(value.index))
            for row in value.index:
                _entry(man, row['file'])
    part = pd.read_parquet(root / 'metadata/partition.parquet')
    tr, va = _partition(part, T['global_index'])
    target_entries = {name: _entry(man, f'{TARGET_DIR}/{name}') for name in TARGET_FILES}
    rec = json.loads((root / TARGET_DIR / 'targets.json').read_text())
    if rec.get('recipe') != RECIPE or rec.get('rows') != expected_rows or rec.get('layer') != 12:
        raise ValueError('part target recipe/population/layer mismatch')
    if rec.get('source', {}).get('teacher_index_sha256') != _entry(man, 'teacher_index.json')['sha256']:
        raise ValueError('part targets belong to another teacher_index')
    for name in TARGET_FILES[:-1]:
        if rec.get('files', {}).get(name) != target_entries[name]['sha256']:
            raise ValueError(f'part target file binding mismatch: {name}')
    gi = np.load(root / TARGET_DIR / 'global_index.npy', mmap_mode='r', allow_pickle=False)
    if gi.dtype != T['global_index'].dtype or not np.array_equal(gi, T['global_index']):
        raise ValueError('part target global_index order mismatch; no implicit reordering')
    if rec.get('global_index_sha256') != hashlib.sha256(np.ascontiguousarray(gi).tobytes()).hexdigest():
        raise ValueError('part target global_index checksum mismatch')
    for key, shape, dtype in (
        ('part_raw_q', (expected_rows, 8, 1024), np.int8),
        ('part_raw_s', (expected_rows, 8), np.float16),
        ('part_raw_ok', (expected_rows, 8), np.bool_),
    ):
        value = np.load(root / TARGET_DIR / f'{key}.npy', mmap_mode='r', allow_pickle=False)
        if value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError(f'part target schema mismatch: {key}')
        T[key] = value
    scales = T['part_raw_s']
    if not np.isfinite(scales).all() or (scales < 0).any() or (T['part_raw_ok'] & (scales <= 0)).any():
        raise ValueError('invalid part target scales/validity')
    identity = dict(kind='frozen_full_v3', manifest_sha256=sha(root / 'manifest.json'),
                    manifest=digest(man), teacher_index_sha256=man['files']['teacher_index.json']['sha256'],
                    partition_sha256=man['files']['metadata/partition.parquet']['sha256'],
                    targets={name: entry['sha256'] for name, entry in target_entries.items()},
                    rows=expected_rows, grid=expected_grid)
    return T, tr, va, identity, part


def _bounded_map(fn, items, workers, depth):
    """Ordered results; at most depth submitted batches, including the yielded one."""
    if not workers:
        yield from map(fn, items)
        return
    pool = ThreadPoolExecutor(max_workers=min(workers, depth), thread_name_prefix='biel-v3-read')
    pending = deque()
    it = iter(items)
    exhausted = False
    try:
        while True:
            while not exhausted and len(pending) < depth:
                item = next(it, None)
                if item is None:
                    exhausted = True
                else:
                    pending.append(pool.submit(fn, item))
            if not pending:
                break
            future = pending.popleft()
            result = future.result()
            del future
            yield result
            del result
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


class ThreadPrefetcher:
    """Exact D3.batch_numpy in CPU reader threads; D3.to_device stays in trainer.

    These reads perform indexing/stacking, not BLAS, RNG, torch or CUDA work.
    Every archive access opens its own NPZ handle. Pools cannot fork an already
    initialized CUDA runtime, and data never gets copied into child processes.
    """
    def __init__(self, T, vocab, workers=6, depth=8, *, data3):
        self.T, self.vocab, self.workers, self.depth, self.data3 = T, vocab, workers, depth, data3
        self.stream = None
        self.closed = False

    def batches(self, idx_list):
        if self.closed or self.stream is not None:
            raise RuntimeError('reader closed or already active')
        self.stream = _bounded_map(lambda ii: self.data3.batch_numpy(self.T, ii, self.vocab),
                                   idx_list, self.workers, self.depth)
        try:
            yield from self.stream
        finally:
            self.stream.close()
            self.stream = None

    def close(self):
        self.closed = True
        if self.stream is not None:
            self.stream.close()


def clip_isolated(model, max_norm=1.0):
    """Content update scale is independent of auxiliary gradient magnitudes."""
    content = list(model.content_parameters())
    all_params = list(model.parameters())
    ids = {id(p) for p in content}
    if len(ids) != len(content) or not ids or not ids <= {id(p) for p in all_params}:
        raise ValueError('invalid content clipping group')
    remaining = [p for p in all_params if id(p) not in ids]
    return (torch.nn.utils.clip_grad_norm_(content, max_norm),
            torch.nn.utils.clip_grad_norm_(remaining, max_norm))


def _isolated_fit_function(original, namespace):
    """Checked single-call adaptation, visibly recorded in every binding receipt."""
    lines, first = inspect.getsourcelines(original)
    tree = ast.parse(''.join(lines))
    expected = ast.dump(ast.parse('torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)', mode='eval').body)
    replacements = []

    class ReplaceClip(ast.NodeTransformer):
        def visit_Call(self, node):
            if ast.dump(node) == expected:
                replacements.append(node)
                return ast.copy_location(ast.Call(func=ast.Name(id='clip_isolated', ctx=ast.Load()),
                                                 args=[ast.Name(id='model', ctx=ast.Load()), ast.Constant(1.0)], keywords=[]), node)
            return self.generic_visit(node)

    tree = ReplaceClip().visit(tree)
    if len(replacements) != 1:
        raise ValueError('upstream _fit clipping changed; adapter review required')
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    exec(compile(tree, inspect.getsourcefile(original), 'exec'), namespace)
    return namespace[original.__name__]


def _clone(fn, namespace):
    return FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)


def fit(T, tr, va, cfg, source, out, identity, device='cpu', *, workers=6, depth=8,
        checkpoint_seconds=300, stop_after_batches=None, prepare_only=False,
        _allow_test_config=False, log=print):
    """Use the original fit loop and fixed loss sampling, with isolated clipping.

    Synthetic CPU tests may explicitly use a tiny cfg. Production cannot change
    CFG, subset validation, cap training rows, or load a pre-v3 checkpoint.
    """
    trainer = import_v3(source)
    cfg = deepcopy(trainer.CFG if cfg is None else cfg)
    if cfg.get('recipe') != RECIPE or cfg.get('stop_rule') != 'v2':
        raise ValueError('requires adopted v3 recipe and fixed-mask v2 stopping')
    if cfg != trainer.CFG and not _allow_test_config:
        raise ValueError('production v3 CFG is fixed')
    if _allow_test_config and torch.device(device).type != 'cpu':
        raise ValueError('synthetic configuration is CPU-only')
    for name, value, low in (('workers', workers, 0), ('depth', depth, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= 8:
            raise ValueError(f'{name} must be an integer in [{low}, 8]')
    n, cells = T['e_cell'].shape
    grid = int(round(cells ** .5))
    if grid * grid != cells:
        raise ValueError('requires square token grid')
    tr, va = _rows(tr, n, 'train'), _rows(va, n, 'validation')
    if np.intersect1d(tr, va).size:
        raise ValueError('overlapping train/validation rows')
    gi = np.asarray(T['global_index'])
    if gi.shape != (n,) or len(np.unique(gi)) != n:
        raise ValueError('duplicate or misaligned global identities')
    trainer.M.set_grid(grid)
    identity = dict(identity, cloud_adapter=dict(
        adaptations=ADAPTATIONS, workers=workers, depth=depth, synthetic=bool(_allow_test_config),
        source={name: sha(Path(__file__).with_name(name))
                for name in ('train_v3_cloud.py', 'tensor_store.py', 'common.py')}))
    original = trainer.__dict__
    namespace = dict(original)
    vocabulary = [None]
    started = time.monotonic()
    wall_before = [0.]

    def vocab_for_fit(tensors, rows, folder, binding, reader_count, write_log):
        path = folder / 'latest.pt'
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=False)
            if saved.get('binding') != binding or saved.get('recipe') != RECIPE:
                raise ValueError('RESUME REFUSED: checkpoint binding/recipe differs')
            atoms = saved['vocab_atoms']
            wall_before[0] = saved.get('wall_seconds', 0.)
        else:
            vp, receipt = folder / 'vocab_atoms.npy', folder / 'vocab_dependencies.json'
            dependency = dict(binding=binding, train_rows_sha256=trainer.D3.sha_array(rows),
                              global_index_sha256=trainer.D3.sha_array(gi))
            cached = json.loads(receipt.read_text()) if receipt.exists() else {}
            if vp.exists() and cached.get('dependency') == dependency and cached.get('sha256') == sha(vp):
                atoms = np.load(vp, allow_pickle=False)
            else:
                # Clone only this pure reader's _G binding; never set D3._G.
                read = _clone(trainer.D3._vocab_chunk, dict(trainer.D3.__dict__, _G={'T': tensors}))
                chunks = (rows[s:s + 64] for s in range(0, len(rows), 64))
                present = np.zeros(32769, bool)
                for flags in _bounded_map(read, chunks, reader_count, depth):
                    present |= flags
                atoms = np.flatnonzero(present[:32768])
                tmp = vp.with_suffix('.npy.tmp')
                with tmp.open('wb') as f:
                    np.save(f, atoms, allow_pickle=False); f.flush(); os.fsync(f.fileno())
                os.replace(tmp, vp)
                save_json(receipt, dict(dependency=dependency, sha256=sha(vp)))
                write_log(f'vocabulary: {len(atoms)} atoms from {len(rows)} training rows; exact dependency receipt saved')
        if (np.asarray(atoms).ndim != 1 or not len(atoms) or np.asarray(atoms).dtype.kind not in 'iu'
                or np.min(atoms) < 0 or np.max(atoms) >= 32768 or not np.array_equal(np.unique(atoms), atoms)):
            raise ValueError('invalid cached training vocabulary')
        vocabulary[0] = trainer.TR.VocabMap(np.asarray(atoms)[None, :], np.ones(1, bool))
        return vocabulary[0]

    def checkpoint(path, state, model, opt, rng, vrng):
        state.update(cfg=deepcopy(cfg), mode='place_v3', grid=grid, vocab_atoms=vocabulary[0].atoms.copy(),
                     recipe=RECIPE, identity=identity, adaptations=ADAPTATIONS,
                     row_counts=dict(train=len(tr), val=len(va)),
                     wall_seconds=wall_before[0] + time.monotonic() - started)
        trainer.checkpoint(path, state, model, opt, rng, vrng)
        save_json(Path(path).parent / 'curves.json', state['curves'])
        save_json(Path(path).parent / 'progress.json', dict(
            recipe=RECIPE, binding=state['binding'], epoch=state['epoch'], phase=state['phase'],
            cursor=state['cursor'], total_rows=state['row_counts'][state['phase']],
            row_counts=state['row_counts'], batches=state['batches'], rows_seen=state['rows_seen'],
            wall_seconds=state['wall_seconds'], done=state['done'], best_epoch=state['best_epoch']))

    namespace.update(
        _vocab=vocab_for_fit, checkpoint=checkpoint, wjson=save_json, clip_isolated=clip_isolated,
        D3=SimpleNamespace(sha_array=trainer.D3.sha_array, to_device=trainer.D3.to_device,
                           Prefetcher=lambda *a, **k: ThreadPrefetcher(*a, **k, data3=trainer.D3)),
    )
    _isolated_fit_function(trainer._fit, namespace)
    if prepare_only:
        def prepare(T, tr, va, cfg, out, identity, binding, device, workers, depth, checkpoint_seconds, stop_after_batches, log):
            return vocab_for_fit(T, tr, out, binding, workers, log)
        namespace['_fit'] = prepare
    fit3 = _clone(trainer.fit3, namespace)
    return fit3(T, tr, va, cfg, Path(out), identity, torch.device(device), workers=workers, depth=depth,
                checkpoint_seconds=checkpoint_seconds, stop_after_batches=stop_after_batches, log=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--source', default='source/place_model', help='sealed path relative to bundle')
    ap.add_argument('--config', help='name in configs/ or sealed relative path; must equal train3.CFG')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--checkpoint-seconds', type=float, default=300)
    ap.add_argument('--stop-after-batches', type=int)
    ap.add_argument('--prepare-vocab', action='store_true')
    args = ap.parse_args()
    T, tr, va, identity, _ = load_bundle(args.bundle)
    man = verified_manifest(args.bundle)
    if Path(args.source).is_absolute() or '..' in Path(args.source).parts:
        raise ValueError('source must be a sealed relative bundle path')
    source = args.bundle / args.source
    files = sorted(source.rglob('*.py'))
    if not files:
        raise ValueError('missing packaged v3 source')
    for path in files:
        entry = _entry(man, path.relative_to(args.bundle).as_posix())
        if sha(path) != entry['sha256']:
            raise ValueError(f'packaged source checksum mismatch: {path.name}')
    cfg = None
    if args.config:
        name = f'configs/{args.config}' if len(Path(args.config).parts) == 1 else args.config
        entry = _entry(man, name)
        if sha(args.bundle / name) != entry['sha256']:
            raise ValueError('config checksum mismatch')
        cfg = json.loads((args.bundle / name).read_text())
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    result = fit(T, tr, va, cfg, source, args.out, identity,
                 'cpu' if args.prepare_vocab else args.device, workers=args.workers, depth=args.depth,
                 checkpoint_seconds=args.checkpoint_seconds, stop_after_batches=args.stop_after_batches,
                 prepare_only=args.prepare_vocab)
    return 75 if result is None else 0


if __name__ == '__main__':
    sys.exit(main())
