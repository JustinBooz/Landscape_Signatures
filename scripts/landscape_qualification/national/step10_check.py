#!/usr/bin/env python3
"""Independent, bounded readback of completed Step 10 pilot artifacts.

No producer numerical function is imported and no inference or effect test runs.
The two lexical sample captures are fixed by source width (1024, 1664).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
PILOT = BASE / 'step10_pilot_20261231'
TEACHER = PILOT / 'measurement'
NATIVE = PILOT / 'native'
OLD_TEACHER = BASE / 'step9_repeat_validation_20261230/measurement'
OLD_NATIVE = BASE / 'step9_native7b_replication_20261230/extraction'
READ_LIMIT = 2 * 1024**3
JSON_LIMIT = 1 * 1024**2


class ReadBudget:
    def __init__(self) -> None:
        self.charged_bytes = 0
        self.paths: list[str] = []

    def charge(self, path: Path, multiplier: int = 1) -> None:
        size = path.stat().st_size
        charge = size * multiplier
        if self.charged_bytes + charge > READ_LIMIT:
            raise RuntimeError(f'2 GiB read budget would be exceeded at {path}')
        self.charged_bytes += charge
        self.paths.append(str(path))

    def json(self, path: Path) -> dict:
        if path.stat().st_size > JSON_LIMIT:
            raise ValueError(f'JSON exceeds 1 MiB bound: {path}')
        self.charge(path)
        return json.loads(path.read_bytes())

    def npz(self, path: Path) -> dict[str, np.ndarray]:
        # Charge twice for zip metadata/seeks plus full member decompression.
        self.charge(path, 2)
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def npy(self, path: Path) -> np.ndarray:
        self.charge(path)
        return np.load(path, allow_pickle=False)

    def tensor(self, path: Path):
        self.charge(path)
        import torch
        return torch.load(path, map_location='cpu', weights_only=True)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compare_arrays(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    keys_a, keys_b = set(a), set(b)
    rows = {}
    for key in sorted(keys_a & keys_b):
        left, right = a[key], b[key]
        shape_dtype = left.shape == right.shape and left.dtype == right.dtype
        exact = bool(shape_dtype and left.tobytes() == right.tobytes())
        row = {'shape': list(left.shape), 'dtype': str(left.dtype),
               'shape_dtype_equal': bool(shape_dtype), 'exact_bytes_equal': exact}
        if shape_dtype and not exact and left.dtype.kind in 'fc':
            finite = np.isfinite(left) & np.isfinite(right)
            row['finite_pattern_equal'] = bool(np.array_equal(np.isfinite(left), np.isfinite(right)))
            row['max_abs_finite_difference'] = (float(np.max(np.abs(left[finite].astype(np.complex128)
                                                                    - right[finite].astype(np.complex128))))
                                                if finite.any() else None)
        rows[key] = row
    return {'keys_equal': keys_a == keys_b, 'only_old': sorted(keys_a-keys_b),
            'only_new': sorted(keys_b-keys_a), 'fields': rows,
            'exact_all': bool(keys_a == keys_b and all(r['exact_bytes_equal'] for r in rows.values()))}


def selected_captures(rows: list[dict]) -> list[dict]:
    selected = []
    for width in (1024, 1664):
        candidates = sorted((r for r in rows if r['source_wh'][0] == width), key=lambda r: r['key'])
        if not candidates:
            raise ValueError(f'No pilot capture at source width {width}')
        selected.append(candidates[0])
    if selected[0]['key'] == selected[1]['key']:
        raise ValueError('Expected two distinct width-stratum captures')
    return selected


def check_receipts(budget: ReadBudget, rows: list[dict]) -> dict:
    teacher_run = budget.json(TEACHER/'run_receipt.json')
    native_run = budget.json(NATIVE/'run_receipt.json')
    plan = budget.json(TEACHER/'plan.json')
    if (teacher_run.get('status') != 'complete' or native_run.get('status') != 'complete'
            or plan.get('schema') != 'step10_pilot_plan/1' or
            plan.get('capture_keys') != [r['key'] for r in rows] or
            teacher_run.get('capture_count') != 48 or teacher_run.get('face_count') != 384 or
            native_run.get('totals',{}).get('captures') != 48 or
            native_run.get('totals',{}).get('faces') != 384 or
            len(native_run.get('capture_receipts',[])) != 48):
        raise ValueError('Run/plan count, status, or ordered population differs')
    teacher_units = native_faces = native_captures = 0
    all_teacher_statuses: dict[str,int] = {}
    new_bytes = 0
    teacher_phase_elapsed = 0.
    for row in rows:
        key = row['key']; key_sha = sha(key.encode())
        for phase in (0,45):
            d = TEACHER/'units'/key_sha/'w1024'/f'p{phase:03d}'
            rec = budget.json(d/'receipt.json')
            inp = budget.json(d/'input.json')
            if (rec.get('schema') != 'step10_pilot_unit/1' or rec.get('status') != 'complete'
                    or rec.get('capture_key') != key or rec.get('phase_deg') != phase or
                    inp.get('capture_key') != key or len(inp.get('faces',[])) != 4 or
                    len(rec.get('faces',[])) != 4 or len(rec.get('statuses',[])) != 4):
                raise ValueError(f'Teacher unit identity/count differs: {d}')
            teacher_units += 1
            teacher_phase_elapsed += float(rec['elapsed_seconds_including_readback'])
            for status in rec['statuses']:
                all_teacher_statuses[status] = all_teacher_statuses.get(status,0)+1
        nrec = budget.json(NATIVE/'receipts'/f'{key_sha}.json')
        if (nrec.get('schema') != 'step10_native_capture/1' or nrec.get('capture_key') != key
                or len(nrec.get('faces',[])) != 8):
            raise ValueError(f'Native capture identity/count differs: {key}')
        expected_slots = {(p,s) for p in (0,45) for s in range(4)}
        if {(f['phase_deg'],f['slot']) for f in nrec['faces']} != expected_slots:
            raise ValueError(f'Native face coverage differs: {key}')
        native_faces += len(nrec['faces']); native_captures += 1
        new_bytes += sum(int(f['output_bytes']) for f in nrec['faces']) + int(nrec['moments_bytes'])
    if teacher_units != 96 or native_faces != 384 or native_captures != 48:
        raise ValueError('All-48 receipt coverage differs')
    if sum(all_teacher_statuses.values()) != 384:
        raise ValueError('Teacher status coverage differs')
    nt = native_run['totals']
    if new_bytes != int(nt['compressed_bytes']):
        raise ValueError('Native summed compressed bytes differ from run total')
    if sum(int(x['prepared_face_file_bytes']) for x in teacher_run['capture_preparation']) < 0:
        raise ValueError('Invalid prepared-face byte accounting')
    return {'teacher_units':teacher_units,'teacher_statuses':all_teacher_statuses,
            'native_captures':native_captures,'native_faces':native_faces,
            'native_compressed_bytes_receipts':new_bytes,
            'teacher_unit_elapsed_sum_seconds_nested':teacher_phase_elapsed,
            'teacher_run_elapsed_seconds_outer':teacher_run['elapsed_seconds_including_startup_and_readback'],
            'native_run_elapsed_seconds_outer':native_run['timings_seconds']['total'],
            'teacher_process_io_delta_bytes_outer':teacher_run['process_io_delta_bytes'],
            'native_process_io_delta_bytes_outer':native_run['process_io_delta'],
            'native_logical_uncompressed_bytes':nt['logical_uncompressed_bytes'],
            'native_logical_readback_bytes':nt['logical_readback_bytes'],
            'note':'Nested per-unit timings and logical payload/readback counts are not added to outer elapsed or process I/O.'}


def check_sample(budget: ReadBudget, row: dict) -> dict:
    key = row['key']; key_sha = sha(key.encode())
    teacher_results = []
    native_results = []
    for phase in (0,45):
        new_unit = TEACHER/'units'/key_sha/'w1024'/f'p{phase:03d}'
        old_unit = OLD_TEACHER/'units'/key_sha/'w1024'/f'p{phase:03d}'
        new_input = budget.json(new_unit/'input.json')
        old_input = budget.json(old_unit/'input.json')
        if new_input['capture_key'] != key or old_input['capture_key'] != key:
            raise ValueError('Teacher input capture identity differs')
        png_rows = []
        for slot in range(4):
            new_face, old_face = new_input['faces'][slot], old_input['faces'][slot]
            if new_face['slot'] != slot or old_face['slot'] != slot:
                raise ValueError('Face order differs')
            new_png = Path(new_face['path'])
            budget.charge(new_png)
            with Image.open(new_png) as im:
                rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
            actual_rgb = sha(rgb.tobytes())
            if rgb.shape != (518,518,3):
                raise ValueError(f'Prepared PNG shape differs: {new_png}')
            png_rows.append({'slot':slot,'new_rgb_sha256':new_face['rgb_sha256'],
                             'old_rgb_sha256':old_face['rgb_sha256'],
                             'decoded_new_rgb_sha256':actual_rgb,
                             'exact_equal':actual_rgb==new_face['rgb_sha256']==old_face['rgb_sha256']})
        visual = compare_arrays(budget.npz(old_unit/'visual.npz'), budget.npz(new_unit/'visual.npz'))
        moments = compare_arrays(budget.npz(old_unit/'moments.npz'), budget.npz(new_unit/'moments.npz'))
        teacher_results.append({'phase_deg':phase,'prepared_png_rgb':png_rows,
                                'visual':visual,'moments':moments})
        for slot in range(4):
            old_dir = OLD_NATIVE/'faces'/key_sha/f'p{phase:03d}'/f'f{slot}'
            new_file = NATIVE/'faces'/key_sha/f'p{phase:03d}'/f'f{slot}.npz'
            saved = budget.npz(new_file)
            if set(saved) != {'patch_bf16_bits','regional_float32'}:
                raise ValueError(f'New native fields differ: {new_file}')
            old_patch = budget.tensor(old_dir/'patch_tokens.pt')
            old_region = budget.npy(old_dir/'regional.npy')
            import torch
            if old_patch.dtype != torch.bfloat16 or tuple(old_patch.shape)!=(1,1089,4096):
                raise ValueError(f'Old native patch contract differs: {old_dir}')
            old_bits = old_patch.contiguous().view(torch.int16).numpy().view(np.uint16)
            got_bits = saved['patch_bf16_bits']
            got_region = saved['regional_float32']
            native_results.append({'phase_deg':phase,'slot':slot,
                'patch_shape_dtype_equal':bool(got_bits.shape==old_bits.shape and got_bits.dtype==old_bits.dtype),
                'patch_bits_exact':bool(got_bits.shape==old_bits.shape and got_bits.dtype==old_bits.dtype and
                                        got_bits.tobytes()==old_bits.tobytes()),
                'regional_shape_dtype_equal':bool(got_region.shape==old_region.shape and got_region.dtype==old_region.dtype),
                'regional_float32_exact':bool(got_region.shape==old_region.shape and got_region.dtype==old_region.dtype and
                                                got_region.tobytes()==old_region.tobytes())})
    return {'capture_key':key,'source_width':row['source_wh'][0],
            'teacher':teacher_results,'native':native_results,
            'all_prepared_rgb_exact':all(f['exact_equal'] for u in teacher_results for f in u['prepared_png_rgb']),
            'all_visual_exact':all(u['visual']['exact_all'] for u in teacher_results),
            'all_moments_exact':all(u['moments']['exact_all'] for u in teacher_results),
            'all_native_patch_bits_exact':all(f['patch_bits_exact'] for f in native_results),
            'all_native_regional_exact':all(f['regional_float32_exact'] for f in native_results)}


def main() -> None:
    budget = ReadBudget()
    manifest = budget.json(PILOT/'pilot_manifest.json')
    rows = manifest['captures']
    if manifest.get('schema') != 'step9_repeat_measure_manifest/1' or len(rows)!=48:
        raise ValueError('Pilot manifest differs')
    selected = selected_captures(rows)
    coverage = check_receipts(budget, rows)
    samples = [check_sample(budget, row) for row in selected]
    result = {'schema':'step10_independent_readback/1','status':'complete',
              'read_budget_bytes':READ_LIMIT,'charged_read_bytes_conservative':budget.charged_bytes,
              'sample_rule':'lexical first capture at each native source width: 1024 and 1664',
              'coverage':coverage,'samples':samples,
              'all_sample_parity_exact':all(all(s[k] for k in
                  ('all_prepared_rgb_exact','all_visual_exact','all_moments_exact',
                   'all_native_patch_bits_exact','all_native_regional_exact')) for s in samples),
              'scope':'artifact parity and receipt coverage only; no inference or effect estimation'}
    json.dump(result,sys.stdout,indent=2,sort_keys=True,allow_nan=False)
    print()


if __name__=='__main__':
    main()
