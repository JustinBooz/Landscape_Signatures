#!/usr/bin/env python3
"""Descriptive fixed-basis sensitivity; no semantic admission or purity claims."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / 'graph_pipeline/outputs_v2_vitl_iso/common_axis_panel_20260924'
OUT = PANEL / 'filter_sensitivity'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(x, y, w):
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[good], y[good], w[good]
    if not len(w):
        return dict(n=0, correlation=None, variance_ratio=None,
                    mean_shift_sd=None, rms_change_sd=None)
    w = w / w.sum()
    mx, my = w @ x, w @ y
    vx, vy = w @ ((x-mx)**2), w @ ((y-my)**2)
    return dict(n=len(w),
                correlation=float((w @ ((x-mx)*(y-my))) / np.sqrt(vx*vy)) if vx > 0 and vy > 0 else None,
                variance_ratio=float(vy/vx) if vx > 0 else None,
                mean_shift_sd=float((my-mx)/np.sqrt(vx)) if vx > 0 else None,
                rms_change_sd=float(np.sqrt((w @ ((y-x)**2))/vx)) if vx > 0 else None)


def main():
    x = np.array([-1., 0., 1.]); w = np.ones(3)
    assert np.isclose(metrics(x, x, w)['correlation'], 1)
    assert metrics(x, x, w)['rms_change_sd'] == 0
    assert np.isclose(metrics(x, 2*x, w)['variance_ratio'], 4)
    assert np.isclose(metrics(x, x+1, w)['mean_shift_sd'], np.sqrt(1.5))
    assert metrics(x, np.array([np.nan, 0., 1.]), w)['n'] == 2
    assert metrics(x, np.ones(3), w)['correlation'] is None
    receipt = json.loads((PANEL/'complete.json').read_text())
    assert receipt['complete']
    for name, digest in receipt['products'].items():
        assert sha(PANEL/name) == digest, name
    pool = pd.read_parquet(PANEL/'pool.parquet')
    assert pool.image_uid.is_unique and len(pool) == receipt['rows']
    base = np.load(PANEL/'rec_in_rec_K16.npy').astype(float)
    assert np.array_equal(base, np.load(PANEL/'rec_own_K16.npy'))
    weights = pool.scene_weight.to_numpy()
    groups = [('all', 'all', np.ones(len(pool), dtype=bool))]
    for col in ['source', 'fold']:
        groups += [(col, str(v), (pool[col] == v).to_numpy()) for v in sorted(pool[col].unique())]
    records = []
    for arm in ['iso', 'lo']:
        target = np.load(PANEL/f'{arm}_in_rec_K16.npy').astype(float)
        assert base.shape == target.shape == (len(pool), 16)
        for kind, name, mask in groups:
            for axis in range(16):
                records.append(dict(arm=arm, group_kind=kind, group=name,
                                    axis_1based=axis+1,
                                    **metrics(base[mask, axis], target[mask, axis], weights[mask])))
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(records)
    df.to_parquet(OUT/'metrics.parquet', index=False)
    whole = df[df.group_kind == 'all']
    summary = {}
    for arm in ['iso', 'lo']:
        a = whole[whole.arm == arm]
        summary[arm] = {c: dict(min=float(a[c].min()), median=float(a[c].median()), max=float(a[c].max()))
                        for c in ['correlation', 'variance_ratio', 'mean_shift_sd', 'rms_change_sd']}
    lines = ['# Fixed-basis filtering sensitivity', '',
             '35,825 shared photographs; saved scene weights. Scores use the full-reconstruction K16 basis.',
             'Retrospective caption-selected panel. Stability is not semantic cleanliness; variance ratios are score variances, not native variance removed.', '',
             '| Arm | Axis | Correlation | Variance ratio | Mean shift (SD) | RMS change (SD) |',
             '|---|---:|---:|---:|---:|---:|']
    for r in whole.itertuples():
        lines.append(f'| {r.arm} | {r.axis_1based} | {r.correlation:.4f} | {r.variance_ratio:.4f} | {r.mean_shift_sd:.4f} | {r.rms_change_sd:.4f} |')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    result = dict(complete=True, rows=len(pool), records=len(df), summary=summary,
                  panel_receipt_sha256=sha(PANEL/'complete.json'), script_sha256=sha(__file__),
                  spec_sha256=sha(ROOT/'v2/common_frame_filter_sensitivity_20260924.md'),
                  products={n: sha(OUT/n) for n in ['metrics.parquet', 'report.md']})
    (OUT/'complete.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
