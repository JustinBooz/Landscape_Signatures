#!/usr/bin/env python
"""One-screen status of Biel campaign 2 (two lanes): elapsed time, chain progress, caches, read-out runs, cards."""
import json, re, subprocess, sys, time
from pathlib import Path
O = Path('/home/jubooz/landscape_signatures/v2_data/biel_field_campaign2_20261016'); L = O / 'logs'
def j(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return {}
print('campaign2 status', time.strftime('%m-%d %H:%M'))
for lane in ('4090', '5090'):
    t = (L / f'lane_{lane}.log').read_text() if (L / f'lane_{lane}.log').exists() else ''; start = re.search(r'\[campaign2/\d+ (\d\d-\d\d \d\d:\d\d:\d\d)\] lane', t); last = t.strip().splitlines()[-1][:150] if t.strip() else '(no log yet)'
    units = [f'biel-field-campaign2-{lane}'] + ([f'biel-field-campaign2-{lane}r'] if lane == '4090' else [])   # 10-17 14:17: the 4090 read-out unit (EXTERNAL_1 absent)
    act = ', '.join(f"{u.split('-')[-1]} {subprocess.run(['systemctl', '--user', 'is-active', u + '.service'], capture_output=True, text=True).stdout.strip()}" for u in units); print(f'  lane {lane}: unit {act}; started {start.group(1) if start else "?"}; last: {last}')
for f in sorted(O.glob('fits/*')):
    st = j(f / 'status.json'); pg = j(f / 'progress.json'); cv = j(f / 'curves.json') if (f / 'curves.json').exists() else []
    if st.get('status') == 'fit_complete': print(f"  fit {f.name}: DONE best {st['best_epoch']} ({st['stopped_by']}), {st['epochs_run']} epochs, {st['seconds']/3600:.1f} h")
    elif pg: print(f"  fit {f.name}: epoch {pg['epoch']} {pg['phase']} {pg['cursor']}/{pg['total_rows']} best {pg['best_epoch']} ({len(cv)} epochs done, {pg['seconds']/3600:.1f} h)")
for c in sorted(O.glob('cache/*')):
    m = j(c / 'manifest.json'); print(f"  cache {c.name}: {m.get('status')} {len(m.get('chunks', []))} chunks support {m.get('code_support')} {'diag' if (c / 'diagnostics.json').exists() else ''}")
for r in sorted(O.glob('readout/*')):
    heads = [h.name for h in (r / 'heads').glob('*') if (h / 'status.json').exists()] if (r / 'heads').exists() else []; sc = j(r / 'evaluation/scores.json'); done = (O / 'export' / f'readout_{r.name}' / 'api.json').exists()
    s = ' '.join(f"{n}={v['es_image']['mean']:.3f}" for n, v in sc.get('heads', {}).items()) if sc else ''; nt = f" nearest_teacher={sc['references']['nearest_captures_teacher']['es_image']['mean']:.3f}" if sc else ''
    print(f"  readout {r.name}: {len(heads)} heads complete{' | exported' if done else ''} {s}{nt}")
smi = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().replace('\n', ' | '); print('  cards:', smi)
