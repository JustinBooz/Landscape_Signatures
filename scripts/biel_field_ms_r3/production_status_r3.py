#!/usr/bin/env python
"""Read-only status of the r3 production run: per lane, plan lines done / failed / remaining (from the outcome logs against the recipe plan),
the running stage and its latest progress line, elapsed time against the budget, and storage / mount state. Never writes anything."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
O = Path(os.environ.get('OUT', '/media/jubooz/EXTERNAL_2/biel_field_multiscale_production_20261019_r3')); REC = '/home/jubooz/landscape_signatures/config/biel_field_ms_recipe_20261019_r3.json'
from biel_field_ms_r3 import release as RL
cfg = json.load(open(REC)); b = json.load(open(O / 'budget.json')); now = time.time()
print(f"{time.strftime('%m-%d %H:%M')}  elapsed {(now - b['started_unix']) / 3600:.1f} h of {b['hours']:.0f} h (deadline {time.strftime('%m-%d %H:%M', time.localtime(b['deadline_unix']))})")
for lane in cfg['plan']['lanes']:
    plan = [' '.join([st] + list(args)).strip() for kind, g, st, args in RL.plan_lines(cfg, lane)]; oc = []
    p = O / 'logs' / f'outcomes_{lane}.jsonl'
    if p.exists(): oc = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    ok = {(o['stage'] + ' ' + o['args']).strip() for o in oc if o['result'] == 'ok'}; bad = [o for o in oc if o['result'] not in ('ok',)]
    unit = subprocess.run(['systemctl', '--user', 'is-active', f'biel-field-ms-r3-production-{lane}.service'], capture_output=True, text=True).stdout.strip()
    so = O / 'logs' / f'stage_{lane}.out'; last = so.read_text().strip().splitlines()[-1][:150] if so.exists() and so.stat().st_size else ''
    age = int(now - so.stat().st_mtime) if so.exists() else -1
    nxt = next((x for x in plan if x not in ok), None)
    print(f"lane {lane}: unit {unit}; {len([x for x in plan if x in ok])}/{len(plan)} plan lines done; non-ok attempts {len(bad)}; now: {nxt}; last output {age}s ago: {last}")
    for o in bad[-3:]: print(f"   {o['time'][5:16]} {o['kind']} {o['stage']} {o['args']}: {o['result']} rc {o['rc']} (attempt {o['attempt']})")
for f in ('lane_A.done', 'lane_B.done', 'lane_A.failed', 'lane_B.failed', 'final.done'):
    if (O / 'logs' / f).exists(): print(f'marker: {f}')
for mnt in ('/media/jubooz/EXTERNAL_2', '/'):
    u = shutil.disk_usage(mnt); print(f"{mnt}: mounted {os.path.ismount(mnt)}; free {u.free / 2 ** 30:.0f} GiB")
print(f"output folder: {sum(f.stat().st_size for f in O.rglob('*') if f.is_file()) / 2 ** 30:.1f} GiB")
