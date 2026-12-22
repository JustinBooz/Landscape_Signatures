#!/usr/bin/env python3
"""Stall check for the multilevel-axes jobs. Claude, 2026-10-04.

2026-10-04 00:26: both full fits stopped making progress while their processes stayed alive (no file written after 00:24
until the reboot at 11:29) and the scheduler could not see them. This prints one line per running job of the scheduler's
registry that has saved nothing for longer than LIMIT minutes (default 45) and whose processes are near idle (< 0.05 CPU cores since the previous check): trials are judged by their own files
(initialisation steps, pass checkpoint, trace, losses, evaluation parts); stages and other jobs by their log file. A job
counts from its start, so a restart that is still reusing saved work is not flagged. Read-only.
"""
import glob, json, os, sys, time

OUT = '/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
MEMO = '/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002_memo/eval_memo'
LOGS = '/home/jubooz/landscape_signatures/v2_data/logs'
LIMIT = float(sys.argv[1]) * 60 if len(sys.argv) > 1 else 45 * 60

STATE = f'{OUT}/orchestration/stall_cpu_state.json'
TICK = os.sysconf('SC_CLK_TCK')


def unit_cpu_seconds(unit):
    """CPU seconds of every process in the unit's cgroup (a job that saves nothing but keeps computing is not stalled)."""
    import subprocess
    cg = subprocess.run(['systemctl', '--user', 'show', '-p', 'ControlGroup', '--value', unit], capture_output=True,
                        text=True).stdout.strip()
    total = 0.0
    try:
        pids = open(f'/sys/fs/cgroup{cg}/cgroup.procs').read().split()
    except OSError:
        return None
    for pid in pids:
        try:
            f = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
            total += (int(f[11]) + int(f[12])) / TICK
        except (OSError, IndexError, ValueError):
            pass
    return total


reg = json.load(open(f'{OUT}/orchestration/registry.json'))
now = time.time()
try:
    state = json.load(open(STATE))
except (OSError, ValueError):
    state = {}
new_state = {}
for unit, v in reg.items():
    h = v.get('hash')
    if h:
        paths = (glob.glob(f'{OUT}/orchestration/init_memo/{h}/*') + glob.glob(f'{OUT}/trials/{h}/*')
                 + glob.glob(f'{OUT}/trials/{h}/losses/*') + glob.glob(f'{MEMO}/{h}/*'))
    else:
        paths = glob.glob(f"{LOGS}/mlaxes_20261003_job_{v.get('label', '')}.log")
    times = []
    for p in paths:
        try:
            times.append(os.path.getmtime(p))
        except OSError:
            pass
    newest = max(times + [float(v.get('started', now))])
    cpu = unit_cpu_seconds(unit)
    prev = state.get(unit)
    new_state[unit] = dict(t=now, cpu=cpu)
    busy = None
    if cpu is not None and prev and prev.get('cpu') is not None and now - prev['t'] > 60:
        busy = (cpu - prev['cpu']) / (now - prev['t'])          # CPU-seconds per second since the previous check
    if now - newest > LIMIT and (busy is None or busy < 0.05):
        print(f"STALL {v.get('name')} (card {v.get('card')}, {unit}): nothing saved for {(now - newest) / 60:.0f} min"
              + ('' if busy is None else f', CPU {busy:.2f} cores'), flush=True)
json.dump(new_state, open(STATE, 'w'))
