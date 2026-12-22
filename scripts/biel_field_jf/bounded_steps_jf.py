#!/usr/bin/env python
"""Measured bounded steps of the joint field (engineering only; every fit is epoch-capped and labelled bounded). Runs a named plan of CLI
steps on real rows and records, per step, in <out>/logs/steps.jsonl: wall seconds, rc, peak host RSS of the step's process (GNU time), and
for card steps the peak memory used on the card (nvidia-smi sampled every 2 s; the card is exclusively ours while the step runs).

Hand-back: creating <out>/logs/STOP_REQUESTED makes the plan stop before its next step (rc 4), so a card is returned at a step boundary.
Card admission (the shared convention; never pre-empts): no national unit (gp-*, active or activating) addresses the card, read-only occupancy
check (no compute process on the card), the shared card lock
v2_data/.biel_field_gpu_<UUID>.lock taken for the step's whole CUDA lifetime (waits at most --lock-wait seconds, then REFUSES), the
occupancy check again under the lock, and a host-memory floor. A refused card step stops the plan with rc 2 and is logged; nothing waits it
out by force. Every card step is appended to the workflow's GPU ledger (accounting only).

Plans: fold3 (pairs, lambda, pretraining, the four grid weights, selection, C_b, C_f, C, a bounded-row evaluation), descriptive (pairs,
lambda, pretraining, grid, selection, C, C_free, C_weak, export, examples), ratio (lambda, pretraining, B_rho1 and C on the OTHER card in
a second folder whose inputs / pairs are symlinked), resume (an arm interrupted after N batches and resumed in a scratch folder with
symlinked upstream artefacts, compared with the same arm's uninterrupted fit: maximum absolute parameter difference), export (the
descriptive export and its examples measured on the given device at production size, from COPIES of a source folder's inputs and descriptive
run: the export does not depend on where or how long its fits trained; the source is never written).
Usage: bounded_steps_jf.py --out <folder> --card <5090|4090|cpu> --plan <fold3|descriptive|ratio|resume|export> [--epochs 2] [--rows 2048]
       [--source <folder> (ratio / resume / export)] [--arm C (resume)] [--batches 40 (resume)]"""
import argparse, fcntl, json, os, subprocess, sys, threading, time
from pathlib import Path

R = Path('/home/jubooz/landscape_signatures'); PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'; CLI = str(R / 'scripts/biel_field_jf/biel_field_jf.py')
UUID = {'5090': 'GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef', '4090': 'GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310'}; LEDGER = R / 'v2_data/biel_joint_field_engineering_20261021/gpu_usage.jsonl'; LOCK_DIR = R / 'v2_data'
GRID = ('B_rho0.1', 'B_rho0.3', 'B_rho1', 'B_rho3')


def apps():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    if out.returncode != 0: raise RuntimeError('nvidia-smi probe failed')
    return [[x.strip() for x in l.split(',')] for l in out.stdout.strip().splitlines() if l.strip()]


def national_units_on(card):
    """Names of active / activating national units (gp-*) whose command addresses the card ('--card <card>'); a failed probe counts as busy."""
    r = subprocess.run(['systemctl', '--user', 'list-units', '--type=service', '--state=active,activating', '--no-legend', '--plain', 'gp-*'], capture_output=True, text=True, timeout=60)
    if r.returncode != 0: return ['(systemctl probe failed)']
    out = []
    for u in [l.split()[0] for l in r.stdout.splitlines() if l.strip()]:
        if 'slice-anchor' in u: continue
        x = subprocess.run(['systemctl', '--user', 'show', '-p', 'ExecStart', u], capture_output=True, text=True, timeout=60).stdout
        if f'--card {card}' in x: out.append(u)
    return out


def mem_available_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'): return int(l.split()[1]) / 1048576
    return 0.0


class Card:
    def __init__(self, card, lock_wait, host_min_gb):
        self.card, self.uuid, self.lock_wait, self.host_min_gb, self.fh = card, UUID[card], lock_wait, host_min_gb, None

    def admit(self):
        nu = national_units_on(self.card)
        if nu: return f'national unit(s) {nu} address the card'
        if any(a[0] == self.uuid for a in apps()): return 'card busy (read-only check)'
        self.fh = open(LOCK_DIR / f'.biel_field_gpu_{self.uuid}.lock', 'a'); t0 = time.time()
        while True:
            try: fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except BlockingIOError:
                if time.time() - t0 > self.lock_wait: self.fh.close(); self.fh = None; return f'card lock not obtained within {self.lock_wait} s'
                time.sleep(5)
        if any(a[0] == self.uuid for a in apps()) or national_units_on(self.card): self.release(); return 'card busy under the lock'
        av = mem_available_gb()
        if av < self.host_min_gb: self.release(); return f'host memory {av:.0f} GiB < {self.host_min_gb}'
        return None

    def release(self):
        if self.fh is not None: fcntl.flock(self.fh, fcntl.LOCK_UN); self.fh.close(); self.fh = None


def run_step(out, log, label, args, card=None, extra_env=None):
    rec = dict(step=label, args=args, card=card.card if card else 'cpu', start=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    if (Path(out) / 'logs' / 'STOP_REQUESTED').exists():   # a hand-back request: no new step starts (the step before it has completed)
        rec.update(rc=4, refused='stop requested (logs/STOP_REQUESTED): hand-back at a step boundary', wall=0.0); log(rec); return 4
    if card is not None:
        why = card.admit()
        if why: rec.update(rc=2, refused=why, wall=0.0); log(rec); return 2
    env = dict(os.environ, PYTHONWARNINGS='ignore', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES=card.uuid if card else '', **(extra_env or {}))
    tf = Path(out) / 'logs' / f'.time_{os.getpid()}'; peak = dict(mib=0); stop = threading.Event()
    def sample():
        while not stop.is_set():
            try: peak['mib'] = max([peak['mib']] + [int(a[2]) for a in apps() if a[0] == card.uuid])
            except Exception: pass
            stop.wait(2.0)
    th = threading.Thread(target=sample, daemon=True) if card is not None else None
    if th: th.start()
    t0 = time.time(); cmd = ['/usr/bin/time', '-f', '%M', '-o', str(tf), PY, '-u', CLI] + args + ['--out', str(out), '--device', 'cuda' if card else 'cpu']
    with open(Path(out) / 'logs' / 'steps.out', 'a') as so: rc = subprocess.run(cmd, env=env, stdout=so, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0; stop.set()
    if th: th.join()
    if card is not None: card.release()
    try: rss_kb = int(tf.read_text().strip().splitlines()[-1]); tf.unlink()
    except Exception: rss_kb = None
    rec.update(rc=rc, wall=round(wall, 1), peak_rss_gb=None if rss_kb is None else round(rss_kb / 1048576, 3), peak_card_gb=round(peak['mib'] / 1024, 3) if card else None, end=time.strftime('%Y-%m-%dT%H:%M:%S%z')); log(rec)
    if card is not None:
        with open(LEDGER, 'a') as fh: fh.write(json.dumps(dict(label=label, card=card.card, uuid=card.uuid, start=rec['start'], end=rec['end'], seconds=rec['wall'], rc=rc, peak_card_gb=rec['peak_card_gb'], args=' '.join(args), runner='bounded_steps_jf')) + '\n')
    return rc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--card', required=True, choices=['5090', '4090', 'cpu']); ap.add_argument('--plan', required=True, choices=['fold3', 'descriptive', 'ratio', 'resume', 'export'])
    ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--rows', type=int, default=2048); ap.add_argument('--source'); ap.add_argument('--arm', default='C'); ap.add_argument('--batches', type=int, default=40)
    ap.add_argument('--lock-wait', type=int, default=600); ap.add_argument('--host-min-gb', type=float, default=40.0); a = ap.parse_args(); out = Path(a.out); (out / 'logs').mkdir(parents=True, exist_ok=True)
    card = Card(a.card, a.lock_wait, a.host_min_gb) if a.card != 'cpu' else None; p3, pd = 'campaign_fold:3', 'descriptive_campaign'
    def log(rec):
        with open(out / 'logs' / 'steps.jsonl', 'a') as fh: fh.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    def go(label, args, on_card=True):
        rc = run_step(out, log, label, args, card if on_card else None)
        if rc != 0: log(dict(step='STOP', after=label, rc=rc)); sys.exit(rc)
    def link_from(src, items):
        for it in items:
            s, d = Path(src) / it, out / it; d.parent.mkdir(parents=True, exist_ok=True)
            if s.exists() and not d.exists() and not d.is_symlink(): d.symlink_to(s.resolve())
    E = str(a.epochs)
    if a.plan in ('fold3', 'descriptive'):
        if not (out / 'inputs' / 'identity.json').exists(): go('inputs', ['inputs'], False)
        p = p3 if a.plan == 'fold3' else pd; arms = ('C_b', 'C_f', 'C') if a.plan == 'fold3' else ('C', 'C_free', 'C_weak')
        go(f'pairs {p}', ['pairs', '--protocol', p], False); go(f'lambda {p}', ['lambda', '--protocol', p]); go(f'pretrain {p}', ['pretrain', '--protocol', p, '--epochs', E])
        for r in GRID: go(f'fit {p} {r}', ['fit', '--protocol', p, '--arm', r, '--epochs', E])
        go(f'select {p}', ['select', '--protocol', p], False)
        for x in arms: go(f'fit {p} {x}', ['fit', '--protocol', p, '--arm', x, '--epochs', E])
        if a.plan == 'fold3': go(f'evaluate {p}', ['evaluate', '--protocol', p, '--rows', str(a.rows)], False)
        else: go('export', ['export', '--protocol', pd, '--export-name', 'descriptive_campaign__C']); go('examples', ['examples', '--export-name', 'descriptive_campaign__C'], False)
    elif a.plan == 'ratio':   # the same work on the other card: upstream artefacts symlinked from the source folder (bindings identical)
        link_from(a.source, ['inputs', 'runs/campaign_fold_3/pairs', 'runs/campaign_fold_3/lambda.json', 'runs/campaign_fold_3/selection.json'])
        go('pretrain campaign_fold:3', ['pretrain', '--protocol', p3, '--epochs', E])
        for x in ('B_rho1', 'C'): go(f'fit campaign_fold:3 {x}', ['fit', '--protocol', p3, '--arm', x, '--epochs', E])
    elif a.plan == 'export':   # copies (never links: the export and examples stages take locks in the folders they read)
        import shutil
        if not (out / 'inputs').exists(): shutil.copytree(Path(a.source) / 'inputs', out / 'inputs')
        if not (out / 'runs' / 'descriptive_campaign').exists(): shutil.copytree(Path(a.source) / 'runs' / 'descriptive_campaign', out / 'runs' / 'descriptive_campaign', ignore=shutil.ignore_patterns('*.lock', 'latest.pt'))
        go('export', ['export', '--protocol', pd, '--export-name', 'descriptive_campaign__C']); go('examples', ['examples', '--export-name', 'descriptive_campaign__C'], False)
    else:   # resume: interrupted after N batches, resumed, compared with the source folder's uninterrupted fit of the same arm and binding
        link_from(a.source, ['inputs', 'runs/campaign_fold_3/pairs', 'runs/campaign_fold_3/lambda.json', 'runs/campaign_fold_3/selection.json', 'runs/campaign_fold_3/adapter'])
        st = json.load(open(Path(a.source) / 'runs/campaign_fold_3/fits' / a.arm / 'status.json')); ep = str(st['epochs_cap'])
        rc = run_step(out, log, f'fit {a.arm} interrupted', ['fit', '--protocol', p3, '--arm', a.arm, '--epochs', ep, '--stop-after-batches', str(a.batches)], card)
        if rc != 0: log(dict(step='STOP', after='interrupted', rc=rc)); sys.exit(rc)
        go(f'fit {a.arm} resumed', ['fit', '--protocol', p3, '--arm', a.arm, '--epochs', ep])
        import torch
        f0 = Path(a.source) / 'runs/campaign_fold_3/fits' / a.arm; f1 = out / 'runs/campaign_fold_3/fits' / a.arm; s0 = json.load(open(f0 / 'status.json')); s1 = json.load(open(f1 / 'status.json'))
        m0 = torch.load(f0 / 'field_model.pt', map_location='cpu', weights_only=False)['model']; m1 = torch.load(f1 / 'field_model.pt', map_location='cpu', weights_only=False)['model']
        diff = max(float((m0[k].double() - m1[k].double()).abs().max()) for k in m0) if m0.keys() == m1.keys() else None
        res = dict(arm=a.arm, source=str(f0), resumed=str(f1), same_binding=s0['binding'] == s1['binding'], same_keys=m0.keys() == m1.keys(), max_abs_parameter_difference=diff, bitwise_equal=diff == 0.0,
                   same_best_epoch=s0['best_epoch'] == s1['best_epoch'], best_stop=[s0['best_stop'], s1['best_stop']], interrupted_after_batches=a.batches, device=a.card, written=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        (out / 'resume_check.json').write_text(json.dumps(res, indent=1)); log(dict(step='resume comparison', **{k: v for k, v in res.items() if k not in ('source', 'resumed')}))
    log(dict(step='DONE', plan=a.plan))


if __name__ == '__main__':
    main()
