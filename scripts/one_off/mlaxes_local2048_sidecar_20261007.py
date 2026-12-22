#!/usr/bin/env python3
"""Second-card sidecar for the local 2048 release's joint trials (24 h tranche, 2026-10-07).

The campaign process (card 0) walks the registered first level in order: post-hoc, then alpha 0.25, 0.5, 1.0 at beta = 1.
This sidecar (card 1, the 4090) takes those SAME trials from the end of the list, one at a time, whenever a trial has not
been started by anyone (no checkpoint, no record, lock free), and fits it through the identical code path
(joint.run_resilient_joint on the scoped Store, same configuration hash, same checks). The campaign process reuses a
finished trial by identity, and waits on the lock of one still being fitted here (tranche adapter). Nothing is
duplicated: a trial directory is owned by whoever holds its lock. Trial configurations are built exactly as
geographic_campaign._campaign builds them, from the same records (visual_production.json, screen.json, the seed file).

Memory: launched under MemoryMax + OOMScoreAdjust=500 so that, if host memory runs short, this process is the one killed
(its trial resumes from its last checkpoint). Starts a trial only with >= MIN_FREE_GB available."""
import os, sys, json, time, fcntl
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
THREADS = int(os.environ.get('MLAXES_THREADS', '6'))
BATCH = int(os.environ.get('MLAXES_SIDECAR_BATCH', '128'))
MIN_FREE_GB = float(os.environ.get('MLAXES_SIDECAR_MIN_FREE_GB', '40'))
POLL_S = 120


def log(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] sidecar: {msg}', flush=True)


def available_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 2 ** 20
    return 0.


def lock_free(d):
    try:
        with open(d / 'lock', 'a') as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
        return True
    except FileNotFoundError:
        return True                                     # not started by anyone
    except BlockingIOError:
        return False


def main():
    import torch
    from explanatory_axes.multilevel import config as C, fit as F, joint as J, search as S, geographic_campaign as GC
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    from mlaxes_visual_memory_20261006 import install as temporaries
    from mlaxes_release_pass_memory_20261007 import install as pass_memory
    from mlaxes_host_grams_20261007 import install as host_grams, move_fixed
    os.environ.pop('MLAXES_GEO_CLOUD_CONFIG', None)
    load_certifications(); torch.set_num_threads(THREADS)
    install(); temporaries(); pass_memory(); host_grams()
    old_fixed = F._Context.fixed
    F._Context.fixed = lambda ctx: move_fixed(ctx, old_fixed(ctx))
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=70 << 30)
    store = Store(gen)
    device = torch.device('cuda')
    name = torch.cuda.get_device_name(0)
    assert '4090' in name, f'sidecar must run on the 4090 (CUDA_VISIBLE_DEVICES=1); got {name}'
    status = OUT / 'sidecar_status.json'
    directory = store.out / 'geographic_production'
    screen_path = directory / 'head_screen' / 'screen.json'
    seed_path = directory / GC.JOINT_SEED
    atomic_json(status, dict(state='waiting for the screen', pid=os.getpid(), time=time.time(), device=name))
    log(f'on {name}; waiting for {screen_path} (selected head) and {seed_path}')
    while True:
        try:
            screen = json.loads(screen_path.read_text())
            if screen.get('status') == 'completed' and screen.get('selected_head') and seed_path.exists():
                break
        except (OSError, ValueError):
            pass
        time.sleep(POLL_S)
    visual_record = json.loads((store.out / 'production' / 'visual_production.json').read_text())
    vcfg = F.TrialConfig.from_dict(visual_record['visual_nomination']['config'])
    control_cfg = replace(vcfg, alpha=0., beta=0., heads=(), init='pca').canonical()
    seed = GC.joint_seed(directory, screen)             # identical manifest; rewrites only if the file differs
    base = replace(vcfg, heads=(seed,), beta=1., lambda_f=screen['config']['lambda_f'], init='extend:' + vcfg.hash())
    order = [('frozen_visual_posthoc', replace(base, alpha=0., init='extend:' + control_cfg.hash(), lambda_a=control_cfg.lambda_a,
                                               lambda_q=control_cfg.lambda_q, lambda_B=control_cfg.lambda_B).canonical())]
    order += [(f'initial_beta_one alpha={a}', replace(base, alpha=a).canonical()) for a in S.ALPHA_JOINT]
    log('first level in campaign order: ' + ', '.join(f'{t} {c.hash()[:12]}' for t, c in order))
    done = []
    while True:
        pick = None
        for tag, cfg in reversed(order):                # from the end: the campaign process walks from the start
            d = F.trial_dir(store, cfg)
            if (d / 'done.json').exists() or (d / 'checkpoint.pt').exists() or not lock_free(d):
                continue
            pick = (tag, cfg); break
        if pick is None:
            atomic_json(status, dict(state='nothing left to take', done=done, time=time.time()))
            log('no unstarted first-level trial left; exiting'); return 0
        while available_gb() < MIN_FREE_GB:
            atomic_json(status, dict(state=f'waiting for {MIN_FREE_GB:.0f} GB of free host memory', next=pick[0], time=time.time()))
            time.sleep(POLL_S)
        tag, cfg = pick
        atomic_json(status, dict(state='fitting', trial=tag, hash=cfg.hash(), batch=BATCH, started=time.time(), done=done))
        log(f'fitting {tag} ({cfg.hash()[:12]}) at batch {BATCH}')
        t0 = time.time()
        provider = F.StoreProvider(store, fit_batch=BATCH, eval_batch=BATCH)
        rec = J.run_resilient_joint(store, cfg, device, provider=provider, budget=None)
        done.append(dict(trial=tag, hash=cfg.hash(), status=rec.get('status'), hours=(time.time() - t0) / 3600))
        log(f'{tag}: {rec.get("status")} after {(time.time() - t0) / 3600:.2f} h')
        del provider; torch.cuda.empty_cache()


if __name__ == '__main__':
    sys.exit(main())
