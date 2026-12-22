"""CLI of the data-preparation lane (graph_pipeline/attention_lane/encounter_data). Every stage is resumable, bound to the frozen recipe and writes
its own receipt; nothing here downloads, fits, selects or deploys. The frozen teacher runs through scripts/encounter_data/teacher_driver.py in the
pinned attention_pass runtime under the memory gate and the shared card lock (stage `teacher` orchestrates it).

  run_encounter_data.py --recipe R --out OUT inventory [--workers 4]
  run_encounter_data.py --recipe R --out OUT camera   [--workers 4]
  run_encounter_data.py --recipe R --out OUT teacher  --mode parity|measure|extract [--tranche N]
  run_encounter_data.py --recipe R --out OUT qualify
  run_encounter_data.py --recipe R --out OUT cohorts
  run_encounter_data.py --recipe R --out OUT preflight
  run_encounter_data.py --recipe R --out OUT compat --name teacher   (recipe d2: authenticate a completed upstream through its declared compatibility
                                                                      receipt and record the evidence in OUT/compat/<name>.json; reads small files only)"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_data import common as CO


def log(m): print(f'[ed {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', default=str(CO.WORK / 'data_recipe_d1.json')); ap.add_argument('--out', default=str(CO.BULK))
    ap.add_argument('stage', choices=['inventory', 'camera', 'teacher', 'qualify', 'cohorts', 'preflight', 'compat']); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--mode', default='extract'); ap.add_argument('--tranche', type=int, default=0); ap.add_argument('--name', default='teacher'); a = ap.parse_args()
    cfg, rsha = CO.load_recipe(a.recipe); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'inventory':
        from encounter_data import inventory as IV
        with CO.owned(out / 'inventory'): IV.run(cfg, rsha, out, log, workers=a.workers)
    elif a.stage == 'camera':
        from encounter_data import camera as CM
        with CO.owned(out / 'camera'): CM.run(cfg, rsha, out, log, workers=a.workers)
    elif a.stage == 'teacher':
        from encounter_data import teacher as TC
        TC.run(cfg, rsha, out, log, mode=a.mode, tranche=a.tranche)
    elif a.stage == 'qualify':
        from encounter_data import qualify as QF
        with CO.owned(out / 'qualify'): QF.run(cfg, rsha, out, log, workers=a.workers)
    elif a.stage == 'cohorts':
        from encounter_data import cohorts as CH
        with CO.owned(out / 'cohorts'): CH.run(cfg, rsha, out, log)
    elif a.stage == 'preflight':
        from encounter_data import cohorts as CH
        CH.preflight(cfg, rsha, out, log)
    elif a.stage == 'compat':
        if a.name not in (cfg.get('compatibility') or {}): sys.exit(f'no compatibility receipt declared for {a.name}')
        rec, auth = CO.authenticate_upstream(out, a.name, cfg, rsha, log); CO.save_json(out / 'compat' / f'{a.name}.json', dict(schema='encounter-data-compatibility-v1', written=CO.now(), recipe_sha256=rsha, stage=a.name, authentication=auth, declaration=cfg['compatibility'][a.name]))


if __name__ == '__main__': main()
