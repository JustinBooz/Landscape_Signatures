"""Launch/resume the bounded local Biel pilot through the shared RAM gate."""
import argparse,json,os,re,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PY='/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation',required=True,help='New immutable output generation (r2, r3, ...); reuse unchanged generation to resume')
    p.add_argument('--stage',choices=['all','geometry','sequence','report'],default='all')
    p.add_argument('--sequence-generation',default='sequence_v2',help='Separate relative-pose output within the main generation')
    a=p.parse_args()
    if not re.fullmatch(r'r[1-9][0-9]*',a.generation):p.error('generation must be r followed by a positive integer')
    if not re.fullmatch(r'sequence(?:_v[1-9][0-9]*)?',a.sequence_generation):p.error('Invalid sequence generation')
    base=ROOT/'v2_data/biel_orientation_pilot_20261102';out=base/a.generation
    args=[PY,str(ROOT/'scripts/panorama_orientation/run.py'),'--manifest',str(base/'inventory/all_existing_full_candidates.json'),
          '--out',str(out),'--geometry-root',f'/media/jubooz/EXTERNAL_2/biel_orientation_pilot_20261102/geometry/{a.generation}',
          '--max-captures','128','--max-seconds','1200','--byte-cap','1000000000']
    env=os.environ.copy();env['SETTLE_S']='10'
    rc=0
    if a.stage in ['all','geometry']:
        rc=subprocess.run([str(ROOT/'scripts/one_off/_gated_run.sh'),'6',f'biel-orientation-{a.generation}',
                           'timeout','1500',*args],cwd=ROOT,env=env).returncode
    if not rc and a.stage in ['all','sequence']:
        statusfile=out/'status.json'
        if not statusfile.exists() or json.loads(statusfile.read_text())['remaining']:
            raise RuntimeError('Finish the bounded geometry batch before sequence registration')
        sequence=out/a.sequence_generation
        result=sequence/'results.json'
        complete=result.is_file() and json.loads(result.read_text()).get('complete')
        if not complete:
            rc=subprocess.run([str(ROOT/'scripts/one_off/_gated_run.sh'),'6',f'biel-orientation-sequence-{a.generation}',
                               'timeout','360',PY,str(ROOT/'scripts/panorama_orientation/sequence.py'),
                               '--generation',str(out),'--out',str(sequence),
                               '--max-edges','140','--max-seconds','240'],cwd=ROOT,env=env).returncode
        if not rc:
            rc=subprocess.run([PY,str(ROOT/'scripts/panorama_orientation/verify_sequence.py'),
                               '--sequence',str(sequence)],cwd=ROOT,env=env).returncode
        if not rc:
            rc=subprocess.run([PY,str(ROOT/'scripts/panorama_orientation/gps_anchor.py'),
                               '--sequence',str(sequence)],cwd=ROOT,env=env).returncode
    if (out/'status.json').is_file():
        subprocess.run([PY,str(ROOT/'scripts/panorama_orientation/report.py'),str(out)],cwd=ROOT,check=True)
    return rc


if __name__=='__main__':sys.exit(main())
