"""Restore the offline teacher conda runtime on the selected Runpod Pod."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from runpod_runtime import restore,atomic_json

PREFIX=Path('/media/jubooz/DISK_2/conda_envs/attention_pass')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,required=True)
    ap.add_argument('--workspace',type=Path,default=Path('/workspace/biel'))
    ap.add_argument('--gpu',choices=['H100','L40S'],default='H100')
    ap.add_argument('--cards',type=int,choices=[1,2,4],default=1)
    a=ap.parse_args()
    if not os.environ.get('RUNPOD_POD_ID') or not os.path.ismount('/workspace'):
        raise ValueError('teacher restoration requires the persistent Runpod workspace')
    a.workspace.mkdir(parents=True,exist_ok=True)
    workspace=a.workspace.resolve()
    if not workspace.is_relative_to(Path('/workspace')):raise ValueError('workspace escapes persistent storage')
    rec=json.loads((a.assets/'assets.json').read_text())
    if rec['runtime_original_prefix']!=str(PREFIX):raise ValueError('unexpected teacher environment prefix')
    entry=rec['files']['runtime/attention_pass.tar.gz']
    target=restore(a.assets/'runtime/attention_pass.tar.gz',entry['sha256'],workspace,PREFIX,
        label='attention_pass',scope='joint ViT-L, DINO.txt and MoGe teacher runtime; real-model parity pending')
    # Vendor source paths are supplied by teacher_engine. Validate package/driver
    # availability without running inference or initializing both heavy models.
    script='''import torch,importlib.metadata as m,json
assert torch.cuda.is_available() and torch.cuda.device_count()==CARD_COUNT
assert GPU_EXPECTED in torch.cuda.get_device_name(0)
print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),packages={p:m.version(p) for p in
('torch','triton','flex_gemm','moge','utils3d_moge','numpy','scipy','pandas','pyarrow','Pillow')})))
'''
    script='GPU_EXPECTED='+repr(a.gpu)+'\nCARD_COUNT='+str(a.cards)+'\n'+script
    output=json.loads(subprocess.check_output([str(PREFIX/'bin/python'),'-c',script],text=True))
    if output['packages']!=rec['packages']:raise ValueError('teacher runtime package versions differ from snapshot')
    atomic_json(workspace/'teacher_runtime.json',dict(status='teacher_runtime_restored',target=str(target),
        archive_sha256=entry['sha256'],**output,model_loading='not_run',numerical_equivalence='not_run'))
    print(f'teacher conda runtime restored at {PREFIX}')


if __name__=='__main__':main()
