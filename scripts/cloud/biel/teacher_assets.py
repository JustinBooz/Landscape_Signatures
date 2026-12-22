"""Freeze offline teacher weights/source and the already-used conda environment.

Stages only local files; no downloads, inference, installation or paid resources.
The environment has an editable MoGe dependency, so its source is included too.
Large weights are staged as links; transfer must follow links (rsync -L).
"""
import argparse
import errno
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from common import save_json, sha

ATTENTION_ENV=Path('/media/jubooz/DISK_2/conda_envs/attention_pass')
MOGE=Path('/media/jubooz/DISK_2/depth_metric_src/MoGe')
FLEX=Path('/media/jubooz/DISK_2/depth_metric_src/FlexGEMM')


def only(paths,label):
    paths=list(paths)
    if len(paths)!=1:raise ValueError(f'{label}: expected one explicit source, found {len(paths)}')
    return paths[0]


def stage_file(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() or dest.is_symlink():
        if (dest.is_symlink() and dest.resolve()==source.resolve()) or (dest.is_file() and sha(dest)==sha(source)):
            return
        else:
            raise ValueError(f'preserving unexpected staged path: {dest}')
    else:
        try:dest.symlink_to(source.resolve())
        except OSError as exc:
            if exc.errno not in (errno.EPERM,errno.EOPNOTSUPP):raise
            # The image staging drive is exFAT: explicit verified copy fallback.
            tmp=dest.with_suffix(dest.suffix+'.tmp');shutil.copyfile(source,tmp)
            if sha(tmp)!=sha(source):raise ValueError(f'asset copy differs: {source}')
            os.replace(tmp,dest)


def snapshot_code(source,dest):
    """Copy source/config/license files; retain untracked working-tree code too."""
    skipped={'.git','__pycache__','.pytest_cache','.ruff_cache','node_modules'}
    allowed={'.py','.json','.yaml','.yml','.toml','.txt','.md','.gz','.cpp','.h','.cu','.cuh'}
    for directory,dirs,files in os.walk(source):
        dirs[:]=sorted(d for d in dirs if d not in skipped)
        for name in sorted(files):
            p=Path(directory)/name
            if p.suffix not in allowed and not name.startswith(('LICENSE','NOTICE')):continue
            target=dest/p.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and sha(target)!=sha(p):raise ValueError(f'stale source snapshot: {target}')
            if not target.exists():shutil.copy2(p,target)


def git_revision(path,subdir=None):
    rev=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    cmd=['git','-C',str(path),'status','--porcelain']
    if subdir:cmd+=['--',subdir]
    dirty=subprocess.check_output(cmd,text=True).strip()
    if dirty:raise ValueError(f'upstream teacher source modified: {path}')
    return rev


def run(repo,out):
    start=time.monotonic()
    complete=out/'assets.json'
    if complete.exists():
        rec=json.loads(complete.read_text())
        for name,value in rec['files'].items():
            if sha(out/name)!=value['sha256']:raise ValueError(f'asset changed: {name}')
        print('teacher asset checkpoint verified',flush=True);return
    hf=Path('/media/jubooz/DISK_2/hf_cache/hub')
    snap=only(hf.glob('models--PIA-SPACE-LAB--*/snapshots/*'),'DINO.txt snapshot')
    sources={
        'weights/dinotxt.pth':only(snap.glob('*dinotxt_vision_head_and_text_encoder*.pth'),'DINO.txt head'),
        'weights/vitl.pth':only(snap.glob('*pretrain_lvd1689m*.pth'),'ViT-L backbone'),
        'weights/bpe.gz':only(snap.glob('bpe_simple_vocab*.gz'),'BPE'),
        'weights/moge.pt':hf/'models--Ruicheng--moge-3-vitl/snapshots/184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be/model.pt',
        'weights/national_mask_atoms.pt':repo/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt',
        'weights/biel_native_atoms.pt':Path('/media/jubooz/DISK_3/biel_native33/dictionary/biel_native33_m32768_k64_s0_conv/params.pt'),
        'weights/national_atom_roles.parquet':repo/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'}
    revisions={
        'moge':git_revision(MOGE,'moge'), 'flexgemm':git_revision(FLEX,'flex_gemm'),
        'dinov3':subprocess.check_output(['git','-C',str(repo/'tools/dinov3'),'rev-parse','HEAD'],text=True).strip()}
    if revisions['moge']!='74fbce054ebed49800de42d0ad0e83495065719a' or revisions['flexgemm']!='b2fadb29d41846c7981ade6801ffc689fae119cf':
        raise ValueError('teacher source revision mismatch')
    for name,p in sources.items():stage_file(p,out/name)
    if sha(sources['weights/moge.pt'])!='9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925':
        raise ValueError('MoGe weight mismatch')
    for name,source in (('dinov3',repo/'tools/dinov3'),('MoGe',MOGE),('FlexGEMM',FLEX)):
        snapshot_code(source,out/'vendor'/name)
    for name in ('corpus_pass.py','scene_graph_contract.py','depth_reliability.py'):
        source=repo/'graph_pipeline/attention_lane'/name
        target=out/'reference/graph_pipeline/attention_lane'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)!=sha(source):raise ValueError(f'stale reference: {name}')
        shutil.copy2(source,target)
    for name in ('extract_vitl_patch_stream.py','ws3d_causal_ablation.py'):
        source=repo/'scripts/archive_ingestion'/name
        if not source.is_file():source=repo/'graph_pipeline'/name
        target=out/'reference/scripts/archive_ingestion'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)!=sha(source):raise ValueError(f'stale reference: {name}')
        shutil.copy2(source,target)
    archive=out/'runtime/attention_pass.tar.gz';archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        print('archiving the existing attention_pass conda environment',flush=True)
        tmp=archive.with_suffix('.tmp')
        def keep(info):return None if '__pycache__' in Path(info.name).parts else info
        with tmp.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tf:
            tf.add(ATTENTION_ENV,arcname='.',filter=keep)
        os.replace(tmp,archive)
    packages=subprocess.check_output([str(ATTENTION_ENV/'bin/python'),'-c',
        'import importlib.metadata as m,json;print(json.dumps({p:m.version(p) for p in ("torch","triton","flex_gemm","moge","utils3d_moge","numpy","scipy","pandas","pyarrow","Pillow")}))'],text=True)
    files={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('.assets.lock','assets.json')}
    save_json(complete,dict(status='offline_teacher_assets_prepared',files=files,revisions=revisions,
        runtime_original_prefix=str(ATTENTION_ENV),packages=json.loads(packages),
        source_paths={n:str(p) for n,p in sources.items()},bytes=sum(v['bytes'] for v in files.values()),
        gpu_startup='not_run',full_extractor='not_certified',seconds=round(time.monotonic()-start,3)))
    print(f'teacher assets prepared: {len(files)} files',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.assets.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.repo.resolve(),a.out.resolve())
