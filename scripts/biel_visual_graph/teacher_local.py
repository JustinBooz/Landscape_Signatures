"""Local loader of the frozen Biel teacher (ViT-L/16 DINO.txt + MoGe-3 + national mask dictionary + Biel native dictionary) for the
visual-graph backend, plus the card admission it runs under. Runs in the teacher runtime (attention_pass conda env), never in the service.

load_assets() is the frozen scripts/cloud/biel/teacher_engine.load_assets with ONE change: the cloud guard that refuses any GPU whose name
lacks 'H100' / 'L40S' is replaced by the local card admission below (the caller must hold the shared card lock of the card it computes on).
Everything else (asset checksums, offline cache binding, model construction, MoGe key / signature / token-range / refiner checks, both
dictionaries, the atom-role table, the engine object) is the frozen code path; test_teacher_local.py compares the two functions' source
token by token and allows only the guard lines to differ. MoGe-3's sparse refiner (FlexGEMM Triton kernels) needs CUDA at import, so the
teacher cannot run on the CPU: an upload's depth, cuts and part relations (and so the finished model's relation-profile input) need a card.

Card admission (the Biel driver's rules, unchanged in substance): refuse a card while any user unit whose name starts with gp- addresses it
(--card N or its UUID in ExecStart), while any compute process is on it, or while host MemAvailable is under the reserve; then take the shared
lock v2_data/.biel_field_gpu_<UUID>.lock NON-BLOCKING for the whole CUDA lifetime of this process. The national lane takes the same lock
non-blocking and refuses while it is held, so the worker holds it only while a job computes and exits afterwards (the card is released)."""
import fcntl, json, os, re, subprocess, sys, time
from pathlib import Path

REPO = Path('/home/jubooz/landscape_signatures')
ASSETS = Path('/media/jubooz/Data_1/cloud_biel_full_20261005/teachers')
CLOUD = REPO / 'scripts/cloud/biel'
LOCK_DIR = REPO / 'v2_data'
MEM_RESERVE_GIB = 24.0


class CardRefused(RuntimeError):
    """The card may not be used now; the job stays queued or fails with recovery guidance."""


def gpus():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30, check=True).stdout
    rows = []
    for line in out.strip().splitlines():
        i, u, n, used, tot = [x.strip() for x in line.split(',')]
        rows.append(dict(index=int(i), uuid=u, name=n, memory_used_mib=int(used), memory_total_mib=int(tot)))
    return rows


def compute_processes(uuid):
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30, check=True).stdout
    return [dict(zip(('gpu_uuid', 'pid', 'process', 'used_mib'), [x.strip() for x in line.split(',')])) for line in out.strip().splitlines() if line.strip() and line.split(',')[0].strip() == uuid]


def national_units_addressing(index, uuid):
    """Active user units named gp-* whose ExecStart addresses the card (--card N, --card=N or its UUID)."""
    names = subprocess.run(['systemctl', '--user', 'list-units', '--type=service', '--state=active', '--no-legend', '--plain'], capture_output=True, text=True, timeout=30).stdout.split()
    hits = []
    for n in names:
        if not n.startswith('gp-') or not n.endswith('.service'): continue
        ex = subprocess.run(['systemctl', '--user', 'show', '-p', 'ExecStart', '--value', n], capture_output=True, text=True, timeout=30).stdout
        if re.search(rf'--card[ =]{index}(\D|$)', ex) or uuid in ex: hits.append(n)
    return hits


def mem_available_gib():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'): return int(line.split()[1]) / 2 ** 20
    return 0.0


def admit(index, reserve_gib=MEM_RESERVE_GIB):
    """Check the card and take its shared lock non-blocking. Returns (lock file object, record); raises CardRefused (nothing taken)."""
    g = {x['index']: x for x in gpus()}.get(int(index))
    if g is None: raise CardRefused(f'no card {index}')
    units = national_units_addressing(g['index'], g['uuid'])
    if units: raise CardRefused(f'card {index} is addressed by national unit(s) {units}')
    procs = compute_processes(g['uuid'])
    if procs: raise CardRefused(f'card {index} has compute process(es) {procs}')
    avail = mem_available_gib()
    if avail < reserve_gib: raise CardRefused(f'host MemAvailable {avail:.1f} GiB under the {reserve_gib} GiB reserve')
    lock_path = LOCK_DIR / f'.biel_field_gpu_{g["uuid"]}.lock'; f = open(lock_path, 'a+')
    try: fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: f.close(); raise CardRefused(f'card {index} lock {lock_path.name} is held by another owner')
    procs = compute_processes(g['uuid'])   # re-check under the lock: a process that started between the checks
    if procs: fcntl.flock(f.fileno(), fcntl.LOCK_UN); f.close(); raise CardRefused(f'card {index} has compute process(es) {procs}')
    return f, dict(index=g['index'], uuid=g['uuid'], name=g['name'], lock=str(lock_path), mem_available_gib=round(avail, 1), admitted_at=time.time())


def load_assets(root, device='cuda:0', moge_batch=1, cpu_workers=4, cache_root=None, assets_receipt=None, admission=None):
    """Offline load from an explicitly hash-verified source/weight bundle (frozen teacher_engine.load_assets; see the module note).

    The caller restores the bundled attention_pass conda runtime. No pip/conda
    commands and no fallback to unpinned Hub/model paths occur here.
    """
    sys.path.insert(0, str(CLOUD))
    import torch
    import pandas as pd
    import numpy as np
    import inspect
    import teacher_engine as TE
    from common import asset_snapshot, sha
    from teacher_core import MASK_ROLES
    root=Path(root).resolve();rec=json.loads((root/'assets.json').read_text())
    if assets_receipt is not None:rec=asset_snapshot(root,assets_receipt)
    else:
        for name,entry in rec['files'].items():
            if sha(root/name)!=entry['sha256']:raise ValueError(f'teacher asset checksum mismatch: {name}')
    if not device.startswith('cuda') or admission is None or not torch.cuda.is_available():
        raise ValueError('the local teacher needs an admitted card (MoGe-3 has no CPU path)')
    cache=TE.bind_caches(root,cache_root)
    # DINOv3 parses its architecture variant from the original filename suffix.
    backbone_path=cache/'torch/hub/checkpoints'/Path(rec['source_paths']['weights/vitl.pth']).name
    if backbone_path.exists() or backbone_path.is_symlink():
        if backbone_path.resolve()!=(root/'weights/vitl.pth').resolve():
            raise ValueError('preserving foreign backbone cache entry')
    else:backbone_path.symlink_to((root/'weights/vitl.pth').resolve())
    # Source paths win over the original environment's editable-install finder.
    sys.path[:0]=[str(root/'vendor/dinov3'),str(root/'vendor/MoGe'),str(root/'vendor/FlexGEMM'),
        str(root/'reference/graph_pipeline/attention_lane'),str(root/'reference/graph_pipeline'),
        str(root/'reference/scripts/archive_ingestion')]
    os.environ['DR_VARIANT']='t1369_r1';os.environ['HF_HUB_OFFLINE']='1'
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    model,_=dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=True,
        weights=str(root/'weights/dinotxt.pth'),backbone_weights=str(backbone_path),
        bpe_path_or_url=str(root/'weights/bpe.gz'))
    model.text_model=None;model=model.eval().to(device)
    import corpus_pass as CP
    import extract_vitl_patch_stream as X
    import depth_reliability as DR
    import scene_graph_contract as SC
    if DR.MOGE_CFG.get('variant')!='t1369_r1':raise ValueError('MoGe imported with the wrong configuration')
    # MoGe's own from_pretrained loads strict=False. Check the keys explicitly,
    # as depth_env_smoke.load_model does, before accepting the resident teacher.
    from moge.model.v3 import MoGeModel
    moge=MoGeModel.from_pretrained(str(root/'weights/moge.pt')).to(device).eval()
    weights=torch.load(root/'weights/moge.pt',map_location='cpu',weights_only=True)
    if set(moge.state_dict())!=set(weights['model']):raise ValueError('MoGe weight key mismatch')
    del weights
    if (set(inspect.signature(moge.infer).parameters)-{'self'}) != set(DR.MOGE_CFG['infer_kwargs'])|{'image','fov_x'}:
        raise ValueError('MoGe inference signature changed')
    if list(moge.num_tokens_range)!=DR.MOGE_CFG['not_infer_kwargs']['num_tokens_range']:
        raise ValueError('MoGe token range changed')
    if moge.refiner_depth_resolution!=DR.MOGE_CFG['not_infer_kwargs']['refiner_depth_resolution']:
        raise ValueError('MoGe refinement geometry changed')
    params={name:torch.load(root/f'weights/{file}.pt',map_location=device,weights_only=False)
            for name,file in (('national','national_mask_atoms'),('biel','biel_native_atoms'))}
    roles=pd.read_parquet(root/'weights/national_atom_roles.parquet').sort_values('atom')
    if not np.array_equal(roles.atom,np.arange(32768)):raise ValueError('atom-role dictionary identity broken')
    rr=np.array([MASK_ROLES.index(s) for s in roles.corrected_role],np.uint8)
    CP.CFG['moge']['batch_size']=int(moge_batch)
    return TE.TeacherEngine(torch,CP,SC,DR,TE.portable_tower(torch,CP,X,model,device),moge,params,rr,device,cpu_workers)
