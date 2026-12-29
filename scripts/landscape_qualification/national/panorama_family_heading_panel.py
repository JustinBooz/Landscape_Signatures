#!/usr/bin/env python3
"""Fixed extra-family whole-panorama heading panel; CPU prepare, GPU measure, CPU score.

The five input seam origins and first twelve lexical quartets are selected before
feature access. The measured tower/dictionaries are the frozen Nov-30 Biel
rectangular route. This is a geometry extension, not a retrained descriptor.
"""
from __future__ import annotations

import argparse, hashlib, importlib.util, io, json, os, re, resource, socket, sys, time
from pathlib import Path

ROOT = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229')
SOURCE = BASE / 'whole_panorama_fallback/prepare/manifest.json'
OUT = BASE / 'whole_panorama_fallback/family_heading_panel/closeout_attempt'
MARTIGNY = Path('/media/jubooz/EXTERNAL_2/presentation_martigny_20261130')
RECT = MARTIGNY / 'biel_rectangular_r4/rectangular_teacher.py'
NATIONAL = MARTIGNY / 'national_rectangular_r2/run_analysis.py'
ASSETS = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/teacher_assets_mirror')
WH = (1056, 528)
ROLLS = (0, 38, 132, 264, 528)
LAYERS = (6, 12, 18, 24)
MAX_GPU_WALL_S = 600


def sha(data): return hashlib.sha256(data).hexdigest()


def bind(path, read=True):
    p = Path(path)
    d = {'path': str(p), 'bytes': p.stat().st_size}
    if read:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(4 << 20), b''): h.update(chunk)
        d['sha256'] = h.hexdigest()
    return d


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def rgb_for(frame):
    import numpy as np
    from PIL import Image
    p = Path(frame['file']['path']); raw = p.read_bytes()
    if len(raw) != frame['file']['bytes'] or sha(raw) != frame['file']['sha256']:
        raise ValueError('frozen source image changed: ' + str(p))
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if im.mode != 'RGB' or im.size != (frame['width'], frame['height']) or im.width != 2 * im.height:
            raise ValueError('source not exact RGB 2:1 equirectangle: ' + str(p))
        return np.asarray(im.resize(WH, Image.Resampling.BICUBIC), np.uint8).copy()


def rolled(rgb, shift):
    import numpy as np
    return np.ascontiguousarray(np.roll(rgb, shift, axis=1))


def prepare():
    import numpy as np
    from PIL import Image, ImageDraw
    source = json.loads(SOURCE.read_text())
    q = sorted(source['quartets'], key=lambda x: x['quartet_id'])[:12]
    if len(q) != 12: raise ValueError('expected twelve frozen quartets')
    keys = [key for row in q for key in row['keys']]
    if len(keys) != 48 or len(set(keys)) != 48: raise ValueError('quartets are not 48 disjoint captures')
    by_key = {x['capture_key']: x for x in source['frames']}
    if len(by_key) != 320 or any(k not in by_key for k in keys): raise ValueError('frozen frame roster mismatch')
    order = list(dict.fromkeys(keys))
    samples = {}
    items = []
    for k in order:
        f = by_key[k]; rgb = rgb_for(f)
        if k in q[0]['keys']: samples[k] = rgb
        for shift in ROLLS:
            image = rolled(rgb, shift)
            items.append({'uid': f'{k}|full1056x528|roll{shift:03d}', 'capture_key': k,
                          'quartet_id': next(x['quartet_id'] for x in q if k in x['keys']),
                          'roll_px': shift, 'rgb_sha256': sha(image.tobytes()),
                          'source_file': f['file'], 'source_wh': [f['width'], f['height']]})
    if len(items) != 240: raise ValueError('expected 240 model inputs')
    OUT.mkdir(parents=True, exist_ok=True)
    def sheet(rows, title, path):
        im = Image.new('RGB', (WH[0] * 2, (WH[1] + 28) * ((len(rows) + 1)//2) + 24), 'white')
        dr = ImageDraw.Draw(im); dr.text((8, 5), title, fill='black')
        for i, (label, arr) in enumerate(rows):
            x = i % 2 * WH[0]; y = 24 + i // 2 * (WH[1] + 28)
            im.paste(Image.fromarray(arr), (x,y)); dr.text((x+5,y+WH[1]+3), label, fill='black')
        im.save(path)
    sheet([(k, samples[k]) for k in q[0]['keys']], 'First frozen quartet; full 2:1 roll 0 input', OUT/'quartet_roll0.png')
    k0 = q[0]['keys'][0]
    sheet([(f'roll {r}px, {360*r/WH[0]:.6f} degrees', rolled(samples[k0],r)) for r in ROLLS],
          'Same panorama; fixed seam origins, no alignment', OUT/'seam_variants.png')
    asset_manifest = json.loads((ASSETS/'assets.json').read_text())
    bound_weights = {k: {'path':str(ASSETS/k), 'bytes': (ASSETS/k).stat().st_size,
                         'sha256': asset_manifest['files'][k]['sha256']}
                     for k in ('weights/vitl.pth','weights/dinotxt.pth','weights/bpe.gz',
                               'weights/national_mask_atoms.pt','weights/biel_native_atoms.pt',
                               'weights/moge.pt','weights/national_atom_roles.parquet')}
    sources = [bind(p) for p in (Path(__file__), Path(__file__).with_name('panorama_visual_loader.py'), RECT, NATIONAL,
               ROOT/'scripts/biel_visual_graph/teacher_local.py',
               ROOT/'scripts/cloud/biel/teacher_engine.py',
               ROOT/'scripts/cloud/biel/teacher_core.py',
               ROOT/'graph_pipeline/attention_lane/corpus_pass.py')]
    previous = OUT.parent
    doc = {'schema':'whole_panorama_extra_family_panel_v1', 'source_manifest':bind(SOURCE),
           'predecessor_manifest':bind(previous/'input_manifest.json'),
           'predecessor_failed_canary':bind(previous/'canary_first_quartet/run.json'),
           'previous_runtime_dependencies':bind(previous/'runtime_deps/source_bindings.json'),
           'first_12_quartets_lexical':q, 'capture_order':order, 'items':items,
           'geometry':{'projection':'equirectangular','input_wh':list(WH),
                       'bicubic_full_frame_no_crop_padding_stretch':True,
                       'roll_px':list(ROLLS),'roll_after_resize':True,
                       'exact_native_patch_transport_px':528,
                       'offgrid_45_degree_is_resampling_diagnostic':True},
           'sources':sources,'frozen_teacher_assets':bind(ASSETS/'assets.json'),
           'frozen_weight_bindings_from_assets_manifest':bound_weights,
           'contact_sheets':[bind(OUT/'quartet_roll0.png'),bind(OUT/'seam_variants.png')],
           'policy':{'image_mask':'retain frozen national operational mask and validity; never silently force eligible',
                     'fifth_family':'not run: legacy square graph and perspective MoGe geometry invalid for equirectangular spatial claim'},
           'gpu_wall_budget_seconds_cumulative':MAX_GPU_WALL_S}
    write_json(OUT/'input_manifest.json',doc)
    print(json.dumps({'status':'cpu_prepared','captures':48,'inputs':240,
                      'input_manifest':str(OUT/'input_manifest.json'),'sha256':bind(OUT/'input_manifest.json')['sha256']}))


def load_frozen_teacher():
    from panorama_visual_loader import load_visual
    return load_visual(OUT/'runtime_cache', device='cuda:0')


def attention_key_maps(fw, tower):
    """Stream conditional patch-key mass; no N×N bank on disk or CPU."""
    import torch
    n = 2178; pre = 5
    sent = []; cls = []
    for L in LAYERS:
        q,k = fw['qk'][L]
        H = q.shape[1]
        mass = torch.zeros(n,device=q.device,dtype=torch.float64)
        cmass = torch.zeros(n,device=q.device,dtype=torch.float64)
        for h in range(H):
            kh = k[0,h].float()
            logits = (q[0,h,0].float() @ kh.T) * tower.scale[L-1]
            p = torch.softmax(logits,dim=-1)[pre:]
            cmass += (p/p.sum().clamp(min=1e-12)).double()/H
            for start in range(pre,pre+n,64):
                z = (q[0,h,start:min(start+64,pre+n)].float() @ kh.T)*tower.scale[L-1]
                a = torch.softmax(z,dim=-1)[:,pre:]
                mass += (a/a.sum(-1,keepdim=True).clamp(min=1e-12)).sum(0).double()/(H*n)
        sent.append(mass.cpu().numpy().astype('float32'))
        cls.append(cmass.cpu().numpy().astype('float32'))
    return sent,cls


def extract(args):
    import numpy as np, torch
    doc = json.loads((OUT/'input_manifest.json').read_text())
    if doc['schema'] != 'whole_panorama_extra_family_panel_v1' or doc['source_manifest']['sha256'] != bind(SOURCE)['sha256']:
        raise RuntimeError('frozen input manifest mismatch')
    if any(bind(Path(x['path']))['sha256'] != x['sha256'] for x in doc['sources']):
        raise RuntimeError('source changed since CPU preparation')
    if args.limit_quartets is not None and args.limit_quartets != 1:
        raise SystemExit('only first-quartet canary (1) or full 12-quartet run allowed')
    if args.limit_quartets == 1 and args.output.name != 'canary_first_quartet':
        raise SystemExit('canary output basename must be canary_first_quartet')
    if args.limit_quartets is None and args.output.name != 'full_12_quartets':
        raise SystemExit('full output basename must be full_12_quartets')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not (visible.startswith('GPU-') and ',' not in visible):
        raise RuntimeError('pin one physical GPU UUID in CUDA_VISIBLE_DEVICES')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    name = torch.cuda.get_device_name(0)
    if '4090' not in name: raise RuntimeError('requires the admitted RTX 4090, got '+name)
    budget = OUT/'gpu_budget.json'; now=time.time()
    if budget.exists():
        b=json.loads(budget.read_text())
        if b['budget_seconds'] != MAX_GPU_WALL_S: raise RuntimeError('budget binding mismatch')
    else:
        b={'schema':'family_heading_gpu_budget_v1','started_unix':now,
           'deadline_unix':now+MAX_GPU_WALL_S,'budget_seconds':MAX_GPU_WALL_S,
           'pinned_gpu_uuid':visible}
        write_json(budget,b)
    if visible != b['pinned_gpu_uuid'] or time.time() >= b['deadline_unix']:
        raise RuntimeError('cumulative GPU budget expired or UUID changed')
    chosen = doc['capture_order'][:4] if args.limit_quartets == 1 else doc['capture_order']
    rows = {k:[r for r in doc['items'] if r['capture_key']==k] for k in chosen}
    args.output.mkdir(parents=True,exist_ok=True)
    run_path=args.output/'run.json'; key=sha(json.dumps({'manifest':bind(OUT/'input_manifest.json')['sha256'],
           'selected':chosen,'source':doc['sources'],'gpu':visible},sort_keys=True).encode())
    if run_path.exists() and json.loads(run_path.read_text()).get('version_key') != key:
        raise RuntimeError('run key conflict')
    run={'schema':'family_heading_rectangular_run_v1','status':'in_progress','version_key':key,
         'input_manifest':bind(OUT/'input_manifest.json'),'source_bindings':doc['sources'],
         'teacher_assets':doc['frozen_teacher_assets'],'gpu_uuid':visible,'gpu_name':name,
         'host':socket.gethostname(),'selected_captures':len(chosen),'completed_captures':0,
         'deadline_unix':b['deadline_unix'],'wall_limit_seconds':MAX_GPU_WALL_S,
         'depth_graph_family':'unrun_invalid_equirectangular_geometry'}
    write_json(run_path,run)
    t0=time.monotonic(); eng=load_frozen_teacher(); torch.cuda.synchronize()
    run['load_seconds']=time.monotonic()-t0
    run['isolated_visual_loader']=eng.binding
    from extract_vitl_patch_stream import area_weights_1d,quantize_int8_np
    from teacher_core import encode_sparse
    P=np.kron(area_weights_1d(33,8),area_weights_1d(66,8)).astype(np.float32)
    if P.shape!=(64,2178) or not np.allclose(P.sum(1),1): raise RuntimeError('invalid rectangular area weights')
    torch.cuda.reset_peak_memory_stats()
    for ci,capture in enumerate(chosen):
        if time.time()>=b['deadline_unix']:
            run.update(status='budget_stopped',unrun_capture_keys=chosen[ci:],
                       stop_reason='cumulative 600-second GPU wall deadline',
                       elapsed_gpu_wall_seconds=time.monotonic()-t0)
            write_json(run_path,run)
            print(json.dumps({'status':'budget_stopped','completed_captures':run['completed_captures'],
                              'unrun_captures':len(chosen[ci:]),'run':str(run_path)}))
            return
        rr=rows[capture]
        if [r['roll_px'] for r in rr] != list(ROLLS): raise RuntimeError('bad roll order')
        id_ = sha(capture.encode())[:24]; dest=args.output/(id_+'.npz'); side=args.output/(id_+'.json')
        if dest.exists() and side.exists():
            prev=json.loads(side.read_text())
            if prev.get('version_key')==key and prev.get('feature_sha256')==bind(dest)['sha256']:
                run['completed_captures']+=1;write_json(run_path,run);continue
        frame={'file':rr[0]['source_file'],'width':rr[0]['source_wh'][0],'height':rr[0]['source_wh'][1]}
        rgb=rgb_for(frame); outputs={}; all_global=[]; layer_mean=[]; layer_norm=[]
        att_mass=[];att_cls=[];region_q=[];region_s=[];region_norm=[];biel_ids=[];biel_vals=[]
        native_phase={}; layer_phase={}
        for row in rr:
            if time.time()>=b['deadline_unix']:
                run.update(status='budget_stopped',unrun_capture_keys=chosen[ci:],
                           stop_reason='cumulative 600-second GPU wall deadline during capture; incomplete capture was not published',
                           elapsed_gpu_wall_seconds=time.monotonic()-t0)
                write_json(run_path,run)
                print(json.dumps({'status':'budget_stopped','completed_captures':run['completed_captures'],
                                  'unrun_captures':len(chosen[ci:]),'run':str(run_path)}))
                return
            im=rolled(rgb,row['roll_px'])
            if sha(im.tobytes())!=row['rgb_sha256']:raise RuntimeError('model RGB changed')
            chw=np.ascontiguousarray(im.transpose(2,0,1));x=torch.from_numpy(chw[None])
            if tuple(x.shape)!=(1,3,528,1056):raise RuntimeError('wrong rectangular input')
            first_canary = args.limit_quartets == 1 and ci == 0 and row['roll_px'] == 0
            with torch.inference_mode():fw=eng.tower.forward(x,check=first_canary)
            if fw['pt_al'].shape[1:]!=(2178,1024):raise RuntimeError('native grid not 33x66')
            if first_canary:
                from teacher_engine import require_hook_evidence
                if tuple(eng.tower._pre(x).shape)!=(1,3,528,1056):
                    raise RuntimeError('visual preprocessing changed the exact full-frame geometry')
                require_hook_evidence(fw,eng.CP.CFG['gates']['hook_rel_err'])
                if set(eng.tower.decomp_checked)!={'global','aligned','raw'}:
                    raise RuntimeError('frozen direct visual-forward parity check missing')
                if not np.isfinite(fw['l24_tokens_vs_pt_raw_maxabs']):
                    raise RuntimeError('layer24/raw tower check missing')
                run['visual_parity_canary']={
                    'direct_frozen_visual_forward_decomposition_maxabs':eng.tower.decomp_checked,
                    'registered_hook_relative_error':fw['hook_rel_err'],
                    'layer24_vs_raw_maxabs':fw['l24_tokens_vs_pt_raw_maxabs'],
                    'input_nchw':[1,3,528,1056],'native_grid_hw':[33,66],
                    'old_full_teacher_comparison':'unavailable: unused MoGe dependency import fails before inference'}
                write_json(run_path,run)
            al=fw['pt_al'][0].cpu().numpy().astype(np.float32)
            raw=fw['pt_raw'][0].cpu().numpy().astype(np.float32)
            region=P@al;q,s=quantize_int8_np(region)
            region_q.append(q);region_s.append(s);region_norm.append(np.linalg.norm(q.astype(np.float32)*s[...,None],axis=-1).astype(np.float16))
            paired=al.reshape(33,33,2,1024).mean(2).reshape(1089,1024)
            pq,ps=quantize_int8_np(paired)
            with eng.CP.moge_precision(torch,eng.device):
                ids,values=encode_sparse(eng.params['biel'],pq.astype(np.float32)*ps[...,None],eng.device,batch=4096,mode='biel_native')
            biel_ids.append(ids);biel_vals.append(values)
            all_global.append(fw['global'][0].cpu().numpy().astype(np.float32))
            lm=[];ln=[]
            for L in LAYERS:
                arr=fw['tokens'][L][0].cpu().numpy().astype(np.float32)
                if arr.shape!=(2178,1024):raise RuntimeError('true layer shape mismatch')
                lm.append(arr.mean(0));ln.append(np.linalg.norm(arr,axis=-1))
                if row['roll_px'] in (0,528):layer_phase[(row['roll_px'],L)]=arr.copy()
            layer_mean.append(lm);layer_norm.append(ln)
            if row['roll_px'] in (0,528):native_phase[row['roll_px']]=al.copy()
            m,c=attention_key_maps(fw,eng.tower)
            for maps in (m,c):
                for mass in maps:
                    if mass.shape!=(2178,) or not np.isfinite(mass).all() or abs(float(mass.sum())-1)>1e-4 or np.min(mass)<-1e-7:
                        raise RuntimeError('invalid patch-conditional attention normalization')
            att_mass.append(m);att_cls.append(c)
            del fw,al,raw
            torch.cuda.synchronize()
        # Only exact 180-degree patch transport is an equivariance statistic.
        def mean_transport_cos(a,b):
            moved=np.roll(a.reshape(33,66,-1),33,axis=1).reshape(2178,-1)
            den=np.maximum(np.linalg.norm(moved,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)
            return float(np.mean(np.sum(moved*b,axis=-1)/den))
        equiv={'aligned_native_180_mean_patch_cos':mean_transport_cos(native_phase[0],native_phase[528]),
               'true_layers_180_mean_patch_cos':{str(L):mean_transport_cos(layer_phase[(0,L)],layer_phase[(528,L)]) for L in LAYERS}}
        arrays={'global':np.stack(all_global),'layer_mean':np.asarray(layer_mean,np.float32),
                'layer_patch_norm':np.asarray(layer_norm,np.float32),'attention_patch_key_mass':np.asarray(att_mass,np.float32),
                'attention_cls_key_mass':np.asarray(att_cls,np.float32),'region_q':np.stack(region_q),'region_s':np.stack(region_s),
                'region_norm':np.stack(region_norm),'biel_atom_ids':np.stack(biel_ids),'biel_atom_values':np.stack(biel_vals),
                'aligned_native_roll0':native_phase[0],'aligned_native_roll180':native_phase[528]}
        if any(not np.isfinite(v).all() for v in arrays.values()):
            raise RuntimeError('nonfinite frozen visual output; capture not published')
        for L in LAYERS:
            arrays[f'layer{L}_native_roll0']=layer_phase[(0,L)]
            arrays[f'layer{L}_native_roll180']=layer_phase[(528,L)]
        tmp=dest.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:np.savez(f,**arrays)
        os.replace(tmp,dest)
        write_json(side,{'schema':'family_heading_capture_v1','capture_key':capture,'version_key':key,
                         'roll_px':list(ROLLS),'rgb_sha256_rows':[r['rgb_sha256'] for r in rr],
                         'feature_sha256':bind(dest)['sha256'],'feature_bytes':dest.stat().st_size,
                         'equivariance':equiv,'phase_offgrid_transport':'not computed: 38/132px fractional native patch shifts',
                         'national_scores_status':'pending separate frozen CPU score stage',
                         'masks_status':'pending exact national operational mask from CPU score stage'})
        run.update(completed_captures=run['completed_captures']+1,
                   elapsed_gpu_wall_seconds=time.monotonic()-t0,
                   peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                   peak_cuda_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                   process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        write_json(run_path,run)
    run['status']='complete';write_json(run_path,run)
    print(json.dumps({'status':'complete','captures':run['completed_captures'],'run':str(run_path)}))


def score(args):
    """Exact national rectangular code/2112 scorer, CPU-only and separately bound."""
    import numpy as np, torch
    sys.path[:0]=[str(ROOT/'scripts/landscape_index'),str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off'),str(ROOT/'scripts/archive_ingestion')]
    import unseen as U
    from interrogation.sae import encode_csr
    from extract_vitl_patch_stream import dequantize_np
    from scipy import sparse
    doc=json.loads((OUT/'input_manifest.json').read_text());run=json.loads((args.input/'run.json').read_text())
    if run.get('status')!='complete' or run.get('input_manifest',{}).get('sha256')!=bind(OUT/'input_manifest.json')['sha256']:
        raise RuntimeError('GPU phase not complete/bound')
    prov=U.provenance();bound=prov['assets'];params=torch.load(bound['dictionary']['path'],map_location='cpu',weights_only=True,mmap=True)
    result={'schema':'family_heading_national_scores_v1','source_run':bind(args.input/'run.json'),
            'source_manifest':bind(OUT/'input_manifest.json'),'national_provenance':prov,'captures':{}}
    for capture in doc['capture_order']:
        id_=sha(capture.encode())[:24];p=args.input/(id_+'.npz');side=args.input/(id_+'.json')
        if not p.is_file(): continue
        rec=json.loads(side.read_text())
        if rec['feature_sha256']!=bind(p)['sha256']:raise RuntimeError('feature input changed')
        with np.load(p,allow_pickle=False) as z:
            q=z['region_q'];s=z['region_s'];norms=z['region_norm']
        rows=[]
        for i in range(5):
            tokens=dequantize_np(q[i],s[i]);unit=tokens/np.maximum(np.linalg.norm(tokens,axis=1,keepdims=True),1e-6)
            code=encode_csr(params,iter([unit]),64);code.data=code.data.astype(np.float16).astype(np.float32)
            result_row=U.score_codes(code,norms[i],bound)
            if result_row['status'] not in ('complete','unsupported'):raise RuntimeError('invalid score status')
            rows.append({'roll_px':ROLLS[i],'status':result_row['status'],'scores':result_row.get('scores'),
                         'support':result_row['support'],'n_usable':result_row['n_usable'],
                         'code_csr':{'indptr':code.indptr.tolist(),'indices':code.indices.tolist(),
                                     'data':code.data.tolist()},'source_feature_sha256':rec['feature_sha256']})
        result['captures'][capture]=rows
        write_json(args.output,result)
    print(json.dumps({'status':'complete','captures':len(result['captures']),'output':str(args.output)}))


def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
    sub.add_parser('prepare')
    a=sub.add_parser('extract');a.add_argument('--output',type=Path,required=True);a.add_argument('--limit-quartets',type=int)
    b=sub.add_parser('score');b.add_argument('--input',type=Path,required=True);b.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.cmd=='prepare':prepare()
    elif args.cmd=='extract':extract(args)
    else:score(args)


if __name__=='__main__':main()
