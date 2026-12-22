"""g2 certification of capture_attention on the CPU (attention_pass runtime, CUDA hidden; no card, no MoGe-3).

The frozen ViT-L/16 DINO.txt tower is built on the CPU exactly as teacher_local.load_assets builds it (hash-checked assets, frozen
teacher_engine.portable_tower), without MoGe-3, which only depth needs. For each stored reference photograph (frozen read_image crop):
  1. fresh tower al vs the stored dequantised al_q (the crop and tower are the teacher's),
  2. capture_attention on the same forward pass vs teacher_core.reduce_attention on the same q / k with the stored per-layer part labels
     (part attention all four layers and the class token's part attention): the arithmetic identity of the helper,
  3. genuineness(): the captured attention vs the attention the teacher stored for this photograph (H100 run, fp32 matmul): the tolerance
     the service applies,
  4. build_visualization with the captured attention (status measured) is finite JSON; timings recorded.
For each upload work dir (--uploads; a scratch copy is used, the job folder is never written): capture on its stored crop.png (pixel digest
checked against teacher.json), attention.npz written as the Modal capture will write it, then visualization_for_work (capture used).
  certify_attention.py --out EVIDENCE.json [--fixtures DIR] [--uploads WORK ...] OID ...      (CUDA_VISIBLE_DEVICES is forced empty)"""
import argparse, json, os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
REPO = Path('/home/jubooz/landscape_signatures')
sys.path[:0] = [str(REPO / 'scripts/biel_visual_graph'), str(REPO / 'scripts/cloud/biel'), str(REPO / 'graph_pipeline/attention_lane')]
import numpy as np
import teacher_worker as TW
import attention_fields as AF
sys.path.insert(0, str(REPO / 'scripts/cloud/biel'))   # teacher_worker puts the package dir first; the frozen cloud modules import their own `common`


class CpuTeacher:
    """The frozen tower only, on the CPU (an engine-shaped object: .tower, .CP, .device)."""
    def __init__(self):
        import torch, teacher_engine as TE
        from common import asset_snapshot
        root, rcpt, cache = TW.assets_root(); asset_snapshot(root, rcpt); root = Path(root).resolve(); rec = json.loads((root / 'assets.json').read_text())
        cache = TE.bind_caches(root, cache); bp = cache / 'torch/hub/checkpoints' / Path(rec['source_paths']['weights/vitl.pth']).name
        if not (bp.exists() or bp.is_symlink()): bp.symlink_to((root / 'weights/vitl.pth').resolve())
        if bp.resolve() != (root / 'weights/vitl.pth').resolve(): raise ValueError('foreign backbone cache entry')
        sys.path[:0] = [str(root / 'vendor/dinov3'), str(root / 'reference/graph_pipeline/attention_lane'), str(root / 'reference/graph_pipeline'), str(root / 'reference/scripts/archive_ingestion')]
        os.environ['HF_HUB_OFFLINE'] = '1'
        from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
        model, _ = dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=True, weights=str(root / 'weights/dinotxt.pth'), backbone_weights=str(bp), bpe_path_or_url=str(root / 'weights/bpe.gz'))
        model.text_model = None; model = model.eval().to('cpu')
        import corpus_pass as CP, extract_vitl_patch_stream as X
        self.torch, self.CP, self.device = torch, CP, 'cpu'; self.tower = TE.portable_tower(torch, CP, X, model, 'cpu'); self.assets = str(root)


class Cached:
    """Tower stand-in that returns one precomputed forward pass (so capture and oracle read identical q / k)."""
    def __init__(self, tower, fw): self.t, self.fw, self.scale = tower, fw, tower.scale
    def forward(self, x, check=False): return self.fw


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--fixtures'); ap.add_argument('--threads', type=int, default=8); ap.add_argument('--uploads', nargs='*', default=[]); ap.add_argument('oids', nargs='*'); a = ap.parse_args()
    import torch, pandas as pd, types, hashlib
    torch.set_num_threads(a.threads)
    import teacher_batches as TB
    from teacher_core import reduce_attention, dequantize
    from biel_visual_graph import archive as AR, modelinput as MI
    t0 = time.time(); eng = CpuTeacher(); load_s = time.time() - t0
    B = AR.Bundle(index_npz=TW.BULK / 'bundle_index.npz'); idx = json.load(open(AR.BUNDLE / 'teacher_index.json')); rowof = {e['observation_id']: i for i, e in enumerate(idx)}
    led = pd.read_parquet(TW.IMAGES_ROOT / 'images.parquet').set_index('observation_id', drop=False)
    import pandas as _pd
    voc = _pd.read_parquet(REPO / 'graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet', columns=['term']).term.tolist()
    Tm = np.load(REPO / 'graph_pipeline/outputs_v2_vitl/region_terms/text_patch_matrix.npy').astype(np.float32); Tm /= np.linalg.norm(Tm, axis=1, keepdims=True)
    der = {k: np.load(AR.BUNDLE / f'derived/{k}.npy', mmap_mode='r') for k in ('normal', 'horizon', 'tier')}
    code = {n: hashlib.sha256((Path(__file__).parent / n).read_bytes()).hexdigest() for n in ('attention_fields.py', 'engine.py', 'api_visual.py', 'visual_schema.py', 'certify_attention.py')}
    out = dict(contract=AF.CONTRACT, code_sha256=code, runtime='attention_pass, CPU only (CUDA_VISIBLE_DEVICES empty), torch threads %d' % a.threads, assets=eng.assets, tower_load_s=round(load_s, 1), tolerance=AF.CONSISTENCY_TOL, rows=[])
    for oid in a.oids:
        r = rowof[oid]; z = B.npz_row(r, ['al_q', 'al_s', 'labels', 'pp', 'counts', 'cls_part_heads']); chw = TB.read_image(TW.IMAGES_ROOT, led.loc[oid].to_dict())
        if hashlib.sha256(np.ascontiguousarray(chw).tobytes()).hexdigest() != led.loc[oid, 'pixel_sha256']: raise ValueError('crop differs from the ledger pixel digest')
        t1 = time.time()
        with torch.no_grad(): fw = eng.tower.forward(torch.from_numpy(np.ascontiguousarray(chw)[None]), check=False)
        fwd_s = time.time() - t1
        al_dev = float(np.abs(fw['pt_al'][0].float().numpy() - dequantize(z['al_q'], z['al_s'])).max())
        t2 = time.time(); cap = AF.capture_attention(types.SimpleNamespace(tower=Cached(eng.tower, fw), CP=eng.CP, device='cpu'), chw); cap_s = time.time() - t2
        P = AF.validate_attention(cap, led.loc[oid, 'pixel_sha256'])
        ident, cls_ident = [], []
        for li, L in enumerate(AF.LAYERS):
            lab = np.where(z['labels'][li] == 255, -1, z['labels'][li].astype(np.int64)); q, k = fw['qk'][L]
            ref = reduce_attention(q[0], k[0], eng.tower.scale[L - 1], lab); counts = ref['counts'].numpy(); present = [s for s in range(8) if counts[s] > 0]
            W = AF.aggregate(P[li], [np.flatnonzero(lab == s) for s in present])[1]; ident.append(float(np.abs(W - ref['pp'].numpy()[np.ix_(present, present)]).max()))
            cp = np.array([cap['cls'][li][lab == s].sum() for s in present]); cls_ident.append(float(np.abs(cp - ref['cls_part_heads'].numpy().mean(0)[present]).max()))
        slot = np.where(z['labels'][1] == 255, -1, z['labels'][1].astype(np.int64)); gen = AF.genuineness(P, slot, z['pp'][1], z['counts'][1])
        stored_all = []
        for li in range(4):
            lab = np.where(z['labels'][li] == 255, -1, z['labels'][li].astype(np.int64)); present = [s for s in range(8) if z['counts'][li][s] > 0]
            stored_all.append(float(np.abs(AF.aggregate(P[li], [np.flatnonzero(lab == s) for s in present])[1] - np.asarray(z['pp'][li], np.float64)[np.ix_(present, present)]).max()))
        t3 = time.time(); t = B.teacher_row(r, oid)
        v = AF.build_visualization(t, np.asarray(der['normal'][r]), np.asarray(der['horizon'][r]), np.asarray(der['tier'][r]), Tm, voc, dict(kind='reference', reference_id=oid), attention=P, stored_pp=z['pp'][1], stored_counts=z['counts'][1], capture='used')
        js = AF.finite_json(v); vis_s = time.time() - t3
        row = dict(observation_id=oid, al_max_abs_vs_stored=round(al_dev, 6), helper_vs_reduce_attention_part_max_abs=[round(x, 9) for x in ident], helper_vs_reduce_attention_cls_part_max_abs=[round(x, 9) for x in cls_ident],
                   genuineness_layer12_max_abs=round(gen, 6), captured_vs_stored_part_attention_by_layer=[round(x, 6) for x in stored_all], passed=gen <= AF.CONSISTENCY_TOL and max(ident) < AF.IDENTITY_TOL,
                   visualization=dict(status=v['attention']['status'], bytes=len(js), nodes={k: len(L['nodes']) for k, L in v['levels'].items()}, words=len(v['fields']['words'])),
                   seconds=dict(forward=round(fwd_s, 2), capture=round(cap_s, 2), visualization=round(vis_s, 2)))
        out['rows'].append(row); print(json.dumps({k: row[k] for k in ('observation_id', 'al_max_abs_vs_stored', 'genuineness_layer12_max_abs', 'captured_vs_stored_part_attention_by_layer', 'passed')}), flush=True)
        if a.fixtures:
            fx = Path(a.fixtures); fx.mkdir(parents=True, exist_ok=True); (fx / f'visualization_reference_{oid[:12]}.json').write_text(js)
    out['uploads'] = []
    for w in a.uploads:
        import shutil, tempfile
        from PIL import Image
        w = Path(w); meta = json.loads((w / 'teacher.json').read_text()); px = meta['decode']['pixel_sha256']
        chw = np.ascontiguousarray(np.asarray(Image.open(w / 'crop.png').convert('RGB'), np.uint8).transpose(2, 0, 1))
        if hashlib.sha256(chw.tobytes()).hexdigest() != px: raise ValueError('upload crop differs from its recorded pixel digest')
        t1 = time.time(); cap = AF.capture_attention(eng, chw); cap_s = time.time() - t1
        with tempfile.TemporaryDirectory(dir=str(TW.BULK)) as td:
            sw = Path(td) / 'work'; sw.mkdir()
            for f in ('teacher.npz', 'teacher.json', 'graph.json', 'crop.png'): shutil.copy(w / f, sw / f)
            np.savez(sw / 'attention.npz', **cap); nbytes = (sw / 'attention.npz').stat().st_size
            t2 = time.time(); v = AF.visualization_for_work(sw, Tm, voc); js = AF.finite_json(v); vis_s = time.time() - t2
            if a.fixtures:
                fx = Path(a.fixtures); fx.mkdir(parents=True, exist_ok=True); shutil.copy(sw / 'attention.npz', fx / f'upload_attention_{w.parent.name[:3]}.npz'); (fx / f'visualization_upload_{w.parent.name[:3]}.json').write_text(js)
        u = dict(job=w.parent.name, capture=v['attention']['capture'], status=v['attention']['status'], consistency=v['attention']['consistency'], attention_npz_bytes=nbytes, visualization_bytes=len(js),
                 seconds=dict(capture_including_forward=round(cap_s, 2), visualization=round(vis_s, 2)), passed=v['attention']['capture'] == 'used' and bool(v['attention']['consistency']['passed']))
        out['uploads'].append(u); print(json.dumps({k: u[k] for k in ('job', 'capture', 'status', 'consistency', 'passed')}), flush=True)
    out['passed'] = all(r['passed'] for r in out['rows'] + out['uploads']); out['total_s'] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1)); print('passed', out['passed'], out['total_s'], 's')


if __name__ == '__main__': main()
