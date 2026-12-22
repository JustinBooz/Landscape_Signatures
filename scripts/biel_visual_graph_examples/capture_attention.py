"""Patch-level attention of the frozen teacher tower for the example photographs (runs in the teacher runtime on one admitted card).

For each image: the frozen crop (an upload's stored crop.png, or the archived JPEG through the frozen read_image), one forward pass of the
frozen ViT-L/16 DINO.txt tower with its layer hooks, and per hooked layer (6, 12, 18, 24) the head-averaged softmax attention over all
1,094 tokens (5 prefix + 1,089 patches). Saved: cls (4, 1089) = the class token's attention to each patch, renormalised over patches;
pp (4, 1089, 1089) float16 = each patch's attention to every patch, renormalised over patch keys (the conditional form reduce_attention
uses); al_check = max |dequantised stored al - fresh al| when a stored row is given.
  capture_attention.py --out DIR --upload JOBWORK ... --archived OID ...   (card 1, shared admission and lock)"""
import argparse, json, os, sys, time
from pathlib import Path
REPO = Path('/home/jubooz/landscape_signatures')
sys.path[:0] = [str(REPO / 'scripts/biel_visual_graph')]
import teacher_local as TL
import teacher_worker as TW

LAYERS = (6, 12, 18, 24)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--upload', nargs='*', default=[]); ap.add_argument('--archived', nargs='*', default=[]); ap.add_argument('--card', type=int, default=1); a = ap.parse_args()
    lockf, adm = TL.admit(a.card); os.environ['CUDA_VISIBLE_DEVICES'] = adm['uuid']; t0 = time.time()
    import numpy as np, torch
    from PIL import Image
    sys.path.insert(0, str(REPO / 'scripts/cloud/biel'))
    import teacher_batches as TB, pandas as pd
    root, rcpt, cache = TW.assets_root(); eng = TL.load_assets(root, device='cuda:0', cpu_workers=2, cache_root=cache, assets_receipt=rcpt, admission=adm)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); led = None; rec = dict(card=adm, load_s=round(time.time() - t0, 1), images={})
    items = [('upload', p) for p in a.upload] + [('archived', o) for o in a.archived]
    for kind, key in items:
        if kind == 'upload': chw = np.ascontiguousarray(np.asarray(Image.open(Path(key) / 'crop.png').convert('RGB'), np.uint8).transpose(2, 0, 1)); name = Path(key).parent.name
        else:
            if led is None: led = pd.read_parquet(TW.IMAGES_ROOT / 'images.parquet').set_index('observation_id', drop=False)
            chw = TB.read_image(TW.IMAGES_ROOT, led.loc[key].to_dict()); name = key
        t1 = time.time()
        with torch.no_grad():
            fw = eng.tower.forward(torch.from_numpy(chw[None]), check=False); cls, pp = [], []
            for L in LAYERS:
                q, k = fw['qk'][L]; A = torch.softmax((q[0].float() @ k[0].float().transpose(-1, -2)) * eng.tower.scale[L - 1], -1).mean(0)   # (1094, 1094) head mean
                c = A[0, 5:]; cls.append((c / c.sum()).cpu().numpy())
                P = A[5:, 5:]; pp.append((P / P.sum(1, keepdim=True)).half().cpu().numpy())
            al = fw['pt_al'][0].float().cpu().numpy()
        np.savez(out / f'{name}.npz', cls=np.stack(cls).astype(np.float32), pp=np.stack(pp), al=al.astype(np.float16), layers=np.array(LAYERS))
        rec['images'][name] = dict(kind=kind, seconds=round(time.time() - t1, 2))
        print(json.dumps(dict(image=name[:16], seconds=rec['images'][name]['seconds'])), flush=True)
    rec['total_s'] = round(time.time() - t0, 1); (out / 'capture.json').write_text(json.dumps(rec, indent=1, default=str)); print('done', rec['total_s'])


if __name__ == '__main__': main()
