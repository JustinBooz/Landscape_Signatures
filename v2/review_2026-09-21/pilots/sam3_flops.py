# Meta-device FLOP count for SAM 3 concept mode: backbone vs per-concept head. No weights loaded, no GPU.
import os, glob, json, torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from torch.utils.flop_counter import FlopCounterMode
from transformers import Sam3Config, Sam3Model
snap = glob.glob("/media/jubooz/EXTERNAL_4/hf_cache_main/hub/models--facebook--sam3/snapshots/*/config.json")[0]
cfg = json.load(open(snap))
dc = Sam3Config(**cfg["detector_config"])
with torch.device("meta"):
    m = Sam3Model(dc).eval()
nparam = lambda mod: sum(p.numel() for p in mod.parameters())
print("params total %.1fM" % (nparam(m)/1e6))
for n in ["vision_encoder","text_encoder","geometry_encoder","detr_encoder","detr_decoder","mask_decoder","dot_product_scoring"]:
    print("  %-20s %.1fM" % (n, nparam(getattr(m,n))/1e6))
px = torch.zeros(1,3,1008,1008, device="meta")
with torch.no_grad():
    fc = FlopCounterMode(display=False)
    with fc:
        ve = m.get_vision_features(pixel_values=px)
    fb = fc.get_total_flops()
    print("backbone GFLOP/image: %.1f" % (fb/1e9))
    ids = torch.zeros(1,32,dtype=torch.long, device="meta"); am = torch.ones(1,32,dtype=torch.long, device="meta")
    fc = FlopCounterMode(display=False)
    with fc:
        te = m.get_text_features(input_ids=ids)
    print("text encoder GFLOP/term: %.2f" % (fc.get_total_flops()/1e9))
    for B in (1, 8):
        vb = type(ve)(**{k:(tuple(t.expand(B,*t.shape[1:]) for t in v) if isinstance(v,(tuple,list)) and v and hasattr(v[0],'shape') else v) for k,v in ve.items()})
        import types; teB = types.SimpleNamespace(pooler_output=te.pooler_output.expand(B,*te.pooler_output.shape[1:]))
        fc = FlopCounterMode(display=False)
        with fc:
            out = m(vision_embeds=vb, text_embeds=teB)
        tot = fc.get_total_flops()
        print("B=%d concept head GFLOP total %.1f per concept %.1f" % (B, tot/1e9, tot/1e9/B))
        if B == 1:
            bym = fc.get_flop_counts()
            for k,v in bym.items():
                if k.count(".") <= 1:
                    s = sum(v.values())
                    if s > 1e9: print("   ", k, "%.1f GFLOP" % (s/1e9))
    print("pred_masks", tuple(out.pred_masks.shape), "semantic_seg", tuple(out.semantic_seg.shape), "pred_logits", tuple(out.pred_logits.shape), "presence", tuple(out.presence_logits.shape))
