# SAM 3 concept head FLOPs on CPU with random weights (heads only, ~35M params); backbone features are random tensors
# of the true shapes (measured on meta). No checkpoint loaded, no GPU.
import os, glob, json, types, torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(2)
from torch.utils.flop_counter import FlopCounterMode
from transformers import Sam3Config, Sam3Model
snap = glob.glob("/media/jubooz/EXTERNAL_4/hf_cache_main/hub/models--facebook--sam3/snapshots/*/config.json")[0]
dc = Sam3Config(**json.load(open(snap))["detector_config"])
with torch.device("meta"):
    m = Sam3Model(dc).eval()
    ve = m.get_vision_features(pixel_values=torch.zeros(1,3,1008,1008))
for n in ["detr_encoder","detr_decoder","mask_decoder","dot_product_scoring","geometry_encoder"]:
    getattr(m,n).to_empty(device="cpu")
m.text_projection.to_empty(device="cpu")
g = torch.Generator().manual_seed(0)
with torch.no_grad():
    for n,p in m.named_parameters():
        if p.device.type == "cpu": p.copy_(torch.randn(p.shape, generator=g)*0.02)
    for n,b in m.named_buffers():
        if b.device.type == "cpu": b.zero_()
print("fpn shapes", [tuple(t.shape) for t in ve.fpn_hidden_states], "pos", [tuple(t.shape) for t in ve.fpn_position_encoding])
def cpu_ve(B):
    d = {}
    for k,v in ve.items():
        if isinstance(v,(tuple,list)) and v and hasattr(v[0],"shape"):
            d[k] = tuple(torch.randn(B,*t.shape[1:]) for t in v)
        elif hasattr(v,"shape"):
            d[k] = torch.randn(B,*v.shape[1:])
        else: d[k] = v
    return type(ve)(**d)
import time, resource
for B in (1, 4):
    vb = cpu_ve(B); te = types.SimpleNamespace(pooler_output=torch.randn(B,32,256))
    fc = FlopCounterMode(display=False)
    t0 = time.time()
    with torch.no_grad(), fc:
        out = m(vision_embeds=vb, text_embeds=te)
    tot = fc.get_total_flops()
    print("B=%d head GFLOP total %.1f per concept %.1f  (cpu %.1fs)" % (B, tot/1e9, tot/1e9/B, time.time()-t0))
    if B == 1:
        for k,v in fc.get_flop_counts().items():
            if k.count(".") == 1:
                s = sum(v.values())
                if s > 5e8: print("   ", k, "%.1f GFLOP" % (s/1e9))
        print("pred_masks", tuple(out.pred_masks.shape), "semantic_seg", tuple(out.semantic_seg.shape), "pred_logits", tuple(out.pred_logits.shape), "presence", tuple(out.presence_logits.shape))
    del vb, out
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
