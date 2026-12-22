import os, glob, json, types, torch, torch.nn.functional as F
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(2)
from transformers import Sam3Config, Sam3Model
snap = glob.glob("/media/jubooz/EXTERNAL_4/hf_cache_main/hub/models--facebook--sam3/snapshots/*/config.json")[0]
dc = Sam3Config(**json.load(open(snap))["detector_config"])
with torch.device("meta"):
    m = Sam3Model(dc).eval()
    ve = m.get_vision_features(pixel_values=torch.zeros(1,3,1008,1008))
for n in ["detr_encoder","detr_decoder","mask_decoder","dot_product_scoring"]:
    getattr(m,n).to_empty(device="cpu")
m.text_projection.to_empty(device="cpu")
with torch.no_grad():
    for n,p in m.named_parameters():
        if p.device.type == "cpu": p.normal_(0, 0.02)
    for n,b in m.named_buffers():
        if b.device.type == "cpu": b.zero_()
rec = []
orig = F.scaled_dot_product_attention
def spy(q,k,v,*a,**kw):
    rec.append((tuple(q.shape), tuple(k.shape))); return orig(q,k,v,*a,**kw)
F.scaled_dot_product_attention = spy
torch.nn.functional.scaled_dot_product_attention = spy
import transformers.integrations.sdpa_attention as sa
if hasattr(sa, "torch"): pass
d = {}
for k,v in ve.items():
    if isinstance(v,(tuple,list)) and v and hasattr(v[0],"shape"): d[k] = tuple(torch.randn(1,*t.shape[1:]) for t in v)
    elif hasattr(v,"shape"): d[k] = torch.randn(1,*v.shape[1:])
    else: d[k] = v
with torch.no_grad():
    out = m(vision_embeds=type(ve)(**d), text_embeds=types.SimpleNamespace(pooler_output=torch.randn(1,32,256)))
print("attn_impl", m.config._attn_implementation, "n sdpa calls", len(rec))
tot = 0
from collections import Counter
c = Counter()
for q,k in rec:
    f = 4*q[0]*q[1]*q[2]*k[2]*q[3]; tot += f; c[(q,k)] += 1
for (q,k),n in c.items(): print(n, "x q", q, "k", k)
print("attention GFLOP per concept (uncounted on CPU): %.1f" % (tot/1e9))
