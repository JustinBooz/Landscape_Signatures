#!/usr/bin/env bash
# Standalone build of region_terms/text_patch_matrix.npy (s37 channel-B input; identical to what
# `s37_region_terms.py channel-b` builds: dinotxt_bridge.embed_texts over vocabulary.parquet).
set -u; cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/text_matrix.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${1:-1} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY - >>"$LOG" 2>&1 <<'PY'
import os, sys, time, json, numpy as np, pandas as pd, torch
sys.path.insert(0, "."); import dinotxt_bridge as DB
OUT = "outputs_v2_vitl/region_terms"; tp = os.path.join(OUT, "text_patch_matrix.npy")
voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet"))
print(f"[text-matrix {time.strftime('%H:%M:%S')}] {len(voc)} terms x 80 templates", flush=True)
model, tok, prov = DB._model()
t0 = time.time(); terms = list(voc.term); parts = []
for i in range(0, len(terms), 500):                      # block-wise: embed_texts holds a block's 80x templates on the GPU
    _Tf, Tp_b = DB.embed_texts(model, tok, terms[i:i + 500], chunk=256)
    Tp_b = Tp_b.float().cpu().numpy() if hasattr(Tp_b, "cpu") else np.asarray(Tp_b, np.float32)   # embed_texts returns numpy
    parts.append(Tp_b.astype(np.float16)); del _Tf, Tp_b; torch.cuda.empty_cache()
    if (i // 500) % 5 == 0: print(f"[text-matrix {time.strftime('%H:%M:%S')}] {i + 500}/{len(terms)} terms", flush=True)
Tp = np.concatenate(parts); np.save(tp, Tp)
json.dump({"n_terms": int(len(voc)), "dim": int(Tp.shape[1]), "provenance": prov, "block_terms": 500, "vocabulary": "vocabulary.parquet",
           "templates": "meta_templates (80)", "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": time.time() - t0},
          open(os.path.join(OUT, "text_patch_matrix_meta.json"), "w"), indent=1)
print(f"[text-matrix {time.strftime('%H:%M:%S')}] DONE {tp} {tuple(Tp.shape)} in {time.time()-t0:.0f}s", flush=True)
PY
echo "[text-matrix $(date '+%H:%M:%S')] rc=$?" >> "$LOG"
