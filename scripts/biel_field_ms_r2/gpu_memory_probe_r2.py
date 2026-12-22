#!/usr/bin/env python
"""Peak card memory of each fit kind (engineering probe): 20 training batches of neighbour, neighbour_nbr and multires on capture_fold:0 in a
scratch folder that hard-links the bounded atoms; torch.cuda.max_memory_allocated / reserved per variant. Writes certify/gpu_memory_probe.json."""
import sys, os, json, shutil, time, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from pathlib import Path
from biel_field_ms_r2 import stages as ST, common as C
G = Path('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2'); B = G / 'bounded'; S = G / 'gpu_memory_probe'
if S.exists(): shutil.rmtree(S)
(S / 'runs/capture_fold_0').mkdir(parents=True); (S / 'inputs').mkdir(); os.system(f'cp -al {B}/runs/capture_fold_0/atoms {S}/runs/capture_fold_0/ && cp -p {B}/runs/capture_fold_0/protocol.json {S}/runs/capture_fold_0/ && cp -p {B}/inputs/* {S}/inputs/')
cfg, rsha = ST.load_recipe(str(B / 'recipe_bounded.json')); out = {}
for v in ('neighbour', 'neighbour_nbr', 'multires'):
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); ST.fit_stage(cfg, rsha, 'capture_fold:0', v, S, lambda *a: None, 'cuda', stop_after_batches=20)
    out[v] = dict(max_allocated_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), max_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), seconds=round(time.time() - t0, 1)); print(v, out[v], flush=True)
out.update(card=torch.cuda.get_device_name(0), written=C.now(), code=C.code_hashes()); C.save_json(G / 'certify/gpu_memory_probe.json', out); shutil.rmtree(S)
